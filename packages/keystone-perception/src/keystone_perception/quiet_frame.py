"""Select a still baseline from a short chronological window, without retaining frames."""

import math
from io import BytesIO

import numpy as np
from PIL import Image

from .media_input import IMAGE_LIMIT, check_still_size, decode_media, normalize_grayscale_depth

LUMA_SIZE = 96
BLOCK = 8
GRID = LUMA_SIZE // BLOCK
MOTION_BLOCK_COUNT = GRID**2
MOTION_FLOOR = 8.0


def _luma(frame: dict) -> np.ndarray:
    if frame.keys() == {"timestamp_ms", "luma_base64"}:
        data = decode_media(frame["luma_base64"], LUMA_SIZE**2)
        if len(data) != LUMA_SIZE**2:
            raise ValueError("Expected 96 by 96 raw luma")
        return np.frombuffer(data, dtype=np.uint8).reshape(LUMA_SIZE, LUMA_SIZE)
    if frame.keys() != {"timestamp_ms", "image_base64"}:
        raise ValueError("Expected one luma or image field")
    data = decode_media(frame["image_base64"], IMAGE_LIMIT)
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            check_still_size(*image.size)
            if getattr(image, "is_animated", False):
                raise ValueError("Expected a still image")
            gray = (
                normalize_grayscale_depth(image)
                .convert("L")
                .resize((LUMA_SIZE, LUMA_SIZE), Image.Resampling.BILINEAR)
            )
            return np.asarray(gray)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image") from exc


def _thresholds(baseline: list[float] | None) -> np.ndarray:
    if baseline is None:
        return np.full(MOTION_BLOCK_COUNT, MOTION_FLOOR)
    if not isinstance(baseline, list) or len(baseline) != MOTION_BLOCK_COUNT:
        raise ValueError("Expected 144 noise medians")
    try:
        for value in baseline:
            if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
                raise ValueError("Invalid noise median")
        return np.array([max(MOTION_FLOOR, value * 1.5 + 4) for value in baseline])
    except OverflowError as exc:
        raise ValueError("Noise median out of range") from exc


def select_quiet_frame(
    frames: list[dict],
    ambient_baseline: list[float] | None = None,
    *,
    require_bracketing: bool = False,
) -> dict:
    """Pick the newest frame quiet on both sides, or the first of a quiet pair if allowed.

    Pair changes are ordered by time and then by block in row-major order. Maximum
    excess covers the whole window, including pairs outside the selected bracket.
    """
    if not isinstance(frames, list) or not 2 <= len(frames) <= 5:
        raise ValueError("Expected two to five frames")
    if not isinstance(require_bracketing, bool):
        raise ValueError("Expected boolean require_bracketing")
    previous = -1
    for frame in frames:
        timestamp = frame.get("timestamp_ms") if isinstance(frame, dict) else None
        if type(timestamp) is not int or timestamp <= previous:
            raise ValueError("Expected increasing nonnegative integer timestamps")
        previous = timestamp

    thresholds = _thresholds(ambient_baseline)
    # Widen before subtraction so darkening and brightening count equally.
    luma = np.stack([_luma(frame) for frame in frames]).astype(np.int16)
    differences = np.abs(np.diff(luma, axis=0)).reshape(-1, GRID, BLOCK, GRID, BLOCK)
    changes = differences.mean(axis=(2, 4)).reshape(-1, MOTION_BLOCK_COUNT)
    excess = (changes - thresholds).max(axis=1)
    quiet_pairs = excess <= 0
    selected = None
    if len(frames) == 2:
        if quiet_pairs[0] and not require_bracketing:
            selected = 0
    else:
        for i in range(len(frames) - 2, 0, -1):
            if quiet_pairs[i - 1] and quiet_pairs[i]:
                selected = i
                break
    return {
        "quiet": selected is not None,
        "selected_index": selected,
        "selected_timestamp_ms": frames[selected]["timestamp_ms"] if selected is not None else None,
        "pair_block_changes": changes.tolist(),
        "max_excess": max(0.0, float(excess.max())),
    }
