"""Class-agnostic temporal motion-intersection crop selection for video clips."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import iou_xyxy

MOTION_GRID_WIDTH = 320
MOTION_GRID_HEIGHT = 180
MOTION_MAX_FRAMES = 48
MOTION_CELL_SIZE = 16
MOTION_MIN_POINTS = 6
MOTION_MIN_STRENGTH = 120.0
MOTION_MAX_AREA = 0.60
MIN_MULTI_CROP_EDGE = 260


@dataclass(frozen=True)
class MotionCandidate:
    timestamp_sec: float
    box: dict[str, float]
    strength: float


def sample_fps(duration: float | None, max_frames: int = MOTION_MAX_FRAMES) -> float:
    if duration is None or duration <= 0 or duration <= 24.0:
        return 2.0
    return max(1.0, min(2.0, max_frames / duration))


def motion_grid_command(
    ffmpeg: str,
    path: Path,
    fps: float,
    *,
    width: int = MOTION_GRID_WIDTH,
    height: int = MOTION_GRID_HEIGHT,
    max_frames: int = MOTION_MAX_FRAMES,
) -> list[str]:
    return [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "mov",
        "-protocol_whitelist",
        "file",
        "-i",
        str(path),
        "-vf",
        f"fps={fps:.4f},scale={width}:{height}",
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]


def _delta(current: np.ndarray, other: np.ndarray) -> np.ndarray:
    diff = current - other
    diff -= float(np.median(diff))
    return np.abs(diff)


def _cluster_box(
    delta: np.ndarray,
    width: int,
    height: int,
    cell: int = MOTION_CELL_SIZE,
) -> tuple[float, dict[str, float]] | None:
    thresh = max(14.0, float(np.percentile(delta, 99.4)))
    ys, xs = np.where(delta >= thresh)
    if len(xs) < MOTION_MIN_POINTS:
        return None
    cells: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    for x, y in zip(xs.tolist(), ys.tolist(), strict=True):
        cells.setdefault((x // cell, y // cell), []).append((x, y, float(delta[y, x])))
    best_cx, best_cy = max(
        cells.items(), key=lambda item: sum(point[2] for point in item[1])
    )[0]
    pts: list[tuple[int, int, float]] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            pts.extend(cells.get((best_cx + dx, best_cy + dy), ()))
    if len(pts) < MOTION_MIN_POINTS:
        return None
    strength = sum(point[2] for point in pts)
    if strength < MOTION_MIN_STRENGTH:
        return None
    px = [point[0] for point in pts]
    py = [point[1] for point in pts]
    x1 = round(min(px) / width, 6)
    x2 = round(min(width, max(px) + 1) / width, 6)
    y1 = round(min(py) / height, 6)
    y2 = round(min(height, max(py) + 1) / height, 6)
    bw = round(x2 - x1, 6)
    bh = round(y2 - y1, 6)
    if bw <= 0 or bh <= 0 or bw * bh > MOTION_MAX_AREA:
        return None
    box_area = max(1, (max(px) - min(px) + 1) * (max(py) - min(py) + 1))
    edge_penalty = 0.7 if (x1 < 0.02 or x2 > 0.98 or y1 < 0.02 or y2 > 0.98) else 1.0
    return (strength / (box_area**0.5)) * edge_penalty, {"x": x1, "y": y1, "w": bw, "h": bh}


def find_motion_candidates(
    frames: np.ndarray,
    timestamps: list[float],
    *,
    max_crops: int = 3,
    duration: float | None = None,
) -> list[MotionCandidate]:
    """Select up to ``max_crops`` diverse peak-motion boxes via 3-frame temporal intersection."""
    count = len(frames)
    if count < 2 or max_crops < 1:
        return []
    height, width = frames.shape[1], frames.shape[2]
    step = 2 if count >= 6 else 1
    deltas = np.empty((count, height, width), dtype=np.float32)
    mask_h1 = max(1, height // 12)
    mask_w1 = max(1, (width * 36) // 100)
    mask_h2 = max(1, height // 9)
    mask_x2 = max(0, width - (width * 19) // 100)
    for i in range(count):
        cur = frames[i]
        if i == 0:
            delta = _delta(cur, frames[min(count - 1, step)])
        elif i == count - 1:
            delta = _delta(cur, frames[max(0, i - step)])
        else:
            delta = np.minimum(
                _delta(cur, frames[max(0, i - step)]),
                _delta(cur, frames[min(count - 1, i + step)]),
            )
        # Mask top-left timestamp overlay and top-right camera watermark.
        delta[:mask_h1, :mask_w1] = 0.0
        delta[:mask_h2, mask_x2:] = 0.0
        # Attenuate blown-out IR / motion-activated lamp flares.
        delta = np.where(cur > 240.0, delta * 0.1, delta)
        med = float(np.median(delta))
        if med > 6.0:
            delta = np.maximum(0.0, delta - med * 2.0)
        deltas[i] = delta

    # Suppress persistently oscillating background regions (e.g. swaying foliage).
    if count >= 10:
        bg_noise = np.percentile(deltas, 75, axis=0)
        deltas = np.maximum(0.0, deltas - bg_noise * 1.5)

    scored: list[MotionCandidate] = []
    for i in range(count):
        found = _cluster_box(deltas[i], width, height)
        if found is None:
            continue
        score, box = found
        scored.append(MotionCandidate(timestamps[i], box, score))

    if not scored:
        return []

    scored.sort(key=lambda item: item.strength, reverse=True)
    floor = scored[0].strength * 0.2
    strong = [cand for cand in scored if cand.strength >= floor]
    min_gap = min(1.5, max(0.8, (duration or 10.0) / max(4, max_crops * 4)))
    picked: list[MotionCandidate] = []
    for cand in strong:
        if any(abs(cand.timestamp_sec - existing.timestamp_sec) < min_gap for existing in picked):
            continue
        picked.append(cand)
        if len(picked) == max_crops:
            break
    if len(picked) < max_crops:
        for cand in strong:
            if any(abs(cand.timestamp_sec - existing.timestamp_sec) < 0.45 for existing in picked):
                continue
            picked.append(cand)
            if len(picked) == max_crops:
                break
    picked.sort(key=lambda item: item.timestamp_sec)
    return picked


def decode_gray_grid(
    raw: bytes,
    fps: float,
    duration: float | None,
    *,
    width: int = MOTION_GRID_WIDTH,
    height: int = MOTION_GRID_HEIGHT,
) -> tuple[np.ndarray, list[float]]:
    frame_bytes = width * height
    count = len(raw) // frame_bytes
    if count == 0:
        return np.empty((0, height, width), dtype=np.float32), []
    arr = (
        np.frombuffer(raw[: count * frame_bytes], dtype=np.uint8)
        .reshape(count, height, width)
        .astype(np.float32)
    )
    max_t = max(0.0, duration - 0.05) if duration is not None and duration > 0 else None
    timestamps = []
    for i in range(count):
        t = (i + 0.5) / fps
        if max_t is not None:
            t = min(t, max_t)
        timestamps.append(round(max(0.0, t), 2))
    return arr, timestamps


def match_detector_box(
    detections: list[dict[str, float | str]],
    motion_box: dict[str, float],
    kind: str | None = None,
) -> dict[str, float] | None:
    """Return the closest overlapping detector box to ``motion_box``, or None."""
    mx1 = motion_box["x"]
    my1 = motion_box["y"]
    mx2 = mx1 + motion_box["w"]
    my2 = my1 + motion_box["h"]
    mcx = (mx1 + mx2) / 2
    mcy = (my1 + my2) / 2
    motion_area = max(1e-6, motion_box["w"] * motion_box["h"])
    pad_x = max(0.05, motion_box["w"] * 0.5)
    pad_y = max(0.05, motion_box["h"] * 0.5)
    matches = []
    for det in detections:
        if kind is not None and det["kind"] != kind:
            continue
        x1, y1, x2, y2 = (float(det[k]) for k in ("x1", "y1", "x2", "y2"))
        det_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if det_area <= 0:
            continue
        overlap = iou_xyxy((x1, y1, x2, y2), (mx1, my1, mx2, my2))
        dcx, dcy = (x1 + x2) / 2, (y1 + y2) / 2
        area_ratio = det_area / motion_area
        center_match = (
            (mx1 - pad_x <= dcx <= mx2 + pad_x and my1 - pad_y <= dcy <= my2 + pad_y)
            or (x1 <= mcx <= x2 and y1 <= mcy <= y2)
        )
        if overlap >= 0.15 or (center_match and 0.25 <= area_ratio <= 6.0):
            dist = (dcx - mcx) ** 2 + (dcy - mcy) ** 2
            matches.append((overlap, -dist, float(det["confidence"]), x1, y1, x2, y2))
    if not matches:
        return None
    _, _, _, x1, y1, x2, y2 = max(matches)
    w, h = round(x2 - x1, 6), round(y2 - y1, 6)
    if w <= 0 or h <= 0:
        return None
    return {"x": round(x1, 6), "y": round(y1, 6), "w": w, "h": h}


async def scan_motion_candidates(
    run_process,
    ffmpeg: str,
    path: Path,
    duration: float | None,
    *,
    max_crops: int = 3,
) -> list[MotionCandidate]:
    fps = sample_fps(duration)
    code, raw = await run_process(motion_grid_command(ffmpeg, path, fps), timeout=15)
    if code != 0 or not raw:
        return []
    return await asyncio.to_thread(
        _candidates_from_raw, raw, fps, duration, max_crops
    )


def _candidates_from_raw(
    raw: bytes, fps: float, duration: float | None, max_crops: int
) -> list[MotionCandidate]:
    frames, timestamps = decode_gray_grid(raw, fps, duration)
    return find_motion_candidates(frames, timestamps, max_crops=max_crops, duration=duration)
