"""Class-agnostic multi-crop selection for a video clip from frame-indexed motion tracks.

The clip is sampled once through an ffmpeg ``fps`` filter. Every candidate keeps the index of the
sampled frame it came from, and its JPEG is decoded again through the same filter chain, so a box
is always cropped from the frame it was found in. Moving regions come from the shared
:mod:`.motion_detector` engine against the clip's median background and are linked into tracks;
the crop budget goes to distinct tracks before any track gets a second view.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import DetectorConfig
from .geometry import iou_xyxy
from .motion_detector import foreground_boxes, foreground_delta, link_tracks

MOTION_GRID_WIDTH = 320
MOTION_GRID_HEIGHT = 180
MOTION_MAX_FRAMES = 48
MOTION_MAX_FPS = 2.0
MAX_CLIP_SEC = 600
# A sample whose foreground covers more than this fraction is a global change (exposure, shake).
MOTION_MAX_AREA = 0.60
MIN_MULTI_CROP_EDGE = 260
MOTION_CONFIG = DetectorConfig(kind="motion_diff")
DECODE_TIMEOUT_SEC = 30


@dataclass(frozen=True)
class MotionCandidate:
    frame_index: int
    timestamp_sec: float
    box: dict[str, float]
    strength: float
    track_id: int


def sample_fps(duration: float | None) -> float:
    """Sampling rate that spreads at most ``MOTION_MAX_FRAMES`` samples across the whole clip.

    With an unknown duration the clip is decoded at the full rate and thinned afterwards.
    """
    if duration is None or duration <= 0:
        return MOTION_MAX_FPS
    return min(MOTION_MAX_FPS, MOTION_MAX_FRAMES / duration)


def _input_args(path: Path) -> list[str]:
    return ["-f", "mov", "-protocol_whitelist", "file", "-i", str(path)]


def _fps_filter(fps: float) -> str:
    # Both decodes must use the identical filter so frame indices agree.
    return f"fps={fps:.6f}"


def motion_grid_command(ffmpeg: str, path: Path, fps: float) -> list[str]:
    return [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        *_input_args(path),
        "-vf",
        f"{_fps_filter(fps)},scale={MOTION_GRID_WIDTH}:{MOTION_GRID_HEIGHT}",
        "-frames:v",
        str(math.ceil(MAX_CLIP_SEC * fps) + 1),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]


def sampled_frames_command(
    ffmpeg: str, path: Path, fps: float, indices: Sequence[int], max_width: int
) -> list[str]:
    selected = "+".join(f"eq(n\\,{index})" for index in indices)
    return [
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        *_input_args(path),
        "-vf",
        f"{_fps_filter(fps)},select={selected},scale='min({max_width},iw)':-2",
        "-fps_mode",
        "passthrough",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "pipe:1",
    ]


def split_jpegs(data: bytes) -> list[bytes]:
    """Split concatenated ffmpeg MJPEG output into its JPEG images."""
    if not data:
        return []
    parts = data.split(b"\xff\xd9\xff\xd8")
    return [
        (b"" if i == 0 else b"\xff\xd8") + part + (b"" if i == len(parts) - 1 else b"\xff\xd9")
        for i, part in enumerate(parts)
    ]


def decode_gray_grid(raw: bytes) -> np.ndarray:
    frame_bytes = MOTION_GRID_WIDTH * MOTION_GRID_HEIGHT
    count = len(raw) // frame_bytes
    return (
        np.frombuffer(raw[: count * frame_bytes], dtype=np.uint8)
        .reshape(count, MOTION_GRID_HEIGHT, MOTION_GRID_WIDTH)
        .astype(np.float32)
    )


def thin_indices(count: int, limit: int = MOTION_MAX_FRAMES) -> list[int]:
    """At most ``limit`` sample indices spread evenly over ``count`` samples."""
    if count <= limit:
        return list(range(count))
    return sorted({round(i * (count - 1) / (limit - 1)) for i in range(limit)})


def _pixel_bounds(box, rows: int, cols: int) -> tuple[int, int, int, int]:
    x1 = max(0, math.floor(box["x"] * cols))
    y1 = max(0, math.floor(box["y"] * rows))
    x2 = min(cols, math.ceil((box["x"] + box["w"]) * cols))
    y2 = min(rows, math.ceil((box["y"] + box["h"]) * rows))
    return x1, y1, x2, y2


def find_motion_candidates(
    frames: np.ndarray,
    timestamps: Sequence[float],
    *,
    max_crops: int = 3,
    indices: Sequence[int] | None = None,
    exclude: Sequence[dict[str, float]] = (),
) -> list[MotionCandidate]:
    """Pick up to ``max_crops`` views of what moved: one per track first, strongest track first.

    ``frames`` are luma grids in clip order, ``timestamps`` their times in seconds and
    ``indices`` the sample indices to report (default: positions in ``frames``). Regions in
    ``exclude`` (normalized ``x``/``y``/``w``/``h``) are ignored. Returns candidates in time order.
    """
    count = len(frames)
    if count < 3 or max_crops < 1:
        return []
    indices = list(range(count)) if indices is None else list(indices)
    rows, cols = frames.shape[1], frames.shape[2]
    threshold = float(MOTION_CONFIG.diff_threshold)
    background = np.median(frames, axis=0)
    deltas = np.stack([foreground_delta(frame, background) for frame in frames])
    for region in exclude:
        x1, y1, x2, y2 = _pixel_bounds(region, rows, cols)
        deltas[:, y1:y2, x1:x2] = 0.0
    # Pixels that differ from the background in many samples (foliage, water, flicker) carry
    # less evidence of a subject. This only weighs ranking; no region is removed.
    weight = threshold / (threshold + np.percentile(deltas, 75, axis=0))

    per_frame = [
        [] if float(np.mean(delta > threshold)) > MOTION_MAX_AREA else foreground_boxes(delta, MOTION_CONFIG)
        for delta in deltas
    ]
    views: dict[int, list[MotionCandidate]] = {}
    for i, boxes in enumerate(link_tracks(per_frame, [t * 1000 for t in timestamps])):
        for found in boxes:
            box = {
                "x": round(found.x1, 6),
                "y": round(found.y1, 6),
                "w": round(found.x2 - found.x1, 6),
                "h": round(found.y2 - found.y1, 6),
            }
            x1, y1, x2, y2 = _pixel_bounds(box, rows, cols)
            region = deltas[i, y1:y2, x1:x2] * weight[y1:y2, x1:x2]
            # Matched-filter signal-to-noise ratio of a uniform blob.
            strength = float(region.mean()) / threshold * math.sqrt(region.size)
            views.setdefault(found.track_id, []).append(
                MotionCandidate(indices[i], timestamps[i], box, round(strength, 4), found.track_id)
            )

    tracks = sorted(views.values(), key=lambda v: -max(c.strength for c in v))
    picked = [max(track, key=lambda c: c.strength) for track in tracks[:max_crops]]
    # Further views of each track, strongest track first, as far in time from its picked views.
    while len(picked) < max_crops:
        before = len(picked)
        for track in tracks:
            chosen = [c.timestamp_sec for c in picked if c.track_id == track[0].track_id]
            remaining = [c for c in track if c.timestamp_sec not in chosen]
            if not remaining:
                continue
            picked.append(
                max(
                    remaining,
                    key=lambda c: (min(abs(c.timestamp_sec - t) for t in chosen), c.strength),
                )
            )
            if len(picked) == max_crops:
                break
        if len(picked) == before:
            break
    picked.sort(key=lambda c: (c.timestamp_sec, -c.strength))
    return picked


def stationary_detection_indices(
    frame_detections: Sequence[Sequence[dict[str, float | str]]],
    frame_times: Sequence[float],
    *,
    iou_threshold: float = 0.70,
    min_span_sec: float = 1.0,
) -> list[frozenset[int]]:
    """Flag detections that remain in place across the sampled frames (e.g. parked vehicles)."""
    count = len(frame_detections)
    if count < 2 or not frame_times or (max(frame_times) - min(frame_times)) < min_span_sec:
        return [frozenset() for _ in frame_detections]
    min_frames = max(2, math.ceil(count * 0.75))
    boxes_per_frame = [
        [(det["kind"], (float(det["x1"]), float(det["y1"]), float(det["x2"]), float(det["y2"]))) for det in dets]
        for dets in frame_detections
    ]
    flags: list[frozenset[int]] = []
    for frame_boxes in boxes_per_frame:
        stationary = {
            idx
            for idx, (dkind, dbox) in enumerate(frame_boxes)
            if sum(
                1
                for other in boxes_per_frame
                if any(okind == dkind and iou_xyxy(dbox, obox) >= iou_threshold for okind, obox in other)
            )
            >= min_frames
        }
        flags.append(frozenset(stationary))
    return flags


def align_crop_box(detector_box: dict[str, float], motion_box: dict[str, float]) -> dict[str, float]:
    """Preserve spatial coverage of adjacent motion bounded around a matched detector box."""
    dx1, dy1 = detector_box["x"], detector_box["y"]
    dx2, dy2 = dx1 + detector_box["w"], dy1 + detector_box["h"]
    mx1, my1 = motion_box["x"], motion_box["y"]
    mx2, my2 = mx1 + motion_box["w"], my1 + motion_box["h"]
    reach_x = max(0.05, detector_box["w"] * 0.5)
    reach_y = max(0.05, detector_box["h"] * 0.35)
    ux1 = max(0.0, min(dx1, max(mx1, dx1 - reach_x)))
    uy1 = max(0.0, min(dy1, max(my1, dy1 - reach_y)))
    ux2 = min(1.0, max(dx2, min(mx2, dx2 + reach_x)))
    uy2 = min(1.0, max(dy2, min(my2, dy2 + reach_y)))
    return {
        "x": round(ux1, 6),
        "y": round(uy1, 6),
        "w": round(ux2 - ux1, 6),
        "h": round(uy2 - uy1, 6),
    }


def _match_detector_entry(
    detections: Sequence[dict[str, float | str]],
    motion_box: dict[str, float],
    kind: str | None = None,
    *,
    stationary_indices: frozenset[int] = frozenset(),
    excluded_indices: frozenset[int] = frozenset(),
) -> tuple[int, dict[str, float]] | None:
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
    for idx, det in enumerate(detections):
        if idx in excluded_indices:
            continue
        if kind is not None and det["kind"] != kind:
            continue
        x1, y1, x2, y2 = (float(det[k]) for k in ("x1", "y1", "x2", "y2"))
        det_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if det_area <= 0:
            continue
        inter_area = max(0.0, min(x2, mx2) - max(x1, mx1)) * max(0.0, min(y2, my2) - max(y1, my1))
        if inter_area <= 0:
            continue
        stationary = idx in stationary_indices
        if stationary and (inter_area / motion_area) < 0.5:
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
            matches.append((not stationary, overlap, -dist, float(det["confidence"]), idx, x1, y1, x2, y2))
    if not matches:
        return None
    _, _, _, _, idx, x1, y1, x2, y2 = max(matches)
    w, h = round(x2 - x1, 6), round(y2 - y1, 6)
    if w <= 0 or h <= 0:
        return None
    return idx, {"x": round(x1, 6), "y": round(y1, 6), "w": w, "h": h}


def match_detector_box(
    detections: list[dict[str, float | str]],
    motion_box: dict[str, float],
    kind: str | None = None,
    *,
    stationary_indices: frozenset[int] = frozenset(),
) -> dict[str, float] | None:
    """Return the closest overlapping detector box to ``motion_box``, or None."""
    matched = _match_detector_entry(detections, motion_box, kind, stationary_indices=stationary_indices)
    return matched[1] if matched is not None else None


@dataclass(frozen=True)
class _CropItem:
    jpeg: bytes
    box: dict[str, float]
    timestamp_sec: float
    source: str
    strength: float
    group_key: tuple[object, ...]
    priority: int = 0


def _pick_diverse(pool: Sequence[_CropItem], limit: int, picked: list[_CropItem]) -> None:
    if not pool or len(picked) >= limit:
        return
    chosen_ids = {id(item) for item in picked}
    seen_groups = {item.group_key for item in picked}
    chosen_times = [item.timestamp_sec for item in picked]

    groups: dict[tuple[object, ...], list[_CropItem]] = {}
    for item in pool:
        if item.group_key not in seen_groups:
            groups.setdefault(item.group_key, []).append(item)

    # Pass 1: one best view per unseen subject/track group, preserving track & same-frame diversity.
    reps = [max(items, key=lambda item: (item.priority, item.strength)) for items in groups.values()]
    while len(picked) < limit and reps:
        if not chosen_times:
            best = max(reps, key=lambda item: (item.priority, item.strength))
        else:
            top_prio = max(item.priority for item in reps)
            tier = [item for item in reps if item.priority == top_prio]
            if top_prio > 0 or all(item.source == "motion" for item in tier):
                best = max(tier, key=lambda item: item.strength)
            else:
                best = max(
                    tier,
                    key=lambda item: (min(abs(item.timestamp_sec - t) for t in chosen_times), item.strength),
                )
        picked.append(best)
        chosen_ids.add(id(best))
        seen_groups.add(best.group_key)
        chosen_times.append(best.timestamp_sec)
        reps.remove(best)

    # Pass 2: fill remaining budget with views furthest in time from already-chosen timestamps.
    remaining = [item for item in pool if id(item) not in chosen_ids]
    while len(picked) < limit and remaining:
        if not chosen_times:
            best = max(remaining, key=lambda item: (item.priority, item.strength))
        else:
            best = max(
                remaining,
                key=lambda item: (
                    min(abs(item.timestamp_sec - t) for t in chosen_times),
                    item.priority,
                    item.strength,
                ),
            )
        picked.append(best)
        chosen_ids.add(id(best))
        chosen_times.append(best.timestamp_sec)
        remaining.remove(best)


def select_crop_items(
    candidates: Sequence[MotionCandidate],
    jpegs: dict[int, bytes],
    detections_by_index: dict[int, list[dict[str, float | str]]],
    *,
    kind: str | None = None,
    max_crops: int = 3,
) -> list[tuple[bytes, dict[str, float], float, str, float]]:
    """Refine motion candidates with non-stationary detector hits and select up to ``max_crops`` views."""
    unique_indices = sorted({cand.frame_index for cand in candidates if cand.frame_index in jpegs})
    if not unique_indices or max_crops < 1:
        return []
    frame_times_by_idx = {cand.frame_index: cand.timestamp_sec for cand in candidates}
    frame_dets = [detections_by_index.get(idx, []) for idx in unique_indices]
    frame_times = [frame_times_by_idx[idx] for idx in unique_indices]
    stationary_per_idx = dict(
        zip(unique_indices, stationary_detection_indices(frame_dets, frame_times), strict=True)
    )

    det_items: list[_CropItem] = []
    motion_items: list[_CropItem] = []
    used_det: set[tuple[int, int]] = set()
    unmatched_frames: dict[int, tuple[bytes, float, float]] = {}
    for cand in sorted(candidates, key=lambda c: (-c.strength, c.timestamp_sec)):
        jpeg = jpegs.get(cand.frame_index)
        if jpeg is None:
            continue
        dets = detections_by_index.get(cand.frame_index, [])
        stationary = stationary_per_idx[cand.frame_index]
        excluded = frozenset(didx for fidx, didx in used_det if fidx == cand.frame_index)
        matched = _match_detector_entry(
            dets, cand.box, kind, stationary_indices=stationary, excluded_indices=excluded
        )
        if matched is not None:
            didx, det_box = matched
            used_det.add((cand.frame_index, didx))
            box = align_crop_box(det_box, cand.box)
            det_items.append(
                _CropItem(jpeg, box, cand.timestamp_sec, "detector", cand.strength, ("track", cand.track_id), 1)
            )
        else:
            motion_items.append(
                _CropItem(jpeg, cand.box, cand.timestamp_sec, "motion", cand.strength, ("track", cand.track_id), 0)
            )
            prev = unmatched_frames.get(cand.frame_index)
            if prev is None or cand.strength > prev[2]:
                unmatched_frames[cand.frame_index] = (jpeg, cand.timestamp_sec, cand.strength)

    # Recover non-stationary subjects on frames whose strongest motion blob was rain/glare.
    for frame_index, (jpeg, ts, strength) in unmatched_frames.items():
        dets = detections_by_index.get(frame_index, [])
        stationary = stationary_per_idx[frame_index]
        for didx, det in enumerate(dets):
            if didx in stationary or (frame_index, didx) in used_det:
                continue
            if kind is not None and det["kind"] != kind:
                continue
            x1, y1, x2, y2 = (float(det[k]) for k in ("x1", "y1", "x2", "y2"))
            w, h = round(x2 - x1, 6), round(y2 - y1, 6)
            if w <= 0 or h <= 0:
                continue
            used_det.add((frame_index, didx))
            det_box = {"x": round(x1, 6), "y": round(y1, 6), "w": w, "h": h}
            det_items.append(
                _CropItem(jpeg, det_box, ts, "detector", strength * 0.9, ("det", frame_index, didx), 0)
            )

    picked: list[_CropItem] = []
    _pick_diverse(det_items, max_crops, picked)
    _pick_diverse(motion_items, max_crops, picked)

    picked.sort(key=lambda item: (item.timestamp_sec, -item.strength))
    return [(item.jpeg, item.box, item.timestamp_sec, item.source, item.strength) for item in picked]


async def scan_motion_candidates(
    run_process,
    ffmpeg: str,
    path: Path,
    duration: float | None,
    *,
    max_crops: int = 3,
    exclude: Sequence[dict[str, float]] = (),
) -> tuple[list[MotionCandidate], float]:
    """Motion candidates across the whole clip, and the sampling rate their indices refer to."""
    fps = sample_fps(duration)
    code, raw = await run_process(motion_grid_command(ffmpeg, path, fps), timeout=DECODE_TIMEOUT_SEC)
    if code != 0 or not raw:
        return [], fps
    return await asyncio.to_thread(_candidates_from_raw, raw, fps, max_crops, exclude), fps


def _candidates_from_raw(
    raw: bytes, fps: float, max_crops: int, exclude: Sequence[dict[str, float]]
) -> list[MotionCandidate]:
    frames = decode_gray_grid(raw)
    indices = thin_indices(len(frames))
    return find_motion_candidates(
        frames[indices],
        [round(index / fps, 2) for index in indices],
        max_crops=max_crops,
        indices=indices,
        exclude=exclude,
    )


async def extract_sampled_frames(
    run_process,
    ffmpeg: str,
    path: Path,
    fps: float,
    indices: Sequence[int],
    max_width: int,
) -> dict[int, bytes]:
    """JPEGs of the given sample indices, decoded exactly; empty when they cannot be matched."""
    wanted = sorted(set(indices))
    if not wanted:
        return {}
    code, data = await run_process(
        sampled_frames_command(ffmpeg, path, fps, wanted, max_width), timeout=DECODE_TIMEOUT_SEC
    )
    jpegs = split_jpegs(data) if code == 0 else []
    if len(jpegs) != len(wanted):
        return {}
    return dict(zip(wanted, jpegs, strict=True))
