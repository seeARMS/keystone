import numpy as np

from keystone_perception.clip_crops import (
    find_motion_candidates,
    match_detector_box,
    sample_fps,
)


def _blank_frames(count=8, width=320, height=180, value=40.0):
    return np.full((count, height, width), value, dtype=np.float32)


def test_sample_fps_bounds():
    assert sample_fps(None) == 2.0
    assert sample_fps(5.0) == 2.0
    assert sample_fps(24.0) == 2.0
    assert sample_fps(40.0) == 1.2
    assert sample_fps(60.0) == 1.0


def test_find_motion_candidates_tracks_moving_blob_and_spreads_timestamps():
    frames = _blank_frames(12)
    timestamps = [round(i * 0.5, 2) for i in range(12)]
    for i in range(12):
        x = 20 + i * 22
        frames[i, 90:115, x : x + 22] = 190.0

    cands = find_motion_candidates(frames, timestamps, max_crops=3, duration=6.0)
    assert len(cands) == 3
    assert [c.timestamp_sec for c in cands] == sorted(c.timestamp_sec for c in cands)
    for cand in cands:
        assert 0.45 <= cand.box["y"] <= 0.65
        assert cand.box["w"] < 0.35 and cand.box["h"] < 0.35


def test_find_motion_candidates_ignores_watermark_and_timestamp():
    frames = _blank_frames(8)
    timestamps = [round(i * 0.5, 2) for i in range(8)]
    for i in range(8):
        # Flashing timestamp top-left and watermark top-right only
        if i % 2 == 0:
            frames[i, 2:12, 4:100] = 220.0
            frames[i, 2:16, 265:315] = 220.0
    assert find_motion_candidates(frames, timestamps, max_crops=3, duration=4.0) == []


def test_find_motion_candidates_suppresses_blown_out_lamp_flare():
    frames = _blank_frames(8, value=30.0)
    timestamps = [round(i * 0.5, 2) for i in range(8)]
    for i in range(8):
        # Saturated lamp flicker (>240) on left vs real animal moving on right
        if i % 2 == 0:
            frames[i, 60:100, 10:50] = 254.0
        x = 180 + i * 12
        frames[i, 100:120, x : x + 20] = 170.0
    cands = find_motion_candidates(frames, timestamps, max_crops=3, duration=4.0)
    assert len(cands) >= 1
    assert all(cand.box["x"] > 0.45 for cand in cands)


def test_match_detector_box_refines_subject_without_hijacking_huge_background_car():
    motion_box = {"x": 0.42, "y": 0.55, "w": 0.06, "h": 0.08}
    parked_car = {
        "kind": "vehicle",
        "label": "car",
        "confidence": 0.95,
        "x1": 0.20,
        "y1": 0.30,
        "x2": 0.85,
        "y2": 0.90,
    }
    # Tiny squirrel in front of a giant parked car must NOT get hijacked.
    assert match_detector_box([parked_car], motion_box, kind=None) is None

    # Properly sized overlapping animal detection refines the motion box.
    fox = {
        "kind": "animal",
        "label": "cat",
        "confidence": 0.72,
        "x1": 0.40,
        "y1": 0.52,
        "x2": 0.52,
        "y2": 0.66,
    }
    matched = match_detector_box([parked_car, fox], motion_box, kind=None)
    assert matched == {"x": 0.4, "y": 0.52, "w": 0.12, "h": 0.14}


def test_find_motion_candidates_suppresses_persistent_background_oscillation():
    frames = np.full((16, 180, 320), 60.0, dtype=np.float32)
    timestamps = [round((i + 0.5) / 2.0, 2) for i in range(16)]
    # Large wind-swaying patch oscillating throughout the whole clip.
    for i in range(16):
        frames[i, 30:70, 90:130] = 140.0 if (i % 3 == 0) else 60.0
    # Smaller transient subject crossing briefly at frame 8.
    frames[8, 120:136, 220:240] = 210.0

    candidates = find_motion_candidates(frames, timestamps, max_crops=1, duration=8.0)
    assert len(candidates) == 1
    assert candidates[0].timestamp_sec == timestamps[8]
    assert candidates[0].box["x"] > 0.6
    assert candidates[0].box["y"] > 0.6

