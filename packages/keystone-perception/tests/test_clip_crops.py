import numpy as np

from keystone_perception.clip_crops import (
    MOTION_MAX_FRAMES,
    MotionCandidate,
    align_crop_box,
    find_motion_candidates,
    match_detector_box,
    sample_fps,
    select_crop_items,
    split_jpegs,
    stationary_detection_indices,
    thin_indices,
)


def _blank_frames(count=8, width=320, height=180, value=40.0):
    return np.full((count, height, width), value, dtype=np.float32)


def _times(count, step=0.5):
    return [round(i * step, 2) for i in range(count)]


def test_sample_fps_covers_the_whole_clip():
    assert sample_fps(None) == 2.0
    assert sample_fps(5.0) == 2.0
    assert sample_fps(24.0) == 2.0
    for duration in (40.0, 60.0, 600.0):
        # The last sample lands at the end of the clip, however long it is.
        assert MOTION_MAX_FRAMES / sample_fps(duration) >= duration


def test_thin_indices_spreads_samples_over_long_unknown_clips():
    assert thin_indices(10) == list(range(10))
    thinned = thin_indices(1200)
    assert len(thinned) == MOTION_MAX_FRAMES
    assert thinned[0] == 0 and thinned[-1] == 1199


def test_split_jpegs_separates_concatenated_images():
    a = b"\xff\xd8aaa\xff\xd9"
    b = b"\xff\xd8bbb\xff\xd9"
    assert split_jpegs(a + b + a) == [a, b, a]
    assert split_jpegs(a) == [a]
    assert split_jpegs(b"") == []


def test_moving_blob_gets_views_spread_in_time():
    frames = _blank_frames(12)
    for i in range(12):
        x = 20 + i * 22
        frames[i, 90:115, x : x + 22] = 190.0

    cands = find_motion_candidates(frames, _times(12), max_crops=3)
    assert len(cands) == 3
    times = [c.timestamp_sec for c in cands]
    assert times == sorted(times) and times[-1] - times[0] >= 2.0
    assert [c.frame_index for c in cands] == [int(t / 0.5) for t in times]
    for cand in cands:
        assert 0.45 <= cand.box["y"] <= 0.65
        assert cand.box["w"] < 0.35 and cand.box["h"] < 0.35


def test_subject_only_in_second_sample_is_picked_from_that_sample():
    frames = _blank_frames(8)
    frames[1, 100:130, 150:180] = 200.0
    cands = find_motion_candidates(frames, _times(8), max_crops=1)
    assert len(cands) == 1
    assert cands[0].frame_index == 1


def test_concurrent_movers_each_get_a_crop():
    frames = _blank_frames(10)
    for i in range(10):
        frames[i, 30:60, 20 + i * 10 : 50 + i * 10] = 220.0  # strong mover
        frames[i, 130:146, 300 - i * 8 : 316 - i * 8] = 90.0  # weak small mover
    cands = find_motion_candidates(frames, _times(10), max_crops=2)
    assert len(cands) == 2
    assert len({c.track_id for c in cands}) == 2
    assert sorted(c.box["y"] > 0.5 for c in cands) == [False, True]


def test_corner_motion_is_kept_unless_excluded():
    frames = _blank_frames(8)
    for i in range(8):
        frames[i, 4:24, 10 + i * 8 : 30 + i * 8] = 200.0
    assert find_motion_candidates(frames, _times(8), max_crops=1)
    overlay = {"x": 0.0, "y": 0.0, "w": 0.4, "h": 0.2}
    assert find_motion_candidates(frames, _times(8), max_crops=1, exclude=[overlay]) == []


def test_lamp_flicker_ranks_below_a_moving_animal():
    frames = _blank_frames(8, value=30.0)
    for i in range(8):
        if i % 2 == 0:
            frames[i, 60:100, 10:50] = 254.0
        x = 180 + i * 12
        frames[i, 100:120, x : x + 20] = 170.0
    cands = find_motion_candidates(frames, _times(8), max_crops=1)
    assert len(cands) == 1
    assert cands[0].box["x"] > 0.45


def test_persistent_background_oscillation_ranks_below_transient_subject():
    frames = np.full((16, 180, 320), 60.0, dtype=np.float32)
    # Large wind-swaying patch oscillating throughout the whole clip.
    for i in range(16):
        frames[i, 30:70, 90:130] = 140.0 if (i % 3 == 0) else 60.0
    # Smaller transient subject crossing briefly at frame 8.
    frames[8, 120:136, 220:240] = 210.0

    candidates = find_motion_candidates(frames, _times(16), max_crops=1)
    assert len(candidates) == 1
    assert candidates[0].frame_index == 8
    assert candidates[0].box["x"] > 0.6
    assert candidates[0].box["y"] > 0.6


def test_too_few_samples_yield_no_candidates():
    frames = _blank_frames(2)
    frames[1, 100:130, 150:180] = 200.0
    assert find_motion_candidates(frames, _times(2), max_crops=2) == []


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


def test_match_detector_box_rejects_disjoint_and_grazing_stationary_boxes():
    # A vertical raindrop streak below a parked van has zero overlap and must not match.
    rain_streak = {"x": 0.52, "y": 0.38, "w": 0.12, "h": 0.62}
    parked_van = {
        "kind": "vehicle",
        "label": "van",
        "confidence": 0.93,
        "x1": 0.45,
        "y1": 0.13,
        "x2": 0.72,
        "y2": 0.34,
    }
    assert match_detector_box([parked_van], rain_streak) is None

    # A stationary vehicle grazing the edge of a moving person's motion box is skipped
    # when its overlap covers < 50% of the motion box, letting the moving person win.
    person_motion = {"x": 0.63, "y": 0.05, "w": 0.14, "h": 0.60}
    courier = {
        "kind": "person",
        "label": "person",
        "confidence": 0.82,
        "x1": 0.68,
        "y1": 0.16,
        "x2": 0.77,
        "y2": 0.52,
    }
    assert match_detector_box([parked_van, courier], person_motion, stationary_indices=frozenset({0})) == {
        "x": 0.68,
        "y": 0.16,
        "w": 0.09,
        "h": 0.36,
    }

    # A stationary perched bird whose internal motion is covered (>= 50%) still matches.
    bird = {
        "kind": "animal",
        "label": "bird",
        "confidence": 0.85,
        "x1": 0.40,
        "y1": 0.30,
        "x2": 0.55,
        "y2": 0.50,
    }
    head_motion = {"x": 0.44, "y": 0.32, "w": 0.06, "h": 0.08}
    assert match_detector_box([bird], head_motion, stationary_indices=frozenset({0})) == {
        "x": 0.40,
        "y": 0.30,
        "w": 0.15,
        "h": 0.20,
    }


def test_align_crop_box_preserves_bounded_adjacent_motion():
    person = {"x": 0.68, "y": 0.20, "w": 0.08, "h": 0.30}
    # Motion extends rightward (carried package / bin lid) and far upward (rain streak).
    motion = {"x": 0.66, "y": 0.00, "w": 0.16, "h": 0.80}
    aligned = align_crop_box(person, motion)
    # Rightward reach includes adjacent action within reach_x (0.05); vertical streak is clamped.
    assert aligned["x"] == 0.66
    assert aligned["x"] + aligned["w"] == 0.81
    assert aligned["y"] == 0.095
    assert aligned["y"] + aligned["h"] == 0.605


def test_select_crop_items_recovers_moving_subject_from_rain_and_keeps_pure_motion():
    parked_van = {
        "kind": "vehicle",
        "label": "van",
        "confidence": 0.93,
        "x1": 0.45,
        "y1": 0.13,
        "x2": 0.72,
        "y2": 0.34,
    }
    person_t0 = {
        "kind": "person",
        "label": "person",
        "confidence": 0.82,
        "x1": 0.68,
        "y1": 0.16,
        "x2": 0.77,
        "y2": 0.52,
    }
    person_t2 = {
        "kind": "person",
        "label": "person",
        "confidence": 0.84,
        "x1": 0.77,
        "y1": 0.25,
        "x2": 0.86,
        "y2": 0.57,
    }
    person_t8 = {
        "kind": "person",
        "label": "person",
        "confidence": 0.80,
        "x1": 0.74,
        "y1": 0.21,
        "x2": 0.81,
        "y2": 0.53,
    }
    # Stationary check flags only the parked van across all 4 frames.
    stat = stationary_detection_indices(
        [[parked_van, person_t0], [parked_van, person_t2], [parked_van], [parked_van, person_t8]],
        [0.0, 2.0, 4.0, 8.0],
    )
    assert stat == [frozenset({0}), frozenset({0}), frozenset({0}), frozenset({0})]

    cands = [
        MotionCandidate(0, 0.0, {"x": 0.63, "y": 0.05, "w": 0.14, "h": 0.60}, 86.0, 1),
        MotionCandidate(4, 2.0, {"x": 0.05, "y": 0.50, "w": 0.04, "h": 0.40}, 63.0, 2),
        MotionCandidate(8, 4.0, {"x": 0.52, "y": 0.38, "w": 0.12, "h": 0.62}, 118.0, 3),
        MotionCandidate(16, 8.0, {"x": 0.45, "y": 0.62, "w": 0.05, "h": 0.10}, 50.0, 4),
    ]
    jpegs = {0: b"f0", 4: b"f4", 8: b"f8", 16: b"f16"}
    dets = {
        0: [parked_van, person_t0],
        4: [parked_van, person_t2],
        8: [parked_van],
        16: [parked_van, person_t8],
    }
    picked = select_crop_items(cands, jpegs, dets, max_crops=3)
    assert [item[2] for item in picked] == [0.0, 2.0, 8.0]
    assert [item[3] for item in picked] == ["detector", "detector", "detector"]
    # None of the picked boxes are the stationary parked van (x=0.45).
    assert all(item[1]["x"] >= 0.60 for item in picked)

    # Pure motion clips with no detections fall back to motion candidates cleanly.
    pure = select_crop_items(cands[:2], jpegs, {0: [], 4: []}, max_crops=2)
    assert [item[3] for item in pure] == ["motion", "motion"]


def test_select_crop_items_preserves_same_frame_subjects_and_motion_track_diversity():
    # Two distinct moving subjects at the same timestamp both keep their detector crops.
    left_det = {"kind": "person", "label": "person", "confidence": 0.9, "x1": 0.10, "y1": 0.20, "x2": 0.22, "y2": 0.60}
    right_det = {"kind": "animal", "label": "dog", "confidence": 0.85, "x1": 0.70, "y1": 0.45, "x2": 0.85, "y2": 0.65}
    same_frame_cands = [
        MotionCandidate(0, 0.0, {"x": 0.10, "y": 0.20, "w": 0.12, "h": 0.40}, 80.0, 1),
        MotionCandidate(0, 0.0, {"x": 0.70, "y": 0.45, "w": 0.15, "h": 0.20}, 45.0, 2),
    ]
    same_frame_picked = select_crop_items(same_frame_cands, {0: b"f0"}, {0: [left_det, right_det]}, max_crops=2)
    assert len(same_frame_picked) == 2
    assert [item[3] for item in same_frame_picked] == ["detector", "detector"]
    assert sorted(round(item[1]["x"], 2) for item in same_frame_picked) == [0.10, 0.70]

    # When no detections exist, distinct motion tracks get one view each before a strong track gets repeat views.
    motion_only_cands = [
        MotionCandidate(0, 0.0, {"x": 0.10, "y": 0.20, "w": 0.10, "h": 0.20}, 100.0, 1),
        MotionCandidate(4, 2.0, {"x": 0.15, "y": 0.20, "w": 0.10, "h": 0.20}, 95.0, 1),
        MotionCandidate(8, 4.0, {"x": 0.20, "y": 0.20, "w": 0.10, "h": 0.20}, 90.0, 1),
        MotionCandidate(12, 6.0, {"x": 0.25, "y": 0.20, "w": 0.10, "h": 0.20}, 85.0, 1),
        MotionCandidate(6, 3.0, {"x": 0.75, "y": 0.50, "w": 0.08, "h": 0.12}, 20.0, 2),
    ]
    jpegs = {cand.frame_index: f"f{cand.frame_index}".encode() for cand in motion_only_cands}
    motion_picked = select_crop_items(motion_only_cands, jpegs, {idx: [] for idx in jpegs}, max_crops=3)
    assert len(motion_picked) == 3
    # Track 2 (x=0.75, t=3.0) must be retained alongside Track 1's best (t=0.0) and farthest view (t=6.0).
    assert any(item[1]["x"] == 0.75 for item in motion_picked)
    assert [item[2] for item in motion_picked] == [0.0, 3.0, 6.0]
