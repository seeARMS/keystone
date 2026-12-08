"""Small-object motion crops, tracker pause-following, zone masking, and CLIP wildlife spotting."""

import asyncio
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from PIL import Image

from keystone.aiport import AiPortService, MotionCrops, PairedCameraState
from keystone.aiport_animal import _WILDLIFE_POSITIVE_PROMPTS, ClipAnimalSpotter
from keystone.aiport_detector import (
    MOTION_GRID_SHAPE,
    Detection,
    MotionGate,
    SmartDetectTracker,
    SmartZone,
    build_motion_zone_mask,
    center_crop_box,
)
from keystone.config import AiPortConfig, Config, EmbeddingsConfig
from keystone.embedder import CLIP_DIM, OllamaTextEmbedder

SIZE = (640 / 1920, 640 / 1080)  # a model-input crop of a 1920 x 1080 snapshot frame
SQUIRREL = (0.685, 0.375, 0.715, 0.425)  # box around a 30-pixel blob at (0.7, 0.4)


def _scene(*blobs: tuple[float, float, int], size: tuple[int, int] = (960, 540)) -> bytes:
    """Static textured frame with bright squares of ``blob_size`` pixels (at 960w scale) at normalized centers."""
    w, h = size
    y, x = np.indices((h, w))
    sx, sy = w / 960.0, h / 540.0
    pixels = 40 + (17 * (x // max(1, round(24 * sx))) + 29 * (y // max(1, round(18 * sy)))) % 60
    for bx, by, blob_size in blobs:
        cx, cy = round(bx * w), round(by * h)
        hx, hy = max(1, round(blob_size * sx / 2)), max(1, round(blob_size * sy / 2))
        pixels[max(0, cy - hy):min(h, cy + hy), max(0, cx - hx):min(w, cx + hx)] = 200
    buf = BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _gate(*frames: bytes) -> MotionGate:
    gate = MotionGate()
    gate.has_motion(_scene())
    for frame in (_scene(), _scene(), *frames):
        assert not gate.has_motion(frame)
    return gate


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def test_motion_blobs_find_compact_foreground_movers_and_drop_wakes_and_noise():
    gate = _gate(_scene((0.7, 0.4, 30)))
    [blob] = gate.motion_blobs(2)
    assert _center(blob) == pytest.approx((0.7, 0.4), abs=0.02)
    crop = center_crop_box(blob, *SIZE)
    assert (crop[2] - crop[0], crop[3] - crop[1]) == pytest.approx(SIZE)
    assert _center(crop) == pytest.approx((0.7, 0.4), abs=0.02)
    assert gate.motion_blobs(2, exclude=[SQUIRREL]) == []
    assert gate.motion_blobs(0) == []
    assert MotionGate().motion_blobs(1) == []

    # When an object vacates its old spot, the disoccluded wake has frame-to-frame motion
    # without background foreground and is dropped rather than stealing a crop slot.
    assert not gate.has_motion(_scene((0.3, 0.6, 30)))
    blobs = gate.motion_blobs(2)
    assert len(blobs) == 1
    assert _center(blobs[0]) == pytest.approx((0.3, 0.6), abs=0.02)

    # Two nearby movers produce two distinct tight boxes (never straddled onto dropped crop edges).
    two = _gate(_scene((0.25, 0.35, 30), (0.55, 0.35, 30))).motion_blobs(2)
    assert sorted(_center(b) for b in two) == [
        pytest.approx((0.25, 0.35), abs=0.02),
        pytest.approx((0.55, 0.35), abs=0.02),
    ]

    # Clamping near a frame corner keeps the centered crop inside [0, 1].
    [corner_blob] = _gate(_scene((0.97, 0.95, 30))).motion_blobs(1)
    assert center_crop_box(corner_blob, *SIZE) == pytest.approx((1 - SIZE[0], 1 - SIZE[1], 1.0, 1.0))

    # Scattered isolated single-cell speckles (16 cells total, none contiguous) do not trigger.
    scattered = _gate(_scene((0.7, 0.4, 30)))
    delta = np.zeros(MOTION_GRID_SHAPE, dtype=np.float32)
    for row in range(10, 90, 20):
        for col in range(10, 160, 40):
            delta[row, col] = 40.0
    scattered._last_local_delta = delta
    scattered._last_bg_delta = delta.copy()
    scattered._local_shift = 0.0
    assert scattered.motion_blobs(1, min_cells=8) == []
    assert scattered.motion_blobs(1, min_cells=0) != []  # min_cells <= 0 clamped safely


def test_motion_zone_mask_honors_smart_and_exclude_zones():
    gate = _gate(_scene((0.2, 0.2, 30), (0.7, 0.6, 30)))
    # Exclude zone covering top-left hides the (0.2, 0.2) mover, leaving only (0.7, 0.6).
    excl = [SmartZone(zone_id=1, polygon=[(0, 0), (400, 0), (400, 400), (0, 400)], object_types={"animal"})]
    mask = build_motion_zone_mask(MOTION_GRID_SHAPE, None, excl, {"animal"})
    blobs = gate.motion_blobs(2, mask=mask)
    assert len(blobs) == 1
    assert _center(blobs[0]) == pytest.approx((0.7, 0.6), abs=0.02)

    # Smart zone covering only the bottom-right half restricts motion proposals when no lines/loiter exist.
    smart = [SmartZone(zone_id=2, polygon=[(500, 400), (1000, 400), (1000, 1000), (500, 1000)], object_types={"animal"})]
    mask_smart = build_motion_zone_mask(MOTION_GRID_SHAPE, smart, [], {"animal"})
    blobs_smart = gate.motion_blobs(2, mask=mask_smart)
    assert len(blobs_smart) == 1
    assert _center(blobs_smart[0]) == pytest.approx((0.7, 0.6), abs=0.02)

    # With tripwires/loiter zones active, smart zones do not suppress outside-zone motion.
    mask_lines = build_motion_zone_mask(MOTION_GRID_SHAPE, smart, [], {"animal"}, has_lines_or_loiter=True)
    assert mask_lines is None


class _CropDetector:
    def __init__(self, crop_finds: list[Detection], *, whole_finds: list[Detection] | None = None) -> None:
        self.crop_finds = crop_finds
        self.nms_threshold = 0.45
        self.detect = AsyncMock(return_value=list(whole_finds or []))
        self.detect_crops = AsyncMock(side_effect=lambda _image, _crops: list(self.crop_finds))

    async def prepare(self) -> None:
        return None

    def crop_size_for_dimensions(self, _w: int, _h: int) -> tuple[float, float]:
        return SIZE

    def crop_size(self, _image: bytes) -> tuple[float, float]:
        return SIZE


def _service(tmp_path, detector, *, motion_crops=1, crop_types=None, clip_animals=False, embedder=None):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.enabled = True
    cfg.aiport.motion_crops = motion_crops
    if crop_types is not None:
        cfg.aiport.motion_crop_types = list(crop_types)
    cfg.aiport.motion_crop_clip_animals = clip_animals
    cfg.aiport.snapshot_max_width = 0
    cfg.acceleration.ffmpeg_hwaccel = "none"
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=detector, embedder=embedder)
    cam = PairedCameraState(device_id="COOP", stream_url="rtsp://localhost/coop")
    cam.tracker = SmartDetectTracker(device_id=cam.device_id, snapshots=svc.snapshots)
    svc._cameras[cam.device_id] = cam
    return svc, cam


def _det(box, confidence=0.70, kind="animal", *, from_crop=True, clip_verified=False):
    x1, y1, x2, y2 = box
    box_1000 = (round(x1 * 1000), round(y1 * 1000), max(1, round((x2 - x1) * 1000)), max(1, round((y2 - y1) * 1000)))
    return Detection(kind, confidence, box_1000, box, from_crop=from_crop, clip_verified=clip_verified)


def test_tracker_rejects_static_foreground_crop_but_confirms_moving_then_pausing_and_abrupt_stop():
    tracker = SmartDetectTracker(device_id="COOP", snapshots=SimpleNamespace(put=lambda *a: None))
    jpeg = _scene()
    # 1. Static foreground object (never moved: box_motion=False, box_fg=True) NEVER confirms, even at conf=0.95!
    static_box = (0.2, 0.2, 0.24, 0.28)
    evs = tracker.update(
        [_det(static_box, confidence=0.95, from_crop=True)],
        jpeg,
        wall_ms=1000,
        stream_ms=1000,
        box_motion_fn=lambda _b: False,
        box_foreground_fn=lambda _b: True,
    )
    assert evs == []
    assert tracker.crop_focus_boxes({"animal"}, 2) == []

    # 2. Moving crop animal (conf=0.65 < instant_confirm_conf=0.80) pauses on frame 2 -> confirms!
    evs1 = tracker.update(
        [_det(SQUIRREL, confidence=0.65, from_crop=True)],
        jpeg,
        wall_ms=2000,
        stream_ms=2000,
        box_motion_fn=lambda _b: True,
        box_foreground_fn=lambda _b: True,
    )
    assert evs1 == []  # tentative hit 1
    assert tracker.crop_focus_boxes({"animal"}, 2) == [SQUIRREL]

    evs2 = tracker.update(
        [_det(SQUIRREL, confidence=0.68, from_crop=True)],
        jpeg,
        wall_ms=2500,
        stream_ms=2500,
        box_motion_fn=lambda _b: False,  # paused!
        box_foreground_fn=lambda _b: True,
    )
    assert [e["edgeType"] for e in evs2] == ["enter"]
    tid = evs2[0]["descriptors"][0]["trackerID"]

    # 3. 1-frame miss during leave_grace retains crop focus so the next frame still scans it.
    tracker.update([], jpeg, wall_ms=3000, stream_ms=3000, box_motion_fn=lambda _b: False, box_foreground_fn=lambda _b: True)
    assert tracker.crop_focus_boxes({"animal"}, 2) == [SQUIRREL]

    # 4. Fast sprint then abrupt stop stays on the SAME tracker ID instead of flying past the gate.
    jumped = (0.50, 0.30, 0.53, 0.35)
    tracker.update(
        [_det(jumped, confidence=0.72, from_crop=True)],
        jpeg,
        wall_ms=3500,
        stream_ms=3500,
        box_motion_fn=lambda _b: True,
        box_foreground_fn=lambda _b: True,
    )
    evs_stop = tracker.update(
        [_det(jumped, confidence=0.74, from_crop=True)],
        jpeg,
        wall_ms=4000,
        stream_ms=4000,
        box_motion_fn=lambda _b: False,
        box_foreground_fn=lambda _b: True,
    )
    assert evs_stop and evs_stop[0]["descriptors"][0]["trackerID"] == tid

    # 5. Once stationary_timeout expires (2x for moved animal = 24s), focus clears and leave emits.
    leave = tracker.update(
        [_det(jumped, confidence=0.74, from_crop=True)],
        jpeg,
        wall_ms=30_000,
        stream_ms=30_000,
        box_motion_fn=lambda _b: False,
        box_foreground_fn=lambda _b: True,
    )
    assert any(e["edgeType"] == "leave" for e in leave)
    assert tracker.crop_focus_boxes({"animal"}, 2) == []


async def test_crop_pass_filters_types_dedupes_by_iou_and_passes_highres_to_verifier(tmp_path):
    hen = _det((0.30, 0.50, 0.45, 0.80), 0.9, from_crop=False)
    # hen_shifted overlaps hen with IoU = 0.483 >= 0.45 even though its center (0.4525) sits outside hen's x2 (0.45).
    hen_shifted = _det((0.305, 0.50, 0.60, 0.80), 0.7)
    person = _det(SQUIRREL, 0.8, kind="person")
    detector = _CropDetector([_det(SQUIRREL, 0.72), person, hen_shifted], whole_finds=[hen])
    svc, cam = _service(tmp_path, detector, motion_crops=1, crop_types=["animal"])
    svc.config.aiport.animal_clip_verify = True
    seen_verify_frames: list[bytes] = []

    async def spy_filter(frame_bytes, dets, recent, now, *, filter_fn=None):
        seen_verify_frames.append(frame_bytes)
        return dets

    svc.animal_verifier.filter = spy_filter  # type: ignore[method-assign]
    gate = _gate(_scene((0.7, 0.4, 30)))
    hi_res = _scene((0.7, 0.4, 30), size=(1920, 1080))
    crops = MotionCrops(gate, hi_res, SIZE, (1920, 1080), frozenset({"animal"}))

    dets = await svc._detect_objects(cam, b"lowres-960", 1.0, [], crops)
    assert [d.box_norm for d in dets] == [hen.box_norm, SQUIRREL]
    assert seen_verify_frames == [hi_res]

    # Opting into motion_crop_types=["animal", "person"] keeps person detections too.
    crops_both = MotionCrops(gate, hi_res, SIZE, (1920, 1080), frozenset({"animal", "person"}))
    extra_both = await svc._detect_in_motion_crops(cam, crops_both, [hen])
    assert sorted(d.object_type for d in extra_both) == ["animal", "person"]


def _unit_vec(index: int) -> list[float]:
    vec = [0.0] * CLIP_DIM
    vec[index] = 1.0
    return vec


class _FakeClipEmbedder:
    model_name = "fake-clip"
    dimensions = CLIP_DIM

    def __init__(self, image_vecs: dict[bytes, list[float]]) -> None:
        self.image_vecs = image_vecs
        self.calls = 0

    async def prepare(self) -> None:
        return None

    async def embed_text(self, text: str) -> list[float]:
        return [await self.embed_texts_batch([text])][0][0]

    async def embed_texts_batch(self, texts, *, batch_size: int = 128):
        pos = set(_WILDLIFE_POSITIVE_PROMPTS)
        return [_unit_vec(0) if t in pos else _unit_vec(1) for t in texts]

    async def embed_image_crops(self, image_bytes: bytes, regions):
        self.calls += 1
        return [self.image_vecs[image_bytes] for _ in regions]

    async def close(self) -> None:
        return None


async def test_clip_animal_spotter_detects_wildlife_rejects_unchanged_foliage_and_skips_verifier():
    # Squirrel crop aligns strongly with positive prompt axis 0; quiet reference is axis 1 (background).
    squirrel_vec = [0.60, 0.20] + [0.0] * (CLIP_DIM - 2)
    foliage_vec = [0.40, 0.30] + [0.0] * (CLIP_DIM - 2)
    bg_vec = [0.10, 0.90] + [0.0] * (CLIP_DIM - 2)
    # Foliage looks almost identical to its quiet reference (cos_bg ~ 1.0, gain ~ 0).
    embedder = _FakeClipEmbedder({b"squirrel": squirrel_vec, b"bg": bg_vec, b"foliage": foliage_vec, b"foliage_bg": foliage_vec})
    cfg = AiPortConfig(motion_crops=1, motion_crop_types=["animal"], motion_crop_clip_animals=True)
    spotter = ClipAnimalSpotter(cfg, embedder)
    assert spotter.enabled is True

    [det] = await spotter.spot(b"squirrel", b"bg", [SQUIRREL], img_size=(1920, 1080))
    assert det.object_type == "animal"
    assert det.from_crop is True and det.clip_verified is True
    assert 0.58 <= det.confidence <= 0.75  # strictly below instant_confirm_conf (0.80)

    # Unchanged scenery / swaying foliage matching its quiet reference is rejected.
    assert await spotter.spot(b"foliage", b"foliage_bg", [SQUIRREL], img_size=(1920, 1080)) == []
    assert spotter.matched == 1 and spotter.rejected == 1

    # Text-only or missing embedder gracefully disables spotting.
    assert ClipAnimalSpotter(cfg, None).enabled is False
    assert ClipAnimalSpotter(cfg, OllamaTextEmbedder(EmbeddingsConfig(backend="ollama"))).enabled is False

    # AnimalVerifier skips detections already marked clip_verified=True (no redundant CLIP pass).
    verify_cfg = AiPortConfig(animal_clip_verify=True, animal_clip_positive_prompts=["a dog"], animal_clip_negative_prompts=["a leaf"])
    from keystone.aiport_animal import AnimalVerifier

    verify_embedder = _FakeClipEmbedder({b"squirrel": bg_vec})  # would reject if called
    verifier = AnimalVerifier(verify_cfg, verify_embedder)
    kept = await verifier.filter(b"squirrel", [det], [], 1.0)
    assert kept == [det]
    assert verify_embedder.calls == 0


@pytest.mark.parametrize("motion_crops", [0, 1])
async def test_small_motion_triggers_crops_without_touching_snapshot_pipe_on_idle_frames(
    tmp_path, monkeypatch, motion_crops
):
    # Confidence 0.70 < 0.80 proves multi-frame confirmation (moving frame 4 -> paused frame 5)!
    detector = _CropDetector([_det(SQUIRREL, confidence=0.70)])
    svc, cam = _service(tmp_path, detector, motion_crops=motion_crops, clip_animals=False)
    still = _scene()
    moved = _scene((0.7, 0.4, 30))
    frames = iter([still, still, still, moved, moved])

    async def read(_size):
        frame = next(frames, b"")
        if not frame:
            svc._cameras.clear()
        return frame

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    emit = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr(svc, "_emit_smart_event", emit)

    # Wire a stub AnalyzerSnapshotFrames to prove idle frames NEVER await it and inferred frames await it ONCE.
    svc.config.aiport.snapshot_max_width = 1920
    hi_moved = _scene((0.7, 0.4, 30), size=(1920, 1080))
    snap_calls: list[int] = []

    class _FakeSnapFrames:
        write_fd = 99

        async def start(self):
            return None

        def advance(self, _idx):
            return None

        async def frame(self, idx, timeout=1.0):
            snap_calls.append(idx)
            return hi_moved

        def close(self):
            return None

    monkeypatch.setattr("keystone.aiport.AnalyzerSnapshotFrames", _FakeSnapFrames)
    monkeypatch.setattr("keystone.aiport.build_analyzer_ffmpeg_args", lambda **kw: ["ffmpeg"])
    # Create a real pipe only if needed? Our fake ffmpeg doesn't use pass_fds if we strip it in create_subprocess_exec.
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=2)

    if motion_crops:
        # Frame 1 seeds baseline; frames 2 & 3 are idle (zero snapshot pipe fetches!);
        # frame 4 (moving) + frame 5 (paused) infer and confirm on frame 5, each fetching snapshot once.
        assert detector.detect.await_count == 3
        assert detector.detect_crops.await_count == 2
        assert snap_calls == [4, 5]
        events = [call.args[1] for call in emit.await_args_list]
        assert [(e["edgeType"], [d["objectType"] for d in e["descriptors"]]) for e in events] == [
            ("enter", ["animal"])
        ]
    else:
        assert detector.detect.await_count == 1
        assert detector.detect_crops.await_count == 0
        assert snap_calls == []
        assert emit.await_count == 0
