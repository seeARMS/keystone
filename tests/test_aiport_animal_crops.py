"""Small-animal crops: finding small motion, the full-resolution pass, and the analyzer trigger."""

import asyncio
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from PIL import Image

from keystone.aiport import AiPortService, MotionCrops, PairedCameraState
from keystone.aiport_detector import Detection, MotionGate, SmartDetectTracker
from keystone.config import Config

SIZE = (640 / 1920, 640 / 1080)  # a model-input crop of a 1920 x 1080 snapshot frame
SQUIRREL = (0.685, 0.375, 0.715, 0.425)  # box around a 30-pixel blob at (0.7, 0.4)


def _scene(*blobs: tuple[float, float, int]) -> bytes:
    """A static textured 960 x 540 frame with bright squares of ``size`` pixels at normalized centers."""
    y, x = np.indices((540, 960))
    pixels = 40 + (17 * (x // 24) + 29 * (y // 18)) % 60
    for bx, by, size in blobs:
        cx, cy, half = round(bx * 960), round(by * 540), size // 2
        pixels[cy - half:cy + half, cx - half:cx + half] = 200
    buf = BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _gate(*frames: bytes) -> MotionGate:
    gate = MotionGate()
    gate.has_motion(_scene())  # the first frame has nothing to compare with
    for frame in (_scene(), _scene(), *frames):
        assert not gate.has_motion(frame)  # each change is too small for the frame gate
    return gate


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def test_motion_crops_center_on_small_motion_the_frame_gate_misses():
    gate = _gate(_scene((0.7, 0.4, 30)))
    [crop] = gate.motion_crops(*SIZE, 2)
    assert (crop[2] - crop[0], crop[3] - crop[1]) == pytest.approx(SIZE)
    assert _center(crop) == pytest.approx((0.7, 0.4), abs=0.02)
    assert gate.motion_crops(*SIZE, 2, exclude=[SQUIRREL]) == []  # a whole-frame detection explains it
    assert gate.motion_crops(*SIZE, 0) == []
    assert MotionGate().motion_crops(*SIZE, 1) == []  # no motion history yet

    two = _gate(_scene((0.25, 0.35, 30), (0.75, 0.65, 30))).motion_crops(*SIZE, 2)
    assert sorted(_center(c) for c in two) == [
        pytest.approx((0.25, 0.35), abs=0.02), pytest.approx((0.75, 0.65), abs=0.02),
    ]
    corner = _gate(_scene((0.97, 0.95, 30))).motion_crops(*SIZE, 1)
    assert corner == [pytest.approx((1 - SIZE[0], 1 - SIZE[1], 1.0, 1.0))]  # kept inside the frame
    assert _gate(_scene((0.7, 0.4, 6))).motion_crops(*SIZE, 1) == []  # too few moving cells


def test_motion_crops_cover_focus_boxes_after_their_motion_stops():
    gate = _gate(_scene((0.7, 0.4, 30)), _scene((0.7, 0.4, 30)))
    assert gate.motion_crops(*SIZE, 1) == []
    [crop] = gate.motion_crops(*SIZE, 1, focus=[SQUIRREL])
    assert _center(crop) == pytest.approx((0.7, 0.4), abs=0.02)


class _CropDetector:
    def __init__(self, crop_finds: list[Detection]) -> None:
        self.crop_finds = crop_finds
        self.detect = AsyncMock(return_value=[])
        self.detect_crops = AsyncMock(side_effect=lambda _image, _crops: list(self.crop_finds))

    async def prepare(self) -> None:
        return None

    def crop_size(self, _image: bytes) -> tuple[float, float]:
        return SIZE


def _service(tmp_path, detector, animal_crops=1):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.enabled = True
    cfg.aiport.animal_crops = animal_crops
    cfg.aiport.snapshot_max_width = 0
    cfg.acceleration.ffmpeg_hwaccel = "none"
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=detector)
    cam = PairedCameraState(device_id="COOP", stream_url="rtsp://localhost/coop")
    cam.tracker = SmartDetectTracker(device_id=cam.device_id, snapshots=svc.snapshots)
    svc._cameras[cam.device_id] = cam
    return svc, cam


def _det(box, confidence=0.85, kind="animal"):
    return Detection(kind, confidence, (0, 0, 0, 0), box)


async def test_crop_pass_keeps_new_animals_and_follows_those_that_stand_out(tmp_path):
    hen = _det((0.3, 0.5, 0.45, 0.8), 0.9)
    lookalike = (0.1, 0.1, 0.14, 0.16)  # unchanged background, such as a garden ornament
    detector = _CropDetector([
        _det(SQUIRREL),
        _det(SQUIRREL, kind="person"),  # full resolution also sharpens lookalikes of people
        _det((0.35, 0.6, 0.4, 0.7), 0.7),  # the hen the whole-frame pass already found
        _det(lookalike, 0.7),
    ])
    svc, cam = _service(tmp_path, detector)
    gate = _gate(_scene((0.7, 0.4, 30)))
    extra = await svc._detect_in_motion_crops(cam, MotionCrops(gate, b"snapshot", SIZE), [hen])
    assert [d.box_norm for d in extra] == [SQUIRREL, lookalike]
    ((image, [crop]), _) = detector.detect_crops.await_args
    assert image == b"snapshot" and _center(crop) == pytest.approx((0.7, 0.4), abs=0.02)
    assert cam.crop_focus == [SQUIRREL]

    # The squirrel pauses: the tracker still treats it as moving, but not the static lookalike.
    assert not gate.has_motion(_scene((0.7, 0.4, 30)))
    assert not gate.box_has_motion(SQUIRREL)
    box_motion = svc._box_motion(cam, gate)
    assert box_motion(SQUIRREL) and not box_motion(lookalike)
    cam.crop_focus = []
    assert not svc._box_motion(cam, gate)(SQUIRREL)


@pytest.mark.parametrize("animal_crops", [0, 1])
async def test_small_motion_runs_the_detector_and_reports_the_det(tmp_path, monkeypatch, animal_crops):
    detector = _CropDetector([_det(SQUIRREL)])
    svc, cam = _service(tmp_path, detector, animal_crops)
    still = _scene()
    frames = iter([still, still, still, _scene((0.7, 0.4, 30))])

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

    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=2)

    # The first frame seeds the baseline. Without crops, the squirrel never reaches the detector.
    assert detector.detect.await_count == 1 + animal_crops
    assert detector.detect_crops.await_count == animal_crops
    events = [call.args[1] for call in emit.await_args_list]
    assert [(e["edgeType"], [d["objectType"] for d in e["descriptors"]]) for e in events] == (
        [("enter", ["animal"])] if animal_crops else []
    )
