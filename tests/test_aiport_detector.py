from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from keystone.aiport_detector import (
    Detection,
    SmartDetectTracker,
    SnapshotRingBuffer,
    crop_detection_jpeg,
)


def _frame(color):
    buf = BytesIO()
    Image.new("RGB", (320, 180), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("kind", ["person", "vehicle", "animal"])
def test_event_color_tracks_best_snapshot(kind):
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    box = (100, 100, 700, 700)
    norm = (0.1, 0.1, 0.8, 0.8)
    for t, hue, score, edge in [(1000, "blue", 0.86, "enter"), (2000, "red", 0.92, "moving")]:
        det = Detection(kind, score, box, norm)
        (payload,) = tracker.update([det], _frame(hue), wall_ms=t, stream_ms=t)
        assert payload["edgeType"] == edge
        expected = None if kind == "animal" else {"val": hue, "confidence": 100}
        assert payload["descriptors"][0]["attributes"]["color"] == expected
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=7000)
    desc = leave["descriptors"][0]
    assert desc["attributes"]["color"] == expected
    assert leave["trackerIDAttrMap"][str(desc["trackerID"])].get("color") == expected


def test_unavailable_crop_preserves_enter_event():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    det = Detection("person", 0.95, (0, 0, 500, 500), (0, 0, 0.5, 0.5))
    (enter,) = tracker.update([det], b"", wall_ms=1000, stream_ms=0)
    assert enter["descriptors"][0]["attributes"]["color"] is None


def _canvas(rect: tuple[int, int, int, int], size: tuple[int, int] = (1920, 1080)) -> bytes:
    img = Image.new("RGB", size, "black")
    img.paste("white", rect)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _norm(rect, size=(1920, 1080)):
    x1, y1, x2, y2 = rect
    return (x1 / size[0], y1 / size[1], x2 / size[0], y2 / size[1])


@pytest.mark.parametrize(
    ("rect", "side", "region"),
    [
        ((900, 300, 1000, 800), 512, 650),  # tall person: 1.3 x 500px square, capped at 512
        ((1850, 700, 1910, 900), 260, 260),  # at the right edge: shifted inside, never squashed
        ((800, 0, 1200, 1080), 512, 1080),  # taller than the frame: clamped to the frame height
    ],
)
def test_detection_snapshot_is_square_around_whole_box(rect, side, region):
    jpeg, w, h = crop_detection_jpeg(_canvas(rect), _norm(rect))
    assert (w, h) == (side, side)
    with Image.open(BytesIO(jpeg)) as img:
        assert img.size == (side, side)
        white = float((np.asarray(img.convert("L")) > 128).mean())
    # The whole box is inside the square, at its true aspect ratio (no stretching).
    box_area = (rect[2] - rect[0]) * (rect[3] - rect[1])
    assert white == pytest.approx(box_area / region**2, abs=0.02)


def test_leave_snapshots_are_square_and_full_fov_keeps_frame_resolution():
    snapshots = SnapshotRingBuffer()
    tracker = SmartDetectTracker(device_id="CAM", snapshots=snapshots)
    rect = (900, 300, 1000, 800)
    det = Detection("person", 0.95, (468, 277, 52, 463), _norm(rect))
    tracker.update([det], _canvas(rect), wall_ms=1000, stream_ms=0)
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=6000)
    (snap,) = leave["smartDetectSnapshots"]
    assert (snap["smartDetectSnapshotWidth"], snap["smartDetectSnapshotHeight"]) == (512, 512)
    with Image.open(BytesIO(snapshots.get(snap["smartDetectSnapshot"]))) as img:
        assert img.size == (512, 512)
    assert (leave["smartDetectSnapshotFullFoVWidth"], leave["smartDetectSnapshotFullFoVHeight"]) == (1920, 1080)
