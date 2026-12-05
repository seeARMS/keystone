"""Replay recorded detector boxes on the original 2 fps grid and both 1 fps phases."""

import csv
from collections import defaultdict
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from keystone.aiport_detector import Detection, SmartDetectTracker, SnapshotRingBuffer

_FIXTURES = Path(__file__).parent / "fixtures"
_SAMPLINGS = [(500, 0), (1000, 0), (1000, 500)]
_SAMPLING_IDS = ["2fps", "1fps-even", "1fps-odd"]


def _make_blank_jpeg() -> bytes:
    with BytesIO() as buffer:
        Image.new("RGB", (320, 180), (128, 128, 128)).save(buffer, format="JPEG")
        return buffer.getvalue()


# A blank 16:9 JPEG exercises snapshot generation without recorded pixels or motion gating.
_BLANK_JPEG = _make_blank_jpeg()


def _samples(scenario: str) -> dict[int, list[Detection]]:
    samples = defaultdict(list)
    with (_FIXTURES / f"{scenario}_2fps.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
            box = tuple(round(v * 1000) for v in (x1, y1, x2 - x1, y2 - y1))
            samples[int(row["elapsed_ms"])].append(
                Detection(row["object_type"], float(row["confidence"]), box, (x1, y1, x2, y2))
            )
    return samples


def _painted_person_jpeg(detections: list[Detection]) -> bytes:
    """Gray frame with each person painted in one outfit, so a return can be recognized by color."""
    img = Image.new("RGB", (960, 540), (128, 128, 128))
    draw = ImageDraw.Draw(img)
    for det in detections:
        x1, y1, x2, y2 = det.box_norm
        draw.rectangle((x1 * 960, y1 * 540, x2 * 960, y2 * 540), fill="red")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _replay(
    scenario: str,
    step: int,
    offset: int,
    *,
    frame_fn: Callable[[list[Detection]], bytes] | None = None,
    reentry_ms: int = 0,
) -> list[dict]:
    samples = _samples(scenario)
    snapshots = SnapshotRingBuffer()
    tracker = SmartDetectTracker("test", snapshots, frame_aspect=16 / 9, reentry_ms=reentry_ms)
    events = []
    # Keep missing samples empty and let the final visit expire on empty frames.
    for ms in range(offset, max(samples) + 30_000, step):
        detections = samples.get(ms, [])
        frame = _BLANK_JPEG if frame_fn is None else frame_fn(detections)
        events.extend(tracker.update(detections, frame, wall_ms=100_000 + ms, stream_ms=ms))
    for event in events:
        if event["edgeType"] == "leave":
            if frame_fn is None:
                assert snapshots.get(event["smartDetectSnapshotFullFoV"]) == _BLANK_JPEG
            else:
                assert snapshots.get(event["smartDetectSnapshotFullFoV"])
    return events


def _visits(events: list[dict]) -> list[tuple[dict, dict]]:
    edges = [event for event in events if event["edgeType"] != "moving"]
    assert [event["edgeType"] for event in edges] == ["enter", "leave"] * (len(edges) // 2)
    return list(zip(edges[::2], edges[1::2], strict=True))


def _snapshot_types(leave: dict) -> list[str]:
    return sorted(snapshot["smartDetectSnapshotType"] for snapshot in leave["smartDetectSnapshots"])


@pytest.mark.parametrize(("step", "offset"), _SAMPLINGS, ids=_SAMPLING_IDS)
def test_person_walk_gives_one_snapshot_per_visit(step, offset):
    # The walker pauses in view, then exits and returns through two frame edges.
    visits = _visits(_replay("person_walk", step, offset, frame_fn=_painted_person_jpeg))
    assert [_snapshot_types(leave) for _, leave in visits] == [["person"]] * 3


@pytest.mark.parametrize(("step", "offset"), _SAMPLINGS, ids=_SAMPLING_IDS)
def test_person_walk_with_reentry_is_one_event(step, offset):
    ((_, leave),) = _visits(
        _replay("person_walk", step, offset, frame_fn=_painted_person_jpeg, reentry_ms=25_000)
    )
    assert _snapshot_types(leave) == ["person"]


@pytest.mark.parametrize(("step", "offset"), _SAMPLINGS, ids=_SAMPLING_IDS)
def test_passing_cars_yield_one_vehicle_snapshot_per_pass(step, offset):
    # The two cars pass in opposite directions, with a gap between them.
    visits = _visits(_replay("passing_cars", step, offset))
    assert [_snapshot_types(leave) for _, leave in visits] == [["vehicle"], ["vehicle"]]


@pytest.mark.parametrize(("step", "offset"), _SAMPLINGS, ids=_SAMPLING_IDS)
def test_wild_turkey_yields_one_animal_snapshot(step, offset):
    # The bird turns several times. The isolated person detection never confirms.
    events = _replay("wild_turkey", step, offset)
    ((_, leave),) = _visits(events)
    assert _snapshot_types(leave) == ["animal"]
    assert {obj["objectType"] for event in events for obj in event["descriptors"]} == {"animal"}


@pytest.mark.parametrize(("step", "offset"), _SAMPLINGS, ids=_SAMPLING_IDS)
def test_two_people_yield_distinct_snapshots_in_one_visit(step, offset):
    events = _replay("two_people", step, offset)
    ((_, leave),) = _visits(events)
    assert _snapshot_types(leave) == ["person", "person"]
    assert len({snapshot["trackerID"] for snapshot in leave["smartDetectSnapshots"]}) == 2
    assert any(event["edgeType"] == "moving" and len(event["descriptors"]) == 2 for event in events)


@pytest.mark.parametrize(
    ("step", "offset", "expected_visits", "departure_ms"),
    [
        (
            500,
            0,
            [
                (0, 19_000, ["person", "vehicle"]),
                (77_500, 112_500, ["person", "vehicle"]),
                (132_000, 142_500, ["person"]),
            ],
            107_000,
        ),
        (
            1000,
            0,
            [
                (0, 19_000, ["person", "vehicle"]),
                (78_000, 101_000, ["person"]),
                (106_000, 112_000, ["person", "vehicle"]),
                (132_000, 142_000, ["person"]),
            ],
            107_000,
        ),
        (
            1000,
            500,
            [
                (2_500, 18_500, ["person", "vehicle"]),
                (77_500, 112_500, ["person", "vehicle"]),
                (132_500, 142_500, ["person"]),
            ],
            107_500,
        ),
    ],
    ids=_SAMPLING_IDS,
)
def test_delivery_van_stays_quiet_while_parked(step, offset, expected_visits, departure_ms):
    # At one 1 fps phase the driver drops out long enough to end an event before departure.
    events = _replay("delivery_van", step, offset)
    visits = _visits(events)
    assert [
        (enter["clockStream"], leave["clockStream"], _snapshot_types(leave))
        for enter, leave in visits
    ] == expected_visits

    # About 12 seconds after parking, the vehicle goes quiet even when a person reopens the event.
    parked_ms = visits[0][1]["clockStream"]
    parked_vehicle_reports = [
        event["clockStream"]
        for event in events
        if event["edgeType"] != "leave" and parked_ms <= event["clockStream"] <= departure_ms
        for obj in event["descriptors"]
        if obj["objectType"] == "vehicle"
    ]
    assert parked_vehicle_reports == [departure_ms]
