"""Smart detection event lifecycles across recording and connection changes."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from test_aiport import _analyzer_camera, _make_jpeg

from keystone import aiport
from keystone.aiport_detector import Detection

PERSON = Detection("person", .95, (100, 200, 200, 600), (.1, .2, .3, .8))


class EventSocket:
    closed = False

    def __init__(self, generation):
        self.generation = generation
        self.messages = []

    async def send_str(self, message):
        self.messages.append(json.loads(message)["payload"])


async def test_recording_epoch_closes_the_original_event_before_a_new_arrival(tmp_path):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAMERA_A")
    cam.analysis_stream = "substream"
    ws = svc._ws = EventSocket(1)
    first_epoch, next_epoch = object(), object()
    trace = []
    episodes = {}
    frame = _make_jpeg()

    async def publish(events, recording_generation, analysis_generation):
        for event in events:
            await svc._emit_smart_event(cam, event)
            trace.append((
                event["edgeType"], event["deviceID"], event["descriptors"][0]["trackerID"],
                recording_generation, analysis_generation, ws.generation,
                event["clockWall"], event["clockStream"], event["descriptors"][0]["firstShownTimeMs"],
                episodes.setdefault(event.episode, len(episodes) + 1),
            ))

    await publish(cam.tracker.update(
        [PERSON], frame, wall_ms=1_000_000, stream_ms=45_200, clock_epoch=first_epoch,
    ), 1, 1)
    await publish(cam.tracker.update(
        [PERSON], frame, wall_ms=1_000_500, stream_ms=45_700, clock_epoch=first_epoch,
    ), 1, 1)
    # The recording pauses for 13.39 seconds, then starts a new timeline.
    await publish(cam.tracker.update(
        [], frame, wall_ms=1_013_890, stream_ms=0, clock_epoch=next_epoch,
    ), 2, 1)
    await publish(cam.tracker.update(
        [PERSON], frame, wall_ms=1_014_390, stream_ms=500, clock_epoch=next_epoch,
    ), 2, 1)
    await publish(cam.tracker.update(
        [], frame, wall_ms=1_018_390, stream_ms=4500, clock_epoch=next_epoch,
    ), 2, 1)

    assert [row[0] for row in trace] == ["enter", "moving", "leave", "enter", "moving", "leave"], trace
    assert [row[8] for row in trace] == [1_000_000] * 3 + [1_013_890] * 3, trace
    assert [row[9] for row in trace] == [1, 1, 1, 2, 2, 2]
    assert all(row[1] == "CAMERA_A" and row[5] == 1 for row in trace)
    assert trace[2][6:8] == trace[1][6:8]
    assert trace[2][3:5] == (2, 1)
    assert len(ws.messages) == len(trace)


async def test_old_event_is_not_delivered_to_a_replacement_socket(tmp_path):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAMERA_A")
    cam.analysis_stream = "substream"
    first = svc._ws = EventSocket(1)
    epoch = object()
    frame = _make_jpeg()
    (enter,) = cam.tracker.update([PERSON], frame, wall_ms=1_000_000, stream_ms=45_200, clock_epoch=epoch)
    await svc._emit_smart_event(cam, enter)
    second = svc._ws = EventSocket(2)
    (leave,) = cam.tracker.update([], frame, wall_ms=1_004_000, stream_ms=49_200, clock_epoch=epoch)
    await svc._emit_smart_event(cam, leave)
    assert [event["edgeType"] for event in first.messages] == ["enter"]
    assert second.messages == []


async def test_retired_camera_cannot_deliver_into_a_new_pairing(tmp_path):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAMERA_A")
    cam.analysis_stream = "substream"
    ws = svc._ws = EventSocket(1)
    (enter,) = cam.tracker.update([PERSON], _make_jpeg(), wall_ms=1_000_000, stream_ms=45_200)
    svc._cameras[cam.device_id] = SimpleNamespace(device_id=cam.device_id)
    await svc._emit_smart_event(cam, enter)
    assert ws.messages == []

async def test_delayed_leave_cannot_close_a_new_event_on_the_replacement_socket(tmp_path):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAMERA_A")
    cam.analysis_stream = "substream"
    first = svc._ws = EventSocket(1)
    frame = _make_jpeg()
    epoch = object()
    (enter,) = cam.tracker.update([PERSON], frame, wall_ms=1_000_000, stream_ms=45_200, clock_epoch=epoch)
    await svc._emit_smart_event(cam, enter)
    (old_leave,) = cam.tracker.update([], frame, wall_ms=1_004_000, stream_ms=49_200, clock_epoch=epoch)
    second = svc._ws = EventSocket(2)
    (new_enter,) = cam.tracker.update([PERSON], frame, wall_ms=1_005_000, stream_ms=50_200, clock_epoch=epoch)
    await svc._emit_smart_event(cam, new_enter)
    await svc._emit_smart_event(cam, old_leave)
    (new_leave,) = cam.tracker.update([], frame, wall_ms=1_009_000, stream_ms=54_200, clock_epoch=epoch)
    await svc._emit_smart_event(cam, new_leave)
    assert [event["edgeType"] for event in first.messages] == ["enter"]
    assert [event["edgeType"] for event in second.messages] == ["enter", "leave"]
    assert second.messages[-1]["clockWall"] == new_leave["clockWall"]

async def test_failed_enter_does_not_publish_a_later_leave(tmp_path):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAMERA_A")
    cam.analysis_stream = "substream"

    class FailingSocket(EventSocket):
        async def send_str(self, message):
            raise ConnectionError("closed during send")

    svc._ws = FailingSocket(1)
    frame = _make_jpeg()
    (enter,) = cam.tracker.update([PERSON], frame, wall_ms=1_000_000, stream_ms=45_200)
    await svc._emit_smart_event(cam, enter)
    ws = svc._ws = EventSocket(2)
    (leave,) = cam.tracker.update([], frame, wall_ms=1_004_000, stream_ms=49_200)
    await svc._emit_smart_event(cam, leave)
    assert ws.messages == []
    assert not cam.smart_event_sockets


async def test_independent_events_remain_scoped_to_each_camera(tmp_path):
    svc, first = _analyzer_camera(tmp_path, device_id="CAMERA_A")
    _, second = _analyzer_camera(tmp_path, device_id="CAMERA_B")
    svc._cameras[second.device_id] = second
    first.analysis_stream = second.analysis_stream = "substream"
    ws = svc._ws = EventSocket(1)
    frame = _make_jpeg()
    (a_enter,) = first.tracker.update([PERSON], frame, wall_ms=1_000_000, stream_ms=45_200)
    (b_enter,) = second.tracker.update([PERSON], frame, wall_ms=1_000_000, stream_ms=45_200)
    await svc._emit_smart_event(first, a_enter)
    await svc._emit_smart_event(second, b_enter)
    (a_leave,) = first.tracker.update([], frame, wall_ms=1_004_000, stream_ms=49_200)
    (b_leave,) = second.tracker.update([], frame, wall_ms=1_004_000, stream_ms=49_200)
    await svc._emit_smart_event(second, a_leave)
    await svc._emit_smart_event(first, a_leave)
    await svc._emit_smart_event(second, b_leave)
    assert [(event["deviceID"], event["edgeType"]) for event in ws.messages] == [
        ("CAMERA_A", "enter"), ("CAMERA_B", "enter"), ("CAMERA_A", "leave"), ("CAMERA_B", "leave"),
    ]
    assert not first.smart_event_sockets and not second.smart_event_sockets


async def test_follow_keeps_normal_event_delivery(tmp_path):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAMERA_A")
    ws = svc._ws = EventSocket(1)
    frame = _make_jpeg()
    (enter,) = cam.tracker.update([PERSON], frame, wall_ms=1_000_000, stream_ms=45_200)
    (leave,) = cam.tracker.update([], frame, wall_ms=1_004_000, stream_ms=49_200)
    await svc._emit_smart_event(cam, enter)
    await svc._emit_smart_event(cam, leave)
    assert [event["edgeType"] for event in ws.messages] == ["enter", "leave"]
    assert not cam.smart_event_sockets

async def test_old_frame_cannot_publish_after_recording_restart(tmp_path):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAMERA_A")
    cam.analysis_stream = "substream"
    cam.analysis_dimensions = (640, 360)
    cam.relay = SimpleNamespace(stream_established=True, restarts=1, media_generation=1)
    cam.analysis_relay = SimpleNamespace(
        stream_established=True, restarts=1, media_generation=1, video_dimensions=(640, 360),
    )
    ws = svc._ws = EventSocket(1)
    frame = _make_jpeg()
    old = aiport._AnalysisFrameIdentity.capture(cam, cam.analysis_dimensions)
    (enter,) = cam.tracker.update([PERSON], frame, wall_ms=1_000_000, stream_ms=45_200)
    cam.relay.restarts += 1

    def check(identity):
        if not identity.valid(cam):
            raise aiport._StaleAnalysisFrame

    with pytest.raises(aiport._StaleAnalysisFrame):
        svc._check_new_detection(cam, enter, lambda: check(old))
    assert not cam.tracker._event_open
    assert ws.messages == []
    current = aiport._AnalysisFrameIdentity.capture(cam, cam.analysis_dimensions)
    (fresh_enter,) = cam.tracker.update([PERSON], frame, wall_ms=1_001_000, stream_ms=0, clock_epoch=object())
    svc._check_new_detection(cam, fresh_enter, lambda: check(current))
    await svc._emit_smart_event(cam, fresh_enter)
    assert [event["edgeType"] for event in ws.messages] == ["enter"]
    assert ws.messages[0]["clockStream"] == 0


async def test_socket_change_during_enter_keeps_old_edges_off_new_socket(tmp_path):
    svc, cam = _analyzer_camera(tmp_path, device_id="CAMERA_A")
    cam.analysis_stream = "substream"
    entered, release = asyncio.Event(), asyncio.Event()

    class BlockingSocket(EventSocket):
        async def send_str(self, message):
            entered.set()
            await release.wait()
            await super().send_str(message)

    first = svc._ws = BlockingSocket(1)
    frame = _make_jpeg()
    epoch = object()
    (enter,) = cam.tracker.update([PERSON], frame, wall_ms=1_000_000, stream_ms=45_200, clock_epoch=epoch)
    pending = asyncio.create_task(svc._emit_smart_event(cam, enter))
    await asyncio.wait_for(entered.wait(), 2)
    second = svc._ws = EventSocket(2)
    (leave,) = cam.tracker.update([], frame, wall_ms=1_004_000, stream_ms=49_200, clock_epoch=epoch)
    await svc._emit_smart_event(cam, leave)
    release.set()
    await asyncio.wait_for(pending, 2)
    assert [event["edgeType"] for event in first.messages] == ["enter"]
    assert second.messages == []
    assert not cam.smart_event_sockets
