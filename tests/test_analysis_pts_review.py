"""Regression tests for the analysis-stream review findings."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_aiport import _analyzer_camera, _analyzer_stream_process, _make_jpeg

from keystone import aiport
from keystone.aiport_detector import Detection


@pytest.mark.parametrize(("fps", "stamps", "fault"), [
    pytest.param(1, list(range(0, 14_000, 1000)), None, id="one-fps-13s"),
    pytest.param(1, list(range(0, 31_000, 1000)), None, id="one-fps-30s"),
    pytest.param(2, list(range(0, 7000, 500)), None, id="two-fps"),
    pytest.param(5, list(range(0, 2800, 200)), None, id="five-fps"),
    pytest.param(.5, list(range(0, 28_000, 2000)), None, id="half-fps"),
    pytest.param(1.5, [17_000 + round(i * 1000 / 1.5) for i in range(14)], None, id="fractional-fps"),
    pytest.param(1, [7000 + i * 1000 + (i % 3) * 80 for i in range(14)], None, id="irregular-pts"),
    *[pytest.param(1, list(range(0, 14_000, 1000)), fault, id=fault)
      for fault in ("forward", "forward-persistent", "backward", "duplicate", "missing")],
])
async def test_review_skipped_pts_with_live_reader(tmp_path, monkeypatch, fps, stamps, fault):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.detect_fps = fps
    svc.config.aiport.snapshot_max_width = 0
    svc.config.aiport.motion_crops = 0
    cam.analysis_stream = "substream"
    cam.analysis_dimensions = (640, 360)
    svc.config.aiport.analyze_max_width = 320
    cam.relay = SimpleNamespace(stream_established=True, restarts=1)
    local = SimpleNamespace(
        closed=False, overflowed=False, source_ended=True, camera_clock=None,
        initialized=True, live=True,
        feed=AsyncMock(), close=Mock(), frame_timing=lambda *_: None,
        frame_wall_ms=lambda pts: 100_000 + pts - stamps[0],
    )
    cam.analysis_relay = SimpleNamespace(
        stream_established=True, restarts=1, observed_video_fps=fps,
        video_dimensions=(640, 360), subscribe_local=lambda: local,
    )
    now = [100.0]
    cam.relay.current_video_clocks = lambda: (round(now[0] * 1000), round(now[0] * 1000) - 58_000)
    cam.relay.fresh_video_clocks = cam.relay.current_video_clocks
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0]))
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    monkeypatch.setattr(aiport, "MotionGate", lambda **kw: SimpleNamespace(
        has_motion=lambda frame: True, scene_transition=False,
        box_has_motion=lambda *a: True, box_has_foreground=lambda *a: True,
    ))
    entered, release = asyncio.Event(), asyncio.Event()
    visited = []
    update = Mock(wraps=cam.tracker.update)
    monkeypatch.setattr(cam.tracker, "update", update)
    emit = AsyncMock()
    monkeypatch.setattr(svc, "_emit_smart_event", emit)

    async def detect(_cam, frame, *_args, **_kwargs):
        visited.append(frame)
        if len(visited) == 1:
            entered.set()
            await release.wait()
            return [], None
        return [Detection("person", .95, (100, 200, 200, 600), (.1, .2, .3, .8))], None

    monkeypatch.setattr(svc, "_detect_objects", detect)
    proc = _analyzer_stream_process()
    proc.stderr = asyncio.StreamReader()
    launch = AsyncMock(return_value=proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    terminate = AsyncMock(side_effect=lambda _proc: svc._cameras.clear())
    monkeypatch.setattr(aiport, "terminate_process", terminate)
    task = asyncio.create_task(svc._analyze_camera_loop(cam))
    try:
        async with asyncio.timeout(5):
            proc.stderr.feed_data(f"keystone_frame {stamps[0]} 1/1000\n".encode())
            proc.stdout.feed_data(_make_jpeg())
            await entered.wait()
            for i, pts in enumerate(stamps[1:], start=1):
                now[0] = 100 + (pts - stamps[0]) / 1000
                if fault == "forward-persistent" and i >= 7:
                    pts += 30_000
                elif i == 7 and fault in {"forward", "backward", "duplicate"}:
                    pts = {"forward": 40_000, "backward": -1000, "duplicate": 6000}[fault]
                if not (fault == "missing" and i == len(stamps) - 1):
                    proc.stderr.feed_data(f"keystone_frame {pts} 1/1000\n".encode())
                proc.stdout.feed_data(_make_jpeg((i % 256, 0, 0)))
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            proc.stderr.feed_eof()
            proc.stdout.feed_eof()
            release.set()
            await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert launch.await_count == 1
    assert terminate.await_count == 1
    assert cam.frames_analyzed == (2 if fault is None else 1)
    assert cam.frames_dropped == len(stamps) - 2
    if fault is None:
        assert update.call_count == 1
        assert update.call_args.kwargs["wall_ms"] == 100_000 + stamps[-1] - stamps[0]
        assert update.call_args.kwargs["stream_ms"] == 42_000 + stamps[-1] - stamps[0]
        assert [call.args[1]["edgeType"] for call in emit.await_args_list] == ["enter"]
    else:
        update.assert_not_called()
        emit.assert_not_awaited()


async def test_slow_analysis_keeps_event_and_recording_epoch(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.detect_fps = 1
    svc.config.aiport.snapshot_max_width = 0
    svc.config.aiport.motion_crops = 0
    cam.analysis_stream = "substream"
    cam.analysis_dimensions = (640, 360)
    svc.config.aiport.analyze_max_width = 320
    cam.relay = SimpleNamespace(stream_established=True, restarts=1)
    local = SimpleNamespace(
        closed=False, overflowed=False, source_ended=True, camera_clock=None,
        initialized=True, live=True,
        feed=AsyncMock(), close=Mock(), frame_timing=lambda *_: None,
        frame_wall_ms=lambda pts: 100_000 + pts,
    )
    cam.analysis_relay = SimpleNamespace(
        stream_established=True, restarts=1, observed_video_fps=1,
        video_dimensions=(640, 360), subscribe_local=lambda: local,
    )
    now = [100.0]
    cam.relay.current_video_clocks = lambda: (round(now[0] * 1000), round(now[0] * 1000) - 58_000)
    cam.relay.fresh_video_clocks = cam.relay.current_video_clocks
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0]))
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    monkeypatch.setattr(aiport, "MotionGate", lambda **kw: SimpleNamespace(
        has_motion=lambda frame: True, scene_transition=False,
        box_has_motion=lambda *a: True, box_has_foreground=lambda *a: True,
    ))
    cam.tracker.stationary_timeout_ms = cam.tracker.stationary_expire_ms = 60_000
    cam.tracker.leave_grace_ms = 60_000
    baseline, entered, busy, release = (asyncio.Event() for _ in range(4))
    calls = []
    person = Detection("person", .95, (100, 200, 200, 600), (.1, .2, .3, .8))

    async def detect(*args, **kwargs):
        calls.append(None)
        if len(calls) == 1:
            baseline.set()
            return [], None
        if len(calls) == 3:
            busy.set()
            await release.wait()
        return [person], None

    async def emit(_cam, event):
        if event["edgeType"] == "enter":
            entered.set()

    monkeypatch.setattr(svc, "_detect_objects", detect)
    sent = AsyncMock(side_effect=emit)
    monkeypatch.setattr(svc, "_emit_smart_event", sent)
    update = Mock(wraps=cam.tracker.update)
    monkeypatch.setattr(cam.tracker, "update", update)
    proc = _analyzer_stream_process()
    proc.stderr = asyncio.StreamReader()
    launch = AsyncMock(return_value=proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(aiport, "terminate_process", AsyncMock(side_effect=lambda _: svc._cameras.clear()))

    def feed(index):
        now[0] = 100 + index
        proc.stderr.feed_data(f"keystone_frame {index * 1000} 1/1000\n".encode())
        proc.stdout.feed_data(_make_jpeg((index, 0, 0)))

    task = asyncio.create_task(svc._analyze_camera_loop(cam))
    try:
        async with asyncio.timeout(5):
            feed(0)
            await baseline.wait()
            feed(1)
            await entered.wait()
            feed(2)
            await busy.wait()
            for index in range(3, 16):
                feed(index)
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            proc.stderr.feed_eof()
            proc.stdout.feed_eof()
            release.set()
            await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert launch.await_count == 1
    assert (cam.frames_analyzed, cam.frames_dropped) == (4, 12)
    assert [call.args[1]["edgeType"] for call in sent.await_args_list if call.args[1]["edgeType"] != "moving"] == ["enter"]
    epochs = [call.kwargs["clock_epoch"] for call in update.call_args_list]
    assert len(epochs) == 3 and all(epoch is epochs[0] for epoch in epochs)
    assert update.call_args.kwargs["wall_ms"] == 115_000
    assert update.call_args.kwargs["stream_ms"] == 57_000
