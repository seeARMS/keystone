"""Analysis fallback regressions."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_aiport import _analyzer_camera

from keystone import aiport


async def test_sustained_zero_frame_decoder_notifies_manager(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.analysis_stream = "substream"
    cam.analysis_active = "profile"
    cam.analysis_dimensions = (640, 360)
    cam.relay = SimpleNamespace(stream_established=True, restarts=1, fresh_video_clocks=lambda: (100_000, 42_000))
    local = SimpleNamespace(closed=False, overflowed=False, source_ended=False, feed=AsyncMock(), close=Mock())
    source = cam.analysis_relay = SimpleNamespace(
        stream_established=True, restarts=1, observed_video_fps=5, video_dimensions=(640, 360),
        subscribe_local=lambda: local,
    )
    svc.config.aiport.snapshot_max_width = 0
    svc.config.aiport.motion_crops = 0
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    proc = SimpleNamespace(
        stdin=SimpleNamespace(write=Mock(), drain=AsyncMock(), close=Mock(), is_closing=lambda: False),
        stdout=SimpleNamespace(read=AsyncMock(return_value=b"")), stderr=None, returncode=0,
        wait=AsyncMock(return_value=0),
    )
    launches = 0
    async def launch(*args, **kwargs):
        nonlocal launches
        launches += 1
        if launches > 4:
            svc._cameras.clear()
        return proc
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(aiport, "terminate_process", AsyncMock())
    real_sleep = asyncio.sleep
    class FastAsyncio:
        def __getattr__(self, name):
            return getattr(asyncio, name)
        async def sleep(self, _seconds):
            await real_sleep(0)
    monkeypatch.setattr(aiport, "asyncio", FastAsyncio())
    await asyncio.wait_for(svc._analyze_camera_loop(cam), 3)
    assert getattr(cam, "analysis_decoder_failure", None) is not None
    assert cam.analysis_decoder_failure[0].source is source


async def test_zero_frame_software_overflow_is_a_decoder_failure(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.analysis_stream = "substream"
    cam.analysis_active = "profile"
    cam.analysis_dimensions = (640, 360)
    cam.relay = SimpleNamespace(stream_established=True, restarts=1, fresh_video_clocks=lambda: (100_000, 42_000))
    local = SimpleNamespace(closed=False, overflowed=True, source_ended=True, live=True,
                            feed=AsyncMock(), close=Mock())
    source = cam.analysis_relay = SimpleNamespace(
        stream_established=True, restarts=1, observed_video_fps=5, video_dimensions=(640, 360),
        subscribe_local=lambda: local,
    )
    svc.config.aiport.snapshot_max_width = 0
    svc.config.aiport.motion_crops = 0
    monkeypatch.setattr(svc, "_analyzer_hwaccel", AsyncMock(return_value=(None, None)))
    proc = SimpleNamespace(
        stdin=SimpleNamespace(write=Mock(), drain=AsyncMock(), close=Mock(), is_closing=lambda: False),
        stdout=SimpleNamespace(read=AsyncMock(return_value=b"")), stderr=None, returncode=0,
        wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr(aiport, "terminate_process", AsyncMock())
    real_sleep = asyncio.sleep

    class FastAsyncio:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        async def sleep(self, _seconds):
            await real_sleep(0)

    monkeypatch.setattr(aiport, "asyncio", FastAsyncio())
    await asyncio.wait_for(svc._analyze_camera_loop(cam), 3)
    assert cam.analysis_decoder_failure[0].source is source


async def test_manager_applies_configured_fallback_and_recovers(tmp_path, monkeypatch):
    import contextlib

    for fallback in ("main", "retry"):
        svc, cam = _analyzer_camera(tmp_path)
        cam.analysis_stream, cam.analysis_fallback = "substream", fallback
        cam.relay = SimpleNamespace(stream_established=True, restarts=1,
                                    fresh_video_clocks=lambda: (100_000, 42_000))
        source = cam.substream_relay = SimpleNamespace(
            stream_established=True, restarts=1, observed_video_fps=5, video_dimensions=(640, 360),
            rtsp_url="rtsp://192.0.2.1/sub", hold_probe=contextlib.nullcontext, stopped=False,
            wait_until_ready=AsyncMock(return_value=True), active_channels={"video2"}, has_local_consumers=True,
        )
        selected = SimpleNamespace(url=source.rtsp_url, profile_token="sub", width=640, height=360)
        monkeypatch.setattr(aiport, "discover_onvif_substream", AsyncMock(return_value=selected))
        monkeypatch.setattr(svc, "_ensure_analyzer", Mock())
        sleeping, resume, retrying = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class ControlledAsyncio:
            def __getattr__(self, name):
                return getattr(asyncio, name)

            async def sleep(self, delay, sleeping=sleeping, resume=resume, retrying=retrying):
                if delay == 1:
                    sleeping.set()
                    await resume.wait()
                else:
                    retrying.set()
                    await asyncio.Event().wait()

        monkeypatch.setattr(aiport, "asyncio", ControlledAsyncio())
        manager = asyncio.create_task(svc._manage_analysis_stream(cam))
        try:
            await asyncio.wait_for(sleeping.wait(), 2)
            assert cam.analysis_active == "profile"
            cam.analysis_decoder_failure = (aiport._AnalysisFrameIdentity.capture(cam, (640, 360)), "decoder failed")
            resume.set()
            await asyncio.wait_for(retrying.wait(), 2)
            assert cam.analysis_active == ("main" if fallback == "main" else None)
            assert cam.analysis_reason == "decoder failed"
            assert cam.analysis_relay is (cam.relay if fallback == "main" else None)
        finally:
            manager.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await manager


@pytest.mark.parametrize("changed", ["recording", "source", "revision", "replacement"])
async def test_decoder_failure_does_not_cross_media_generation(tmp_path, changed):
    svc, cam = _analyzer_camera(tmp_path)
    cam.analysis_stream, cam.analysis_active = "substream", "profile"
    cam.analysis_dimensions = (640, 360)
    cam.relay = SimpleNamespace(stream_established=True, restarts=1, media_generation=1)
    source = cam.analysis_relay = SimpleNamespace(
        stream_established=True, restarts=1, media_generation=1, video_dimensions=(640, 360),
    )
    cam.analysis_decoder_failure = (aiport._AnalysisFrameIdentity.capture(cam, (640, 360)), "decoder failed")
    assert svc._current_decoder_failure(cam, source) == "decoder failed"
    if changed == "recording":
        cam.relay.media_generation += 1
    elif changed == "source":
        source.media_generation += 1
    elif changed == "revision":
        cam.analysis_revision += 1
    else:
        cam.analysis_relay = SimpleNamespace(**vars(source))
    assert svc._current_decoder_failure(cam, source) is None



async def test_manager_ignores_failure_after_relay_media_recovers(tmp_path, monkeypatch):
    import contextlib

    svc, cam = _analyzer_camera(tmp_path)
    cam.analysis_stream, cam.analysis_fallback = "substream", "main"
    cam.relay = SimpleNamespace(stream_established=True, restarts=1, media_generation=1,
                                fresh_video_clocks=lambda: (100_000, 42_000))
    source = cam.substream_relay = SimpleNamespace(
        stream_established=True, restarts=1, media_generation=1, observed_video_fps=5,
        video_dimensions=(640, 360), rtsp_url="rtsp://192.0.2.1/sub",
        hold_probe=contextlib.nullcontext, stopped=False, wait_until_ready=AsyncMock(return_value=True),
        active_channels={"video2"}, has_local_consumers=True,
    )
    selected = SimpleNamespace(url=source.rtsp_url, profile_token="sub", width=640, height=360)
    monkeypatch.setattr(aiport, "discover_onvif_substream", AsyncMock(return_value=selected))
    monkeypatch.setattr(svc, "_ensure_analyzer", Mock())
    first, resume, second = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = 0

    class ControlledAsyncio:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        async def sleep(self, _delay):
            nonlocal calls
            calls += 1
            if calls == 1:
                first.set()
                await resume.wait()
            else:
                second.set()
                await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "asyncio", ControlledAsyncio())
    manager = asyncio.create_task(svc._manage_analysis_stream(cam))
    try:
        await asyncio.wait_for(first.wait(), 2)
        cam.analysis_decoder_failure = (aiport._AnalysisFrameIdentity.capture(cam, (640, 360)), "decoder failed")
        source.media_generation += 1
        resume.set()
        await asyncio.wait_for(second.wait(), 2)
        assert cam.analysis_active == "profile"
        assert cam.analysis_relay is source
        assert cam.analysis_reason is None
    finally:
        manager.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await manager


async def test_main_fallback_refreshes_dimensions_on_same_relay(tmp_path, monkeypatch):
    import contextlib

    svc, cam = _analyzer_camera(tmp_path)
    cam.analysis_stream, cam.analysis_fallback = "substream", "main"
    cam.relay = SimpleNamespace(stream_established=True, video_dimensions=(2560, 1440))
    monkeypatch.setattr(aiport, "discover_onvif_substream", AsyncMock(return_value=None))
    ensure = Mock()
    monkeypatch.setattr(svc, "_ensure_analyzer", ensure)
    first, resume, second = asyncio.Event(), asyncio.Event(), asyncio.Event()
    sleeps = 0

    class ControlledAsyncio:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        async def sleep(self, _delay):
            nonlocal sleeps
            sleeps += 1
            if sleeps == 1:
                first.set()
                await resume.wait()
            else:
                second.set()
                await asyncio.Event().wait()

    monkeypatch.setattr(aiport, "asyncio", ControlledAsyncio())
    manager = asyncio.create_task(svc._manage_analysis_stream(cam))
    analyzer = None
    try:
        await asyncio.wait_for(first.wait(), 2)
        assert cam.analysis_active == "main"
        assert cam.analysis_dimensions == (2560, 1440)
        revision = cam.analysis_revision
        started = asyncio.Event()

        async def running_analyzer():
            started.set()
            await asyncio.Event().wait()

        analyzer = cam.analyzer_task = asyncio.create_task(running_analyzer())
        await started.wait()
        cam.latest_frame = b"stale"
        cam.relay.video_dimensions = (1920, 1080)
        resume.set()
        await asyncio.wait_for(second.wait(), 2)
        assert cam.analysis_relay is cam.relay
        assert cam.analysis_dimensions == (1920, 1080)
        assert cam.analysis_revision == revision + 1
        assert analyzer.cancelled()
        assert cam.latest_frame == b""
        assert ensure.call_count == 2
    finally:
        manager.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await manager
        if analyzer is not None:
            analyzer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await analyzer
