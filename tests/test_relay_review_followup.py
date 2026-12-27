import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_aiport import _analyzer_camera

from keystone import aiport, aiport_flv


async def test_live_view_reuses_analysis_owned_relay_after_recovery(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", Mock())
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "wait_until_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "observed_video_fps", property(lambda self: 5))
    monkeypatch.setattr(svc, "_ensure_analyzer", Mock())
    fallback = Mock()
    monkeypatch.setattr(svc, "_schedule_substream_fallback", fallback)
    cam.relay = svc._create_camera_relay(cam)
    cam.relay._stream_established = True
    cam.analysis_stream = "substream"
    selected = SimpleNamespace(url="rtsp://192.0.2.1/sub", profile_token="sub",
                               width=640, height=360, fps=5)
    monkeypatch.setattr(aiport, "discover_onvif_substream", AsyncMock(return_value=selected))
    factory = svc._create_substream_relay
    created = []

    def create(*args, **kwargs):
        relay = factory(*args, **kwargs)
        relay._stream_established = True
        relay.video_dimensions = (640, 360)
        created.append(relay)
        return relay

    monkeypatch.setattr(svc, "_create_substream_relay", create)
    active = asyncio.Event()
    set_source = svc._set_analysis_source

    async def set_and_signal(*args, **kwargs):
        await set_source(*args, **kwargs)
        active.set()

    monkeypatch.setattr(svc, "_set_analysis_source", set_and_signal)
    cam.analysis_task = asyncio.create_task(svc._manage_analysis_stream(cam))
    try:
        await asyncio.wait_for(active.wait(), 2)
        analysis = cam.analysis_relay
        assert analysis is created[0]
        sink = {"avSerializer": {"destinations": ["tcp://192.0.2.2:7550"]}}
        await svc._handle_change_video_settings({
            "deviceID": cam.device_id, "video": {"video2": sink, "video3": sink},
        })
        assert await svc._discover_and_attach_substream(cam, cam.stream_url)
        assert cam.substream_relay is analysis
        assert len(created) == 1
        assert set(analysis.active_channels) == {"video2", "video3"}
        assert analysis.include_audio == cam.audio
        analysis._on_unavailable()
        fallback.assert_called_once_with(cam, analysis)
        cam.analysis_task.cancel()
        await asyncio.gather(cam.analysis_task, return_exceptions=True)
        assert not analysis._stopped
        assert cam.substream_relay is analysis
    finally:
        await svc._stop_camera_pipelines(cam)


async def test_failed_live_view_probe_does_not_stop_analysis_relay(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.relay = svc._create_camera_relay(cam)
    selected = SimpleNamespace(url="rtsp://192.0.2.1/sub", profile_token="sub",
                               width=640, height=360, fps=5)
    analysis = cam.analysis_relay = svc._create_substream_relay(cam, selected.url, analysis_only=True)
    analysis._stream_established = True
    monkeypatch.setattr(aiport, "discover_onvif_substream", AsyncMock(return_value=selected))
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "wait_until_ready", AsyncMock(return_value=False))
    try:
        assert not await svc._discover_and_attach_substream(cam, cam.stream_url)
        assert cam.analysis_relay is analysis and not analysis._stopped
        assert cam.substream_relay is None and not cam.substream_ready
    finally:
        await analysis.stop()
        await svc._stop_camera_pipelines(cam)


@pytest.mark.parametrize("audio", [False, True])
@pytest.mark.parametrize("channel", ["video2", "video3"])
async def test_promoted_analysis_relay_enables_audio_for_later_preview(tmp_path, monkeypatch, audio, channel):
    svc, cam = _analyzer_camera(tmp_path)
    cam.audio = audio
    cam.relay = svc._create_camera_relay(cam)
    selected = SimpleNamespace(url="rtsp://192.0.2.1/sub", profile_token="sub",
                               width=640, height=360, fps=5)
    analysis = cam.analysis_relay = svc._create_substream_relay(cam, selected.url, analysis_only=True)
    analysis._stream_established = True
    monkeypatch.setattr(aiport, "discover_onvif_substream", AsyncMock(return_value=selected))
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", Mock())
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "wait_until_ready", AsyncMock(return_value=True))
    try:
        assert await svc._discover_and_attach_substream(cam, cam.stream_url)
        assert cam.substream_relay is analysis and not analysis.include_audio
        process = analysis._proc = Mock(returncode=None)
        sink = {"avSerializer": {"destinations": ["tcp://192.0.2.2:7550"]}}
        await svc._handle_change_video_settings({"deviceID": cam.device_id, "video": {channel: sink}})
        assert cam.substream_relay is analysis
        assert analysis.include_audio is audio
        assert analysis._use_audio is audio
        assert process.terminate.call_count == int(audio)
    finally:
        analysis._proc = None
        await svc._stop_camera_pipelines(cam)
        if not analysis.stopped:
            await analysis.stop()


class _FastAsyncio:
    def __getattr__(self, name):
        return getattr(asyncio, name)

    async def sleep(self, _delay):
        await asyncio.sleep(0)


class _RtspSessionCounter:
    def __init__(self):
        self.active = set()
        self.attempts = []
        self.peak = 0
        self.rejected = 0

    async def serve(self, reader, writer):
        self.active.add(writer)
        self.peak = max(self.peak, len(self.active))
        try:
            while True:
                request = (await reader.readuntil(b"\r\n\r\n")).decode()
                method, target, _ = request.split("\r\n", 1)[0].split()
                if method == "OPTIONS":
                    self.attempts.append(target)
                    if len(self.active) > 2:
                        self.rejected += 1
                        return
                if method == "TEARDOWN":
                    self.active.discard(writer)
                cseq = next(line for line in request.split("\r\n") if line.startswith("CSeq:"))
                writer.write(f"RTSP/1.0 200 OK\r\n{cseq}\r\n\r\n".encode())
                await writer.drain()
                if method == "TEARDOWN":
                    return
        except asyncio.IncompleteReadError:
            pass
        finally:
            self.active.discard(writer)
            writer.close()
            await writer.wait_closed()

    async def request(self, reader, writer, method, url):
        writer.write(f"{method} {url} RTSP/1.0\r\nCSeq: 1\r\n\r\n".encode())
        await writer.drain()
        response = await reader.readuntil(b"\r\n\r\n")
        assert response.startswith(b"RTSP/1.0 200 OK")

    async def connect(self, port, url):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        for method in ("OPTIONS", "SETUP", "PLAY"):
            await self.request(reader, writer, method, url)
        return reader, writer


async def test_repeated_substream_recovery_respects_two_session_limit(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.audio = False
    svc.config.aiport.substream_discovery = True
    counter = _RtspSessionCounter()
    server = await asyncio.start_server(counter.serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    cam.stream_url = f"rtsp://127.0.0.1:{port}/main"
    selected = SimpleNamespace(url=f"rtsp://127.0.0.1:{port}/sub", profile_token="sub",
                               width=640, height=360, fps=5)
    monkeypatch.setattr(aiport, "asyncio", _FastAsyncio())
    monkeypatch.setattr(aiport, "discover_onvif_substream", AsyncMock(return_value=selected))
    monkeypatch.setattr(svc, "_ensure_analyzer", Mock())
    monkeypatch.setattr(svc, "_schedule_substream_recovery", Mock())
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "observed_video_fps", property(lambda self: 5))

    sessions = {}
    stops, created = [], []
    original_stop = aiport_flv.FlvStreamRelay.stop
    main_factory = svc._create_camera_relay
    sub_factory = svc._create_substream_relay

    def start(relay):
        if relay in sessions:
            return
        assert not relay._stopped
        sessions[relay] = asyncio.create_task(counter.connect(port, relay.rtsp_url))
        relay._stream_established = True
        relay.video_dimensions = (640, 360) if relay.rtsp_url == selected.url else (1920, 1080)

    async def stop(relay):
        stops.append(relay)
        connection = sessions.pop(relay, None)
        if connection is not None:
            reader, writer = await connection
            await counter.request(reader, writer, "TEARDOWN", relay.rtsp_url)
            writer.close()
            await writer.wait_closed()
        await original_stop(relay)

    async def ready(relay, **_kwargs):
        relay.start()
        await sessions[relay]
        return True

    def create_main(*args, **kwargs):
        relay = main_factory(*args, **kwargs)
        created.append(relay)
        return relay

    def create_sub(*args, **kwargs):
        relay = sub_factory(*args, **kwargs)
        created.append(relay)
        return relay

    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", start)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "stop", stop)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "wait_until_ready", ready)
    monkeypatch.setattr(svc, "_create_camera_relay", create_main)
    monkeypatch.setattr(svc, "_create_substream_relay", create_sub)

    selected_sources = asyncio.Queue()
    set_source = svc._set_analysis_source

    async def record_source(camera, relay, **kwargs):
        previous = camera.analysis_relay
        await set_source(camera, relay, **kwargs)
        if kwargs.get("active") == "profile" and relay is not previous:
            selected_sources.put_nowait(relay)

    monkeypatch.setattr(svc, "_set_analysis_source", record_source)
    cam.analysis_stream = "substream"
    cam.relay = svc._create_camera_relay(cam)
    cam.relay.start()
    await sessions[cam.relay]
    cam.substream_url = selected.url
    cam.substream_ready = True
    cam.substream_relay = svc._create_substream_relay(cam, selected.url)
    sink = {"avSerializer": {"destinations": ["tcp://192.0.2.2:7550"]}}
    await svc._handle_change_video_settings({
        "deviceID": cam.device_id, "video": {"video1": sink, "video2": sink, "video3": sink},
    })
    cam.analysis_task = asyncio.create_task(svc._manage_analysis_stream(cam))
    try:
        assert await asyncio.wait_for(selected_sources.get(), 10) is cam.substream_relay
        for _ in range(20):
            failed = cam.substream_relay
            await svc._fallback_substream_to_main(cam, failed)
            assert failed._stopped
            assert set(cam.relay.active_channels) == {"video1", "video2", "video3"}
            analysis = await asyncio.wait_for(selected_sources.get(), 10)
            assert cam.analysis_relay is analysis and cam.substream_relay is None
            await svc._recover_substream_after_fallback(cam, cam.stream_url, coincident_outage=True)
            assert cam.substream_relay is analysis
            assert set(analysis.active_channels) == {"video2", "video3"}
            assert len(sessions) == 2
        assert counter.peak == 2 and counter.rejected == 0
        assert len(created) == len(counter.attempts) == 22
    finally:
        await svc._stop_camera_pipelines(cam)
        server.close()
        await server.wait_closed()
    assert not sessions and not counter.active
    assert all(relay._stopped for relay in created)
    assert len(stops) == len(set(stops)) == len(created)


@pytest.mark.parametrize("first", ["analysis", "preview"])
async def test_concurrent_analysis_and_preview_share_pending_relay(tmp_path, monkeypatch, first):
    svc, cam = _analyzer_camera(tmp_path)
    cam.audio = False
    cam.analysis_stream = "substream"
    selected = SimpleNamespace(url="rtsp://192.0.2.1/sub", profile_token="sub",
                               width=640, height=360, fps=5)
    monkeypatch.setattr(aiport, "discover_onvif_substream", AsyncMock(return_value=selected))
    monkeypatch.setattr(svc, "_ensure_analyzer", Mock())
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "observed_video_fps", property(lambda self: 5))
    created, attempts, stops = [], [], []
    sessions = set()
    entered, both_entered, release, active = (asyncio.Event() for _ in range(4))
    waiters = 0
    original_factory = svc._create_substream_relay
    original_stop = aiport_flv.FlvStreamRelay.stop
    set_source = svc._set_analysis_source

    def create(*args, **kwargs):
        relay = original_factory(*args, **kwargs)
        created.append(relay)
        return relay

    def start(relay):
        if relay not in sessions:
            attempts.append(relay.rtsp_url)
            sessions.add(relay)
            assert len(sessions) <= 2
            relay._stream_established = True
            relay.video_dimensions = (640, 360) if relay.rtsp_url == selected.url else (1920, 1080)

    async def stop(relay):
        stops.append(relay)
        sessions.discard(relay)
        await original_stop(relay)

    async def ready(relay, **_kwargs):
        nonlocal waiters
        relay.start()
        waiters += 1
        entered.set()
        if waiters == 2:
            both_entered.set()
        await release.wait()
        return True

    async def record_source(*args, **kwargs):
        await set_source(*args, **kwargs)
        if kwargs.get("active") == "profile":
            active.set()

    monkeypatch.setattr(svc, "_create_substream_relay", create)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", start)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "stop", stop)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "wait_until_ready", ready)
    monkeypatch.setattr(svc, "_set_analysis_source", record_source)
    cam.relay = svc._create_camera_relay(cam)
    cam.relay.start()
    sink = {"avSerializer": {"destinations": ["tcp://192.0.2.2:7550"]}}
    await svc._handle_change_video_settings({"deviceID": cam.device_id, "video": {"video2": sink}})
    probe = None
    try:
        if first == "analysis":
            cam.analysis_task = asyncio.create_task(svc._manage_analysis_stream(cam))
            await asyncio.wait_for(entered.wait(), 10)
            probe = asyncio.create_task(svc._discover_and_attach_substream(cam, cam.stream_url))
        else:
            probe = asyncio.create_task(svc._discover_and_attach_substream(cam, cam.stream_url))
            await asyncio.wait_for(entered.wait(), 10)
            cam.analysis_task = asyncio.create_task(svc._manage_analysis_stream(cam))
        await asyncio.wait_for(both_entered.wait(), 10)
        assert len(created) == 1 and len(sessions) == 2
        release.set()
        assert await asyncio.wait_for(probe, 10)
        await asyncio.wait_for(active.wait(), 10)
        assert cam.analysis_relay is cam.substream_relay is created[0]
        cam.analysis_task.cancel()
        await asyncio.gather(cam.analysis_task, return_exceptions=True)
        assert not created[0].stopped
        assert set(created[0].active_channels) == {"video2"}
    finally:
        release.set()
        if probe is not None:
            await asyncio.gather(probe, return_exceptions=True)
        await svc._stop_camera_pipelines(cam)
    assert len(attempts) == 2 and not sessions
    assert len(stops) == len(set(stops)) == 2


@pytest.mark.parametrize("action", ["cancel_preview", "unpair"])
async def test_pending_shared_probe_cancellation_releases_only_its_ownership(tmp_path, monkeypatch, action):
    svc, cam = _analyzer_camera(tmp_path)
    cam.audio = False
    cam.analysis_stream = "substream"
    selected = SimpleNamespace(url="rtsp://192.0.2.1/sub", profile_token="sub",
                               width=640, height=360, fps=5)
    monkeypatch.setattr(aiport, "discover_onvif_substream", AsyncMock(return_value=selected))
    monkeypatch.setattr(svc, "_ensure_analyzer", Mock())
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "observed_video_fps", property(lambda self: 5))
    entered, both_entered, release, active = (asyncio.Event() for _ in range(4))
    waiters = 0
    stops = []
    original_stop = aiport_flv.FlvStreamRelay.stop
    set_source = svc._set_analysis_source

    def start(relay):
        relay._stream_established = True
        relay.video_dimensions = (640, 360)

    async def stop(relay):
        stops.append(relay)
        await original_stop(relay)

    async def ready(relay, **_kwargs):
        nonlocal waiters
        relay.start()
        waiters += 1
        entered.set()
        if waiters == 2:
            both_entered.set()
        await release.wait()
        return True

    async def record_source(*args, **kwargs):
        await set_source(*args, **kwargs)
        if kwargs.get("active") == "profile":
            active.set()

    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", start)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "stop", stop)
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "wait_until_ready", ready)
    monkeypatch.setattr(svc, "_set_analysis_source", record_source)
    cam.relay = svc._create_camera_relay(cam)
    cam.relay.start()
    cam.analysis_task = asyncio.create_task(svc._manage_analysis_stream(cam))
    try:
        await asyncio.wait_for(entered.wait(), 10)
        shared = cam.analysis_probe_relay
        cam.substream_task = asyncio.create_task(svc._discover_and_attach_substream(cam, cam.stream_url))
        await asyncio.wait_for(both_entered.wait(), 10)
        assert cam.substream_relay is shared
        if action == "cancel_preview":
            cam.substream_task.cancel()
            await asyncio.gather(cam.substream_task, return_exceptions=True)
            assert not shared.stopped and cam.substream_relay is None
            release.set()
            await asyncio.wait_for(active.wait(), 10)
            assert cam.analysis_relay is shared
        else:
            await svc._stop_camera_pipelines(cam)
            assert shared.stopped
    finally:
        release.set()
        await svc._stop_camera_pipelines(cam)
    assert stops.count(shared) == 1
    assert len(stops) == len(set(stops)) == 2
