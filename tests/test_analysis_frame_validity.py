"""Analysis frames regressions."""

from unittest.mock import AsyncMock

from test_aiport import _analyzer_camera, _make_jpeg

from keystone import aiport


async def test_snapshot_rejects_cached_frame_after_relay_restart(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.analysis_stream = "substream"
    cam.relay = svc._create_camera_relay(cam)
    cam.analysis_relay = svc._create_substream_relay(cam, "rtsp://192.0.2.1/sub", analysis_only=True)
    cam.analysis_dimensions = (640, 360)
    cam.relay._stream_established = cam.analysis_relay._stream_established = True
    cam.analysis_relay.video_dimensions = (640, 360)
    monkeypatch.setattr(cam.relay, "fresh_video_clocks", lambda: (100_000, 42_000))
    cam.latest_frame_identity = aiport._AnalysisFrameIdentity.capture(cam, cam.analysis_dimensions)
    cam.latest_frame = _make_jpeg()
    import time
    cam.latest_frame_at = time.monotonic()
    upload = AsyncMock()
    monkeypatch.setattr(svc, "_upload_snapshot", upload)
    try:
        assert svc._live_analyzer_frames(cam)[1] == cam.latest_frame
        cam.relay.restarts += 1
        result = await svc._handle_get_request({"what": "snapshot", "uri": "http://example.invalid/s", "deviceID": cam.device_id})
        assert result["statusCode"] == 404
        upload.assert_not_awaited()
    finally:
        await svc._stop_camera_pipelines(cam)


async def test_max_snapshot_rejects_analysis_replaced_during_decode(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    svc, cam = _analyzer_camera(tmp_path)
    cam.analysis_stream = "substream"
    entered, release = asyncio.Event(), asyncio.Event()
    cam.relay = svc._create_camera_relay(cam)
    cam.relay._stream_established = True
    monkeypatch.setattr(cam.relay, "snapshot_keyframe_flv", AsyncMock(return_value=b"keyframe"))
    monkeypatch.setattr(cam.relay, "fresh_video_clocks", lambda: (100_000, 42_000))
    cam.analysis_relay = SimpleNamespace(stream_established=True, restarts=1, media_generation=0,
                                         video_dimensions=(640, 360))
    cam.analysis_dimensions = (640, 360)

    async def communicate(_data):
        entered.set()
        await release.wait()
        return b"\xff\xd8image\xff\xd9", b""

    proc = SimpleNamespace(returncode=0, communicate=communicate)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr(aiport, "terminate_process", AsyncMock())
    task = asyncio.create_task(svc._capture_source_snapshot(cam))
    await asyncio.wait_for(entered.wait(), 2)
    cam.analysis_relay.restarts += 1
    release.set()
    assert await task is None
