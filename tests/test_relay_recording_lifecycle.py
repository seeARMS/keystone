import asyncio
from unittest.mock import Mock

from test_aiport import _analyzer_camera

from keystone import aiport_flv


async def test_recording_relay_survives_analyzer_replacement_and_channel_close(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.audio = False
    cam.analysis_stream = "substream"
    svc.config.aiport.camera_clock = "ALL"
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", Mock())
    monkeypatch.setattr(svc, "_ensure_analyzer", Mock())
    cam.relay = svc._create_camera_relay(cam)
    relay = cam.relay
    relay.set_channel("video1", "tcp://192.0.2.2:7550", "recording")
    cam.channels["video1"] = ("tcp://192.0.2.2:7550", "recording")
    analysis = cam.analysis_relay = svc._create_substream_relay(cam, "rtsp://192.0.2.1/sub", analysis_only=True)
    cam.analysis_task = asyncio.create_task(asyncio.Event().wait())
    cancelling, release = asyncio.Event(), asyncio.Event()

    async def slow_cancel():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelling.set()
            await release.wait()
            raise

    cam.analyzer_task = asyncio.create_task(slow_cancel())
    await asyncio.sleep(0)
    replacement = asyncio.create_task(svc._set_analysis_source(cam, None, active=None))
    try:
        await asyncio.wait_for(cancelling.wait(), 2)
        await svc._handle_change_video_settings({
            "deviceID": cam.device_id,
            "video": {"video1": {"avSerializer": {"destinations": ["file:///dev/null"]}}},
        })
        assert cam.relay is relay
        assert not relay._stopped
        assert relay._camera_clock_enabled
    finally:
        release.set()
        await replacement
        await svc._stop_camera_pipelines(cam)
        await analysis.stop()


async def test_recording_relay_releases_after_analysis_manager_finishes(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.audio = False
    cam.analysis_stream = "substream"
    monkeypatch.setattr(aiport_flv.FlvStreamRelay, "start", Mock())
    cam.relay = relay = svc._create_camera_relay(cam)
    relay.set_channel("video1", "tcp://192.0.2.2:7550", "recording")
    cam.channels["video1"] = ("tcp://192.0.2.2:7550", "recording")
    cam.analysis_task = asyncio.create_task(asyncio.Event().wait())
    assert relay.has_local_consumers
    cam.analysis_task.cancel()
    await asyncio.gather(cam.analysis_task, return_exceptions=True)
    assert not relay.has_local_consumers
    await svc._handle_change_video_settings({
        "deviceID": cam.device_id,
        "video": {"video1": {"avSerializer": {"destinations": ["file:///dev/null"]}}},
    })
    assert relay._stopped and cam.relay is None
    await svc._stop_camera_pipelines(cam)
