"""Analysis clock regressions."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import test_aiport_flv_timing
from test_aiport import _analyzer_camera
from test_aiport_flv_timing import (
    _AUDIO,
    _AVC_SEQUENCE,
    _FLV_HEADER,
    _INTERFRAME,
    _KEYFRAME,
    _VIDEO,
    make_relay,
)

from keystone import aiport_flv

ffmpeg_launches = test_aiport_flv_timing.ffmpeg_launches


async def test_recording_anchor_requires_fresh_picture(monkeypatch, ffmpeg_launches):
    now = 100.0
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    relay = make_relay()
    video = relay.subscribe_local()
    audio = relay.subscribe_local(video=False, audio=True)
    fresh = relay.fresh_video_clocks
    try:
        async with asyncio.timeout(3):
            proc = await ffmpeg_launches.get()
            proc.stdout.feed_data(_FLV_HEADER)
            proc.tag(_VIDEO, _AVC_SEQUENCE, 0)
            proc.tag(_AUDIO, b"\xaf\x00\x11\x88", 0)
            await audio.read()
            assert fresh() is None
            proc.tag(_VIDEO, _KEYFRAME, 45_200)
            await video.read()
            assert fresh() is not None
            now += 13.39
            proc.tag(_AUDIO, b"\xaf\x01\x01", 58_590)
            await audio.read()
            assert fresh() is None
            proc.tag(_VIDEO, _AVC_SEQUENCE + b"\x00", 58_590)
            await video.read()
            assert fresh() is None
            proc.tag(_VIDEO, _INTERFRAME, 58_600)
            await video.read()
            assert fresh() is not None
    finally:
        await relay.stop()


def test_video_resume_does_not_expand_freshness_or_revalidate_old_frames(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0]))
    relay = make_relay()
    relay._stream_established = True
    relay._record_video_timestamp(45_200, now[0])
    relay.last_video_wall_clock_ms = 100_000
    generation = relay.media_generation
    now[0] += 13.39
    assert relay.fresh_video_clocks() is None
    relay._record_video_timestamp(58_590, now[0])
    assert relay.media_generation == generation + 1
    assert list(relay._video_timestamps) == [58_590]
    now[0] += 4
    assert relay.fresh_video_clocks() is None


async def test_inband_format_changes_invalidate_even_during_restart_cooldown(monkeypatch, ffmpeg_launches):
    monkeypatch.setattr(aiport_flv, "avc_sequence_dimensions", lambda _: (640, 360))
    dimensions = iter([(1280, 720), (640, 360)])
    monkeypatch.setattr(aiport_flv, "inband_sps_dimensions", lambda *a, **kw: next(dimensions))
    relay = make_relay()
    relay._last_format_restart_mono = aiport_flv.time.monotonic()
    video = relay.subscribe_local()
    try:
        async with asyncio.timeout(3):
            proc = await ffmpeg_launches.get()
            proc.stdout.feed_data(_FLV_HEADER)
            proc.tag(_VIDEO, _AVC_SEQUENCE, 0)
            generation = relay.media_generation
            proc.tag(_VIDEO, _KEYFRAME, 1000)
            await video.read()
            assert relay.video_dimensions == (1280, 720)
            assert relay.media_generation > generation
            generation = relay.media_generation
            proc.tag(_VIDEO, _KEYFRAME, 2000)
            await video.read()
            assert relay.video_dimensions == (640, 360)
            assert relay.media_generation > generation
    finally:
        await relay.stop()


def test_consistent_slow_video_cadence_is_learned(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0]))
    relay = make_relay()
    relay._stream_established = True
    for index in range(5):
        relay._record_video_timestamp(index * 4000, now[0])
        now[0] += 4
    assert relay.observed_video_fps == .25
    assert len(relay._video_timestamps) >= 2



def _expired_anchor_relay():
    """Real relay clock code backed by an expired monotonic anchor."""
    import time

    relay = make_relay()
    relay._stream_established = True
    relay.last_video_wall_clock_ms = 100_000
    relay.last_video_stream_clock_ms = 100_000
    relay._video_timestamps.extend([0, 1000])
    relay._last_video_timestamp_mono = time.monotonic() - 30.0
    return relay


async def test_expired_recording_anchor_blocks_analysis_events(monkeypatch, tmp_path):
    """An expired recording video anchor cannot emit an independent analysis event."""
    from keystone import aiport

    svc, cam = _analyzer_camera(tmp_path)
    cam.analysis_stream = "substream"
    cam.analysis_dimensions = (640, 360)
    relay = _expired_anchor_relay()
    cam.relay = relay
    cam.analysis_relay = SimpleNamespace(
        stream_established=True, restarts=1, media_generation=0,
        observed_video_fps=2, video_dimensions=(640, 360),
        current_video_clocks=lambda: (100_000, 100_000),
        subscribe_local=lambda: SimpleNamespace(closed=False, overflowed=False),
    )
    emit = AsyncMock()
    monkeypatch.setattr(svc, "_emit_smart_event", emit)

    async def sleep_once(_delay):
        svc._cameras.clear()

    monkeypatch.setattr(aiport.asyncio, "sleep", sleep_once)
    await svc._analyze_camera_loop(cam)
    emit.assert_not_awaited()
    assert relay.fresh_video_clocks() is None
