import asyncio
import contextlib
import re
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from keystone import aiport_flv
from keystone.config import load_config

_VIDEO = 9
_AUDIO = 8
_FLV_HEADER = b"FLV\x01\x05\x00\x00\x00\x09\x00\x00\x00\x00"
_AVC_SEQUENCE = b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e\xff\xe1\x00\x02\x67\x42\x01\x00\x01\x68"
_KEYFRAME = b"\x17\x01\x00\x00\x00\x00\x00\x00\x01\x65"
_INTERFRAME = b"\x27\x01\x00\x00\x00\x00\x00\x00\x01\x41"


class FakeFfmpeg:
    def __init__(self, args: tuple[str, ...]) -> None:
        self.args = args
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.returncode: int | None = None
        self.terminate = Mock(side_effect=self.exit)

    def tag(self, tag_type: int, payload: bytes, ts_ms: int) -> None:
        self.stdout.feed_data(aiport_flv.build_flv_tag(tag_type, payload, ts_ms, extended=False))

    def exit(self, returncode: int = 0) -> None:
        self.returncode = returncode
        self.stdout.feed_eof()
        self.stderr.feed_eof()

    async def wait(self) -> int | None:
        return self.returncode


@pytest.fixture
def ffmpeg_launches(monkeypatch):
    launches: asyncio.Queue[FakeFfmpeg] = asyncio.Queue()

    async def launch(*args, **kwargs):
        proc = FakeFfmpeg(args)
        launches.put_nowait(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    return launches


def make_relay(**kwargs) -> aiport_flv.FlvStreamRelay:
    return aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_TIMING", rtsp_url="rtsp://192.0.2.10/stream", **kwargs,
    )


async def test_video_clocks_fall_back_to_legacy_clock(monkeypatch):
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(time=lambda: 100.0))
    relay = make_relay(clock_offset_ms=lambda: 125)
    relay.last_stream_clock_ms = 3_000
    assert relay.current_video_clocks() == relay.current_clocks() == (100_125, 3_000)

    relay.last_wall_clock_ms = 99_125
    assert relay.current_video_clocks() == relay.current_clocks() == (100_125, 4_000)


async def test_video_clocks_and_frame_anchors_survive_audio_skew_and_camera_pause(
    monkeypatch, ffmpeg_launches,
):
    now_ms = 110_000
    monkeypatch.setattr(
        aiport_flv, "time", SimpleNamespace(time=lambda: now_ms / 1000, monotonic=lambda: now_ms / 1000),
    )
    relay = make_relay()
    video = relay.subscribe_local()
    audio = relay.subscribe_local(video=False, audio=True)
    try:
        async with asyncio.timeout(2):
            proc = await ffmpeg_launches.get()
            assert proc.args[proc.args.index("-c:a") + 1] == "aac"  # Legacy default.
            proc.stdout.feed_data(_FLV_HEADER)
            proc.tag(_VIDEO, _AVC_SEQUENCE, 1_000)
            proc.tag(_AUDIO, b"\xaf\x00\x11\x88", 0)
            assert await audio.read() is not None
            assert relay.last_video_wall_clock_ms == 0
            assert video.frame_wall_ms(10_000) is None

            proc.tag(_VIDEO, _KEYFRAME, 10_000)
            assert await video.read() is not None
            now_ms = 110_500
            proc.tag(_VIDEO, _INTERFRAME, 10_500)
            assert await video.read() is not None

            now_ms = 110_750
            proc.tag(_AUDIO, b"\xaf\x01\x01", 8_000)
            assert await audio.read() is not None
            assert relay.current_clocks() == (110_750, 8_000)
            assert relay.current_video_clocks() == (110_750, 10_750)
            assert video.frame_wall_ms(10_500) == 110_500
            assert relay.last_video_wall_clock_ms == 110_500

            now_ms = 110_250  # A wall clock correction cannot move the video clock backward.
            assert relay.current_video_clocks() == (110_250, 10_500)

            now_ms = 116_000
            proc.tag(_VIDEO, _INTERFRAME, 11_000)
            assert await video.read() is not None
            cached = relay.subscribe_local()
            assert await cached.read() is not None
            for subscription in (video, cached):
                assert subscription.frame_wall_ms(10_000) == 110_000
                assert subscription.frame_wall_ms(10_500) == 110_500
                assert subscription.frame_wall_ms(10_750) == 110_750
                assert subscription.frame_wall_ms(11_000) == 116_000
                assert subscription.frame_wall_ms(11_250) == 116_250
            assert audio.frame_wall_ms(8_000) is None

            now_ms = 116_500
            proc.tag(_VIDEO, _KEYFRAME, 11_500)
            assert await video.read() is not None
            assert relay._gop_anchors == [(11_500, 116_500)]
            now_ms = 116_750
            proc.tag(_VIDEO, _AVC_SEQUENCE + b"\x00", 0)
            assert await video.read() is not None
            assert not relay._gop_anchors
            # The new sequence header did not replace the most recent video media clock.
            assert relay.current_video_clocks() == (116_750, 11_750)
            proc.tag(_VIDEO, _KEYFRAME, 11_750)
            assert await video.read() is not None
            assert relay._gop_anchors == [(11_750, 116_750)]
    finally:
        await relay.stop()
    assert not relay._gop_anchors


async def test_frame_wall_uses_anchor_cadence_and_clamps_at_next_anchor():
    subscription = aiport_flv.LocalFlvSubscription(make_relay(), _VIDEO)
    assert subscription.frame_wall_ms(500) is None
    subscription.record_wall_anchor(500, 100)
    assert subscription.frame_wall_ms(300) == 0
    assert subscription.frame_wall_ms(450) == 50
    subscription.record_wall_anchor(999, 550)  # Offset shift is below 50 ms.
    assert subscription.frame_wall_ms(999) == 599
    subscription.record_wall_anchor(1_000, 551)  # 500 ms since the first anchor.
    assert subscription.frame_wall_ms(999) == 551
    subscription.record_wall_anchor(1_100, 701)  # 50 ms offset shift before the cadence.
    assert subscription.frame_wall_ms(1_050) == 601
    assert subscription.frame_wall_ms(1_100) == 701


async def test_frame_wall_restarts_anchors_on_timestamp_rewind():
    subscription = aiport_flv.LocalFlvSubscription(make_relay(), _VIDEO)
    subscription.mark_live(10_000, wall_ms=110_000)
    subscription.mark_live(11_000, wall_ms=116_000)
    subscription.mark_live(100, wall_ms=200_000)
    assert subscription.frame_wall_ms(50) == 199_950
    assert subscription.frame_wall_ms(150) == 200_050
    assert subscription.frame_wall_ms(10_000) == 209_900


async def test_bootstrap_ignores_anchors_for_a_different_gop(monkeypatch):
    relay = make_relay()
    monkeypatch.setattr(relay, "start", lambda: None)
    relay._avc_sequence = _AVC_SEQUENCE
    relay._gop = [(42, aiport_flv.build_flv_tag(_VIDEO, _KEYFRAME, 42))]
    relay._gop_anchors = [(10, 110_000)]
    video = relay.subscribe_local()
    assert video.initialized
    assert video.frame_wall_ms(42) is None


@pytest.mark.parametrize("init_error", [False, True], ids=["header-timeout", "early-eof"])
async def test_audio_not_wanted_does_not_trigger_audio_fallback(ffmpeg_launches, init_error):
    unavailable = asyncio.Event()
    relay = make_relay(
        audio_wanted=lambda: False, video_header_timeout=0.05, audio_header_timeout=30,
        max_consecutive_failures=1, on_unavailable=unavailable.set,
    )
    relay.subscribe_local()
    try:
        async with asyncio.timeout(2):
            proc = await ffmpeg_launches.get()
            assert "-an" in proc.args and "-c:a" not in proc.args
            assert not relay._stream_has_audio
            if init_error:
                proc.stderr.feed_data(b"Error initializing output stream 0:1\n")
                proc.exit(1)
            await unavailable.wait()
        assert relay._use_audio
        assert relay._audio_header_failures == 0
        assert relay._next_audio_retry_mono == 0
    finally:
        await relay.stop()


@pytest.mark.parametrize("trigger", ["refresh", "sink", "launch-race"])
async def test_video_only_relay_reconnects_immediately_with_audio(monkeypatch, ffmpeg_launches, trigger):
    wanted = False
    sleep = AsyncMock(wraps=asyncio.sleep)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    relay = make_relay(
        audio_wanted=lambda: wanted, local_consumers_wanted=lambda: True, max_consecutive_failures=1,
    )
    monkeypatch.setattr(relay, "_maybe_start_sink_connect", Mock())
    if trigger == "launch-race":
        launch = asyncio.create_subprocess_exec

        async def launch_while_demand_changes(*args, **kwargs):
            nonlocal wanted
            proc = await launch(*args, **kwargs)
            wanted = True
            relay.refresh_audio()
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", launch_while_demand_changes)

    video = relay.subscribe_local()
    try:
        async with asyncio.timeout(2):
            video_only = await ffmpeg_launches.get()
            assert "-an" in video_only.args and "-c:a" not in video_only.args
            if trigger == "sink":
                # Upgrade an established stream as well as one still waiting for the header.
                video_only.stdout.feed_data(_FLV_HEADER)
                video_only.tag(_VIDEO, _AVC_SEQUENCE, 0)
                video_only.tag(_VIDEO, _KEYFRAME, 0)
                assert await video.read() is not None
                assert relay.set_channel("video1", "tcp://192.0.2.20:7550", "CAM_TIMING_0")
            elif trigger == "refresh":
                wanted = True
                relay.refresh_audio()
                relay.refresh_audio()  # Repeated notifications coalesce into one upgrade.

            with_audio = await ffmpeg_launches.get()
            assert with_audio.args[with_audio.args.index("-c:a") + 1] == "aac"
            assert "-an" not in with_audio.args
            assert relay._stream_has_audio
            wanted = False
            relay.refresh_audio()
            with_audio.terminate.assert_not_called()
        video_only.terminate.assert_called_once()
        sleep.assert_awaited_once_with(0.0)
        assert relay._consecutive_failures == 0
        assert relay._audio_header_failures == 0
        assert relay.last_error is None
        assert not relay.unavailable
    finally:
        await relay.stop()


async def test_audio_refresh_preserves_header_failure_cooldown(monkeypatch, ffmpeg_launches):
    wanted = True
    relay = make_relay(
        audio_wanted=lambda: wanted, local_consumers_wanted=lambda: True, audio_retry_cooldown=60,
    )
    monkeypatch.setattr(relay, "_maybe_start_sink_connect", Mock())
    relay.subscribe_local()
    try:
        async with asyncio.timeout(2):
            with_audio = await ffmpeg_launches.get()
            assert "-c:a" in with_audio.args
            wanted = False  # Startup failure classification follows the command that was launched.
            with_audio.stderr.feed_data(b"Error initializing output stream 0:1\n")
            with_audio.exit(1)
            video_only = await ffmpeg_launches.get()
            assert "-an" in video_only.args
            assert relay._audio_header_failures == 1
            retry_at = relay._next_audio_retry_mono
            assert retry_at > aiport_flv.time.monotonic()

            wanted = True
            relay.refresh_audio()
            assert relay.set_channel("video1", "tcp://192.0.2.20:7550", "CAM_TIMING_0")
            video_only.terminate.assert_not_called()
            assert relay._next_audio_retry_mono == retry_at
    finally:
        await relay.stop()


async def test_video_only_fallback_retries_audio_while_healthy(monkeypatch, ffmpeg_launches):
    real_sleep = asyncio.sleep

    async def no_wait(_delay: float) -> None:
        await real_sleep(0)

    sleep = AsyncMock(side_effect=no_wait)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    relay = make_relay(audio_header_timeout=0.05, audio_retry_cooldown=0, local_consumers_wanted=lambda: True)
    relay.subscribe_local()
    try:
        async with asyncio.timeout(5):
            for failures in range(1, aiport_flv._LIVE_AUDIO_RETRY_LIMIT + 2):
                with_audio = await ffmpeg_launches.get()
                assert "-c:a" in with_audio.args  # No audio header ever arrives, so the relay falls back.
                video_only = await ffmpeg_launches.get()
                assert "-an" in video_only.args
                assert relay._audio_header_failures == failures
                # Healthy video: without a live retry this stream would never come back with audio.
                video_only.stdout.feed_data(_FLV_HEADER)
                video_only.tag(_VIDEO, _AVC_SEQUENCE, 0)
                video_only.tag(_VIDEO, _KEYFRAME, 0)
                video_only.tag(_VIDEO, _INTERFRAME, 50)
                video_only.tag(_VIDEO, _KEYFRAME, 100)  # The retry waits for the next GOP.
            # Past the limit a camera with no usable audio keeps its stream; reconnects still retry.
            video_only.tag(_VIDEO, _INTERFRAME, 150)
            await real_sleep(0.1)
        assert ffmpeg_launches.empty()
        video_only.terminate.assert_not_called()
        assert sleep.await_args_list.count(((0.0,),)) == aiport_flv._LIVE_AUDIO_RETRY_LIMIT
    finally:
        await relay.stop()


async def test_relay_reconnects_when_video_stops_but_audio_continues(monkeypatch, ffmpeg_launches):
    now = 100.0
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    relay = make_relay()
    audio = relay.subscribe_local(video=False, audio=True)

    async def feed(at: float, *tags: tuple[int, bytes]) -> None:
        nonlocal now
        now = at
        for tag_type, payload in tags:
            proc.tag(tag_type, payload, int((at - 100) * 1000))
        assert await audio.read() is not None

    try:
        async with asyncio.timeout(2):
            proc = await ffmpeg_launches.get()
            proc.stdout.feed_data(_FLV_HEADER)
            await feed(100, (_VIDEO, _AVC_SEQUENCE), (_AUDIO, b"\xaf\x00\x11\x88"))
            await feed(125, (_AUDIO, b"\xaf\x01\x01"))  # A long wait for the first keyframe is not a stall.
            await feed(125, (_VIDEO, _KEYFRAME), (_AUDIO, b"\xaf\x01\x01"))
            await feed(140, (_VIDEO, _INTERFRAME), (_AUDIO, b"\xaf\x01\x01"))
            await feed(159, (_AUDIO, b"\xaf\x01\x01"))
            assert not relay.restarts

            now = 161.0
            proc.tag(_AUDIO, b"\xaf\x01\x01", 61_000)
            while not relay.restarts:
                await asyncio.sleep(0.01)
        assert relay.last_error == "TimeoutError: no video for 20s while audio continues"
        proc.terminate.assert_called_once()
    finally:
        await relay.stop()


async def test_relay_retries_when_reconnect_never_gets_a_keyframe(monkeypatch, ffmpeg_launches):
    now = 100.0
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    relay = make_relay(local_consumers_wanted=lambda: True)
    audio = relay.subscribe_local(video=False, audio=True)

    async def reconnect():
        proc = await ffmpeg_launches.get()
        audio = relay.subscribe_local(video=False, audio=True)
        proc.stdout.feed_data(_FLV_HEADER)
        proc.tag(_VIDEO, _AVC_SEQUENCE, 0)
        proc.tag(_AUDIO, b"\xaf\x00\x11\x88", 0)
        assert await audio.read() is not None
        return proc, audio

    try:
        async with asyncio.timeout(2):
            first = await ffmpeg_launches.get()
            first.stdout.feed_data(_FLV_HEADER)
            first.tag(_VIDEO, _AVC_SEQUENCE, 0)
            first.tag(_VIDEO, _KEYFRAME, 0)
            first.tag(_AUDIO, b"\xaf\x00\x11\x88", 0)
            assert await audio.read() is not None
            first.exit(1)

            for extra_video in (None, _INTERFRAME):
                proc, audio = await reconnect()
                now += 25
                if extra_video:
                    proc.tag(_VIDEO, extra_video, 25_000)
                proc.tag(_AUDIO, b"\xaf\x01\x01", 25_000)
                assert await audio.read() is not None
                now += 6
                proc.tag(_AUDIO, b"\xaf\x01\x01", 31_000)
                assert await audio.read() is None
                proc.terminate.assert_called_once()
                assert relay.last_error == "TimeoutError: no first video keyframe within 30s"

            recovered, audio = await reconnect()
            assert [call.args[0] for call in sleep.await_args_list] == [1.0, 2.0, 4.0]
            now += 25
            recovered.tag(_VIDEO, _KEYFRAME, 25_000)
            recovered.tag(_AUDIO, b"\xaf\x01\x01", 25_000)
            assert await audio.read() is not None
            now += 6
            recovered.tag(_AUDIO, b"\xaf\x01\x01", 31_000)
            assert await audio.read() is not None
            recovered.terminate.assert_not_called()
    finally:
        await relay.stop()


# cameras.<id>.relay_timestamps: smooth (#369): arrival-time video and audio for bursty cameras.

_AAC_SEQUENCE = b"\xaf\x00\x11\x88"
_AAC_FRAME = b"\xaf\x01\x21\x00"
_FRAME_MS = aiport_flv._AudioTsSmoother._FRAME_MS


def test_bursty_arrivals_become_even_and_monotonic():
    # A 20 fps camera delivering frames in bursts: five at once, then a 250 ms gap.
    arrivals = []
    t = 0
    for _ in range(40):
        arrivals.extend([t] * 5)
        t += 250
    smooth = aiport_flv._VideoTsSmoother()
    out = [smooth(ts) for ts in arrivals]
    deltas = [b - a for a, b in zip(out[20:-1], out[21:], strict=True)]
    assert all(d > 0 for d in deltas)
    # Each step stays within the +/-25% correction bound and averages the true 50 ms.
    assert all(37 <= d <= 63 for d in deltas)
    assert abs(sum(deltas) / len(deltas) - 50) < 1


def test_video_follows_a_lower_real_frame_rate():
    smooth = aiport_flv._VideoTsSmoother()
    out = [smooth(i * 105) for i in range(200)]  # ~9.5 fps in full dark
    assert abs((out[-1] - out[-41]) / 40 - 105) < 5


def _stalled_arrivals(step: float, *, stall_ms: int, burst_ms: int = 0, lost: bool = False) -> list[int]:
    """Arrival times over 60 s, with everything sent during a stall at 20 s delivered late or lost."""
    arrivals = []
    for i in range(int(60_000 / step)):
        sent = i * step
        if 20_000 <= sent < 20_000 + stall_ms:
            if lost:
                continue
            sent = 20_000 + stall_ms + (sent - 20_000) / stall_ms * burst_ms
        elif sent >= 20_000 + stall_ms:
            sent = max(sent, 20_000 + stall_ms + burst_ms)
        arrivals.append(round(sent))
    return arrivals


_SMOOTHERS = pytest.mark.parametrize(
    ("smoother", "step"), [(aiport_flv._VideoTsSmoother, 50), (aiport_flv._AudioTsSmoother, _FRAME_MS)],
    ids=["video", "audio"],
)


@_SMOOTHERS
@pytest.mark.parametrize("burst_ms", [0, 500])
@pytest.mark.parametrize("stall_ms", [2_000, 4_000, 9_000, 15_000])
def test_backlog_after_a_stall_fills_the_gap(smoother, step, stall_ms, burst_ms):
    """Protect drops a connection whose timestamps go backward (#426)."""
    smooth = smoother()
    arrivals = _stalled_arrivals(step, stall_ms=stall_ms, burst_ms=burst_ms)
    out = [smooth(ts) for ts in arrivals]
    assert None not in out  # Nothing was lost, so nothing needs dropping.
    deltas = [b - a for a, b in zip(out, out[1:], strict=False)]
    assert 0 < min(deltas) and max(deltas) <= step * 1.25 + 1
    assert max(ts - arrival for ts, arrival in zip(out, arrivals, strict=True)) < 1_000
    assert abs(out[-1] - arrivals[-1]) < 100


@_SMOOTHERS
@pytest.mark.parametrize("silence_ms", [600, 1_300, 3_000])
@pytest.mark.parametrize("stall_at", [3_000, 20_000])
def test_second_silence_does_not_give_up_on_the_backlog(smoother, step, stall_at, silence_ms):
    smooth = smoother()
    resumes, ends = stall_at + 9_000, stall_at + 9_000 + silence_ms
    arrivals = []
    for i in range(int(90_000 / step)):
        sent = round(i * step)
        if stall_at <= sent < ends:
            # Five frames get through between the stall and the second silence.
            sent = resumes if sent < stall_at + 5 * step else ends
        arrivals.append(sent)
    out = [smooth(ts) for ts in arrivals]
    assert None not in out
    deltas = [b - a for a, b in zip(out, out[1:], strict=False)]
    assert 0 < min(deltas) and max(deltas) <= step * 1.25 + 1
    assert max(ts - arrival for ts, arrival in zip(out, arrivals, strict=True)) < 1_000
    assert abs(out[-1] - arrivals[-1]) < 100


@pytest.mark.parametrize("fps", [1, 2, 2.5, 3])
@pytest.mark.parametrize("starts_at_20", [False, True])
def test_video_settles_on_a_very_low_frame_rate(fps, starts_at_20):
    smooth = aiport_flv._VideoTsSmoother()
    arrivals = [i * 50 for i in range(200)] if starts_at_20 else [0]
    arrivals += [arrivals[-1] + round(i * 1000 / fps) for i in range(1, int(60 * fps))]
    out = [smooth(ts) for ts in arrivals]
    deltas = [b - a for a, b in zip(out, out[1:], strict=False)]
    assert min(deltas) > 0
    settled = deltas[-int(20 * fps):]
    assert max(settled) - min(settled) < 0.15 * 1000 / fps
    assert abs(out[-1] - arrivals[-1]) < 100


def _frames(*segments: tuple[float, float], every_ms: int = 0) -> list[int]:
    """Arrival times for ``(fps, seconds)`` segments, optionally delivered only every ``every_ms``."""
    at, arrivals = 0.0, []
    for fps, seconds in segments:
        for _ in range(int(fps * seconds)):
            arrivals.append(round((at // every_ms + 1) * every_ms) if every_ms else round(at))
            at += 1000 / fps
    return arrivals


@pytest.mark.parametrize(
    ("before", "after"), [(1, 20), (2.5, 20), (5, 20), (1, 5), (20, 1), (20, 2.5), (20, 5), (30, 15)],
)
def test_video_stays_near_arrival_time_when_the_frame_rate_changes(before, after):
    smooth = aiport_flv._VideoTsSmoother()
    arrivals = _frames((before, 60), (after, 60))
    out = [smooth(ts) for ts in arrivals]
    assert all(b > a for a, b in zip(out, out[1:], strict=False))
    assert max(ts - arrival for ts, arrival in zip(out, arrivals, strict=True)) <= 500
    # A slower rate looks like a stall at first, so allow one jump while the relay learns it.
    settled = [(ts, arrival) for ts, arrival in zip(out, arrivals, strict=True) if arrival > 80_000]
    assert max(abs(ts - arrival) for ts, arrival in settled) < 100
    deltas = [b[0] - a[0] for a, b in zip(settled, settled[1:], strict=False)]
    assert max(deltas) <= 1000 / after * 1.25 + 1


@pytest.mark.parametrize(("fps", "every_ms"), [(2.5, 1_200), (5, 1_200), (1, 2_000), (20, 400)])
@pytest.mark.parametrize("starts_at_20", [False, True])
def test_video_learns_the_rate_across_bursts(fps, every_ms, starts_at_20):
    smooth = aiport_flv._VideoTsSmoother()
    arrivals = _frames((20, 30)) if starts_at_20 else []
    arrivals += [len(arrivals) * 50 + ts for ts in _frames((fps, 120), every_ms=every_ms)]
    out = [smooth(ts) for ts in arrivals]
    deltas = [b - a for a, b in zip(out, out[1:], strict=False)]
    assert min(deltas) > 0
    assert sum(delta > 1_100 for delta in deltas) <= starts_at_20  # At most one jump, to learn a much slower rate.
    settled = deltas[-int(60 * fps):]
    assert max(settled) - min(settled) < 0.4 * 1000 / fps


def test_audio_recovers_quickly_from_clustered_losses():
    smooth = aiport_flv._AudioTsSmoother()
    lost = {*range(1_000, 1_045), *range(1_092, 1_137)}  # Two losses of 45 frames, 47 good frames apart.
    behind = []
    last = None
    for i in range(3_000):
        if i in lost:
            continue
        arrival = round(i * _FRAME_MS)
        ts = smooth(arrival)
        assert ts is not None and (last is None or ts > last)
        last = ts
        if arrival - ts > 500:
            behind.append(arrival)
    assert behind and behind[-1] - round(1_137 * _FRAME_MS) < 1_200
    assert abs(last - arrival) < 100


@pytest.mark.parametrize("burst_ms", [400, 5_000])
def test_audio_recovers_from_a_burst_at_the_start(burst_ms):
    smooth = aiport_flv._AudioTsSmoother()
    arrivals = [burst_ms] * int(burst_ms / _FRAME_MS)
    arrivals += [round(burst_ms + i * _FRAME_MS) for i in range(1, 3_000)]
    pairs = [(ts, arrival) for arrival in arrivals if (ts := smooth(arrival)) is not None]
    assert all(b[0] > a[0] for a, b in zip(pairs, pairs[1:], strict=False))
    assert abs(pairs[-1][0] - pairs[-1][1]) < 100


@_SMOOTHERS
def test_jumps_forward_when_the_backlog_never_arrives(smoother, step):
    smooth = smoother()
    arrivals = _stalled_arrivals(step, stall_ms=9_000, lost=True)
    out = [smooth(ts) for ts in arrivals]
    assert all(b > a for a, b in zip(out, out[1:], strict=False))
    # Back at arrival time once a second has passed without catching up.
    assert all(abs(ts - arrival) < 100 for ts, arrival in zip(out, arrivals, strict=True) if arrival > 30_200)


def test_audio_drops_a_late_backlog_instead_of_staying_ahead():
    smooth = aiport_flv._AudioTsSmoother()
    # Too slow to catch up at first, so the timeline jumps; then the rest lands at once.
    arrivals = _stalled_arrivals(_FRAME_MS, stall_ms=3_000, burst_ms=3_000)
    pairs = [(ts, arrival) for arrival in arrivals if (ts := smooth(arrival)) is not None]
    assert all(b[0] > a[0] for a, b in zip(pairs, pairs[1:], strict=False))
    assert abs(pairs[-1][0] - pairs[-1][1]) < 100


def test_audio_keeps_the_aac_cadence_through_bursty_arrivals():
    smooth = aiport_flv._AudioTsSmoother()
    clock = aiport_flv._AacSampleClock()
    # Frames arrive in bursts of eight every ~171 ms, like the camera's RTP audio.
    arrivals = [round((i // 8) * 8 * _FRAME_MS) for i in range(800)]
    dts = [clock.advance(smooth(ts)) for ts in arrivals]
    assert {b - a for a, b in zip(dts, dts[1:], strict=False)} == {1024}


@pytest.mark.parametrize(
    ("rate_error", "drop_every"),
    [(-500e-6, 0), (500e-6, 0), (0.0, 300)],
    ids=["slow-clock", "fast-clock", "skipped-frames"],
)
def test_audio_stays_locked_to_arrival_time(rate_error, drop_every):
    """A pure sample count drifts seconds from the video over hours; the smoother must not."""
    smooth = aiport_flv._AudioTsSmoother()
    clock = aiport_flv._AacSampleClock()
    frames = int(2 * 3600 * 1000 / _FRAME_MS)  # Two hours of audio.
    worst, steps = 0.0, set()
    for i in range(frames):
        if drop_every and i % drop_every == 0:
            continue  # The camera never sent this frame.
        # Bursts of eight frames, delivered late, on top of the camera's clock error.
        arrival = (i // 8 + 1) * 8 * _FRAME_MS * (1 + rate_error)
        ts = smooth(round(arrival))
        if ts is None:
            continue
        worst = max(worst, abs(ts - arrival))
        last = clock.last_dts
        dts = clock.advance(ts)
        if last is not None:
            steps.add(dts - last)
    # A sample count alone would be 3.6 s off for the clock cases and 7.2 s for the skips.
    assert worst < 250
    # Between corrections the AAC cadence is exact; a correction is a gap of whole frames
    # (to FLV's 1 ms resolution), never a small step or a step backward.
    assert 1024 in steps
    assert all(step == 1024 or step >= 2 * 1024 - 48 for step in steps)


def _flv_tags(buf: bytes) -> list[tuple[int, int, bytes]]:
    """Parse Protect extendedFlv tags (each followed by PreviousTagSize and a 16-byte trailer)."""
    tags, off = [], 13
    while off + 11 <= len(buf):
        size = int.from_bytes(buf[off + 1:off + 4], "big")
        end = off + 11 + size + 4 + 16
        if end > len(buf):
            break
        ts = (buf[off + 7] << 24) | int.from_bytes(buf[off + 4:off + 7], "big")
        tags.append((buf[off], ts, bytes(buf[off + 11:off + 11 + size])))
        off = end
    return tags


def _amf_number(payload: bytes, key: bytes) -> float:
    at = payload.index(key) + len(key)
    assert payload[at] == 0x00  # AMF0 number marker
    return struct.unpack(">d", payload[at + 1:at + 9])[0]


@pytest.mark.parametrize("smooth", [True, False], ids=["smooth", "camera"])
async def test_ffmpeg_args_use_arrival_time_only_in_smooth_mode(ffmpeg_launches, smooth):
    relay = make_relay(smooth_timestamps=smooth, local_consumers_wanted=lambda: True)
    relay.subscribe_local()
    try:
        async with asyncio.timeout(2):
            proc = await ffmpeg_launches.get()
        args = list(proc.args)
        assert ("-use_wallclock_as_timestamps" in args) is smooth
        if smooth:
            assert args.index("-use_wallclock_as_timestamps") < args.index("-i")
        assert not any("asetpts" in arg for arg in args)
    finally:
        await relay.stop()


async def test_smooth_relay_anchors_protect_on_video_and_keeps_that_anchor(monkeypatch, ffmpeg_launches):
    clock = SimpleNamespace(wall=1_000.0, mono=50.0)
    monkeypatch.setattr(
        aiport_flv, "time", SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono),
    )
    received = bytearray()
    connected = asyncio.Event()

    async def ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connected.set()
        while chunk := await reader.read(65536):
            received.extend(chunk)
        writer.close()

    server = await asyncio.start_server(ingest, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    relay = make_relay(
        destination=f"tcp://127.0.0.1:{port}", stream_name="REC", channel="video1",
        include_audio=True, smooth_timestamps=True,
    )
    try:
        async with asyncio.timeout(5):
            relay.start()
            proc = await ffmpeg_launches.get()
            proc.stdout.feed_data(_FLV_HEADER)
            proc.tag(_VIDEO, _AVC_SEQUENCE, 0)
            proc.tag(_AUDIO, _AAC_SEQUENCE, 0)
            proc.tag(_VIDEO, _KEYFRAME, 10_000)
            await connected.wait()
            while relay._sinks["video1"].writer is None:
                await asyncio.sleep(0.01)
            # Audio running 1 s behind the video must not set Protect's anchor.
            proc.tag(_AUDIO, _AAC_FRAME, 9_000)
            proc.tag(_VIDEO, _INTERFRAME, 10_050)
            # Later keyframes, well past the 2 s periodic sync interval.
            for n in range(1, 4):
                clock.mono += 3
                clock.wall += 3
                proc.tag(_VIDEO, _KEYFRAME, 10_000 + 3_000 * n)
            while len([t for t in _flv_tags(received) if t[0] == _VIDEO]) < 5:
                await asyncio.sleep(0.01)
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()

    syncs = [payload for kind, _, payload in _flv_tags(received) if kind == 18 and b"onClockSync" in payload]
    assert len(syncs) == 1
    # The keyframe arrived at 1000 s; the audio tag's -1 s doesn't move that.
    assert _amf_number(syncs[0], b"streamClock") == 10_000
    assert _amf_number(syncs[0], b"wallClock") == 1_000_000


class SmoothRelay:
    """A smooth relay on a fake clock, fed one video tag at a time, with a Protect ingest to connect to."""

    def __init__(self, monkeypatch, launches) -> None:
        self.now_ms = 0
        self.clock_offset_ms = 0
        self.received = bytearray()
        self._launches = launches
        monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(
            time=lambda: 1_000 + self.now_ms / 1000, monotonic=lambda: 50 + self.now_ms / 1000,
        ))
        self.relay = make_relay(smooth_timestamps=True, clock_offset_ms=lambda: self.clock_offset_ms)

    @contextlib.asynccontextmanager
    async def running(self):
        async def ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            while chunk := await reader.read(65536):
                self.received.extend(chunk)
            writer.close()

        self._server = await asyncio.start_server(ingest, "127.0.0.1", 0)
        try:
            async with asyncio.timeout(5):
                self.video = self.relay.subscribe_local()
                self.proc = await self._launches.get()
                self.proc.stdout.feed_data(_FLV_HEADER)
                self.proc.tag(_VIDEO, _AVC_SEQUENCE, 0)
                yield self
        finally:
            await self.relay.stop()
            self._server.close()
            await self._server.wait_closed()

    async def frame(self, ts_ms: int, *, read_at: int | None = None, payload: bytes = _INTERFRAME) -> None:
        self.now_ms = ts_ms if read_at is None else read_at
        self.proc.tag(_VIDEO, payload, ts_ms)
        assert await self.video.read() is not None

    async def connect(self) -> None:
        self.relay.set_channel("video1", f"tcp://127.0.0.1:{self._server.sockets[0].getsockname()[1]}", "REC")
        self.relay._maybe_start_sink_connect(self.relay._sinks["video1"])
        while self.relay._sinks["video1"].writer is None:
            await asyncio.sleep(0.01)

    async def anchors(self, count: int) -> list[float]:
        """Wall time minus stream time of every onClockSync, relative to the fake clock's start."""
        while self.received.count(b"onClockSync") < count:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # Let an unexpected extra one arrive.
        return [
            _amf_number(payload, b"wallClock") - _amf_number(payload, b"streamClock") - 1_000_000
            for kind, _, payload in _flv_tags(self.received) if kind == 18 and b"onClockSync" in payload
        ]


async def test_headers_and_end_tags_stay_on_the_smoothed_clock(monkeypatch, ffmpeg_launches):
    """Every tag Protect gets must have a DTS no earlier than the one before it on that track (#426)."""
    async with SmoothRelay(monkeypatch, ffmpeg_launches).running() as cam:
        cam.proc.tag(_AUDIO, _AAC_SEQUENCE, 0)
        await cam.frame(0, payload=_KEYFRAME)
        await cam.connect()
        audio = 0
        for ts in range(50, 5_000, 50):
            while audio * _FRAME_MS < ts:
                cam.proc.tag(_AUDIO, _AAC_FRAME, round(audio * _FRAME_MS))
                audio += 1
            await cam.frame(ts)
        # Five seconds of backlog land at once, with new headers, metadata and an end tag among them.
        for n in range(100):
            if n == 20:
                cam.proc.tag(_VIDEO, _AVC_SEQUENCE, 10_000)
                cam.proc.tag(_AUDIO, _AAC_SEQUENCE, 10_000)
                cam.proc.tag(0x12, aiport_flv._amf0_string("onMetaData") + aiport_flv.encode_amf0_object({}), 10_000)
                cam.proc.tag(_VIDEO, b"\x17\x02\x00\x00\x00", 10_000)
            for _ in range(2):
                cam.proc.tag(_AUDIO, _AAC_FRAME, 10_000)
            await cam.frame(10_000)
        await cam.frame(10_050)
        while cam.received.count(_INTERFRAME) < 200:
            await asyncio.sleep(0.01)
    seen = {}
    headers = 0
    off = 13
    while off < len(cam.received):
        kind, end = cam.received[off], off + 15 + int.from_bytes(cam.received[off + 1:off + 4], "big")
        ts = (cam.received[off + 7] << 24) | int.from_bytes(cam.received[off + 4:off + 7], "big")
        _, _, dts = aiport_flv._EXTENDED_TRAILER.unpack_from(cam.received, end)
        assert (ts, dts) >= seen.get(kind, (0, 0))
        seen[kind] = (ts, dts)
        headers += cam.received[off + 12] == 0x00 and kind != 0x12
        off = end + aiport_flv._EXTENDED_TRAILER.size
    assert headers == 4  # Two at connect, two in the backlog.


@pytest.mark.parametrize("reader", ["live", "cached", "replay"])
async def test_detector_places_a_backlog_where_the_recording_does(monkeypatch, ffmpeg_launches, reader):
    async with SmoothRelay(monkeypatch, ffmpeg_launches).running() as cam:
        cam.relay.motion_video = video = aiport_flv.MotionVideoBuffer()
        video.enabled = True
        await cam.frame(0, payload=_KEYFRAME)
        await cam.connect()
        for ts in range(50, 1_000, 50):
            await cam.frame(ts)
        # The camera went quiet for 4.75 s and then sent everything at once.
        for _ in range(95):
            await cam.frame(5_750)
        [offset] = await cam.anchors(1)
        stream_ms = cam.relay.last_video_stream_clock_ms
        if reader == "replay":
            packet = video._packets[20]
            assert (packet.stream_ms, packet.arrival_ms - 50_000) == (1_000, 5_750)
            assert packet.mono_ms - 50_000 == packet.stream_ms + offset
        else:
            frames = cam.video if reader == "live" else cam.relay.subscribe_local()
            for at in (1_000, 3_000, stream_ms):
                assert frames.frame_wall_ms(at) == 1_000_000 + at + offset
        # Events stamped "now" use the same mapping.
        assert cam.relay.current_video_clocks() == (1_005_750, 5_750 - offset)


async def test_connection_opened_during_a_stall_gets_the_right_clock(monkeypatch, ffmpeg_launches):
    async with SmoothRelay(monkeypatch, ffmpeg_launches).running() as cam:
        await cam.frame(0, payload=_KEYFRAME)
        for ts in range(50, 1_000, 50):
            await cam.frame(ts)
        await cam.connect()
        # FFmpeg holds the last frame before the stall until the stall ends, then the backlog follows.
        await cam.frame(1_000, read_at=10_000)
        for _ in range(180):
            await cam.frame(10_000)
        for ts in range(10_050, 12_000, 50):
            await cam.frame(ts)
        assert await cam.anchors(1) == [0]


async def test_anchor_is_corrected_only_when_it_is_wrong(monkeypatch, ffmpeg_launches):
    async with SmoothRelay(monkeypatch, ffmpeg_launches).running() as cam:
        # The first frames waited 1.5 s while FFmpeg probed the stream.
        await cam.frame(0, read_at=1_500, payload=_KEYFRAME)
        await cam.connect()
        for ts in range(50, 1_500, 50):
            await cam.frame(ts, read_at=1_500)
        assert await cam.anchors(1) == [1_500]
        for ts in range(1_500, 8_000, 50):
            await cam.frame(ts, payload=_KEYFRAME if ts % 2_000 == 0 else _INTERFRAME)
        assert await cam.anchors(2) == [1_500, 0]
        # Protect's time sync answers after the relay connected; a small change isn't worth a correction.
        cam.clock_offset_ms = 100
        for ts in range(8_000, 12_000, 50):
            await cam.frame(ts, payload=_KEYFRAME if ts % 2_000 == 0 else _INTERFRAME)
        cam.clock_offset_ms = 2_000
        for ts in range(12_000, 16_000, 50):
            await cam.frame(ts, payload=_KEYFRAME if ts % 2_000 == 0 else _INTERFRAME)
        assert await cam.anchors(3) == [1_500, 0, 2_000]


async def test_smooth_relay_restarts_when_ffmpeg_timestamps_wrap(monkeypatch, ffmpeg_launches):
    async with SmoothRelay(monkeypatch, ffmpeg_launches).running() as cam:
        await cam.frame((1 << 31) - 100, read_at=0, payload=_KEYFRAME)
        await cam.frame((1 << 31) - 50, read_at=50)
        cam.proc.tag(_VIDEO, _INTERFRAME, 0)
        while not cam.relay.last_error:
            await asyncio.sleep(0.01)
        assert cam.relay.last_error == "RuntimeError: FFmpeg's FLV timestamps wrapped around"


@pytest.mark.parametrize(("value", "expected"), [("smooth", "smooth"), ("Camera", "camera")])
def test_camera_relay_timestamps_config(tmp_path: Path, value, expected):
    path = tmp_path / "config.yaml"
    path.write_text(
        'device: {advertise_ip: 127.0.0.1}\ncameras:\n  "aa:bb:cc:dd:ee:01":\n'
        f"    relay_timestamps: {value}\n",
        encoding="utf-8",
    )
    cfg = load_config(path, use_env=False, yaml_warnings=[])
    assert cfg.cameras["aa:bb:cc:dd:ee:01"].relay_timestamps == expected


def test_camera_relay_timestamps_rejects_unknown_mode(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(
        'device: {advertise_ip: 127.0.0.1}\ncameras:\n  "aa:bb:cc:dd:ee:01":\n    relay_timestamps: wallclock\n',
        encoding="utf-8",
    )
    message = "cameras.aa:bb:cc:dd:ee:01.relay_timestamps must be one of: camera, smooth"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        load_config(path, use_env=False, yaml_warnings=[])
