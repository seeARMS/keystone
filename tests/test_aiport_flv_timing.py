import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from keystone import aiport_flv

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


def send_audio_metadata(proc, rate):
    metadata = aiport_flv._amf0_string("onMetaData") + aiport_flv.encode_amf0_object({"audiosamplerate": rate})
    proc.tag(aiport_flv._FLV_SCRIPT, metadata, 0)


@pytest.mark.parametrize("rate,config", [(48000, b"\x11\x88"), (32000, b"\x12\x88"), (44100, b"\x12\x08"), (16000, b"\x14\x08"), (16000, bytes.fromhex("140856e500"))])
async def test_aac_passthrough_sample_clock(rate, config, ffmpeg_launches, monkeypatch):
    relay = make_relay(aac_passthrough="auto")
    video = relay.subscribe_local()
    audio = relay.subscribe_local(video=False, audio=True)
    try:
        async with asyncio.timeout(2):
            proc = await ffmpeg_launches.get()
            relay._audio_header_failures = 1
            relay._next_audio_retry_mono = aiport_flv.time.monotonic()
            proc.stdout.feed_data(_FLV_HEADER)
            send_audio_metadata(proc, rate)
            proc.tag(_VIDEO, _AVC_SEQUENCE, 0)
            proc.tag(_AUDIO, b"\xaf\x00" + config, 0)
            assert await audio.read() is not None
            assert relay._audio_header_failures == 0
            assert relay._next_audio_retry_mono == 0.0
            proc.tag(_VIDEO, _KEYFRAME, 0)
            assert await video.read() is not None
            for frame in range(100):
                stamp = round(frame * 1024 * 1000 / rate)
                proc.tag(_AUDIO, b"\xaf\x01\x01", stamp)
                assert await audio.read() is not None
                assert relay._gop[-1][1].endswith(aiport_flv.build_extended_trailer(frame * 1024, clockrate=rate))
            write = Mock(return_value=True)
            monkeypatch.setattr(relay, "_write_to_sink", write)
            sink = aiport_flv._FlvChannelSink("video2", "tcp://192.0.2.20:7550", "CAM_TIMING_1")
            assert relay._bootstrap_sink(
                sink, ext_head=_FLV_HEADER, cached_metadata=None, cached_avc_seq=_AVC_SEQUENCE,
                cached_aac_seq=b"\xaf\x00" + config, gop_tags=list(relay._gop), ts_ms=stamp,
                now_mono=10.0, last_audio_dts=99 * 1024, audio_rate=rate,
            )
            header = aiport_flv.build_flv_tag(_AUDIO, b"\xaf\x00" + config, 0, clockrate=rate, dts=0)
            assert header in write.call_args.args[1]
    finally:
        await relay.stop()


@pytest.mark.parametrize(("last_audio_dts", "expected_dts"), [(80_512, 80_512), (90_000, 80_000), (None, 80_000)])
def test_bootstrap_sink_aac_passthrough_clock(monkeypatch, last_audio_dts, expected_dts):
    relay = make_relay()
    write = Mock(return_value=True)
    monkeypatch.setattr(relay, "_write_to_sink", write)
    sink = aiport_flv._FlvChannelSink("video1", "tcp://192.0.2.20:7550", "CAM_TIMING_0")
    aac_seq = b"\xaf\x00\x14\x08"

    assert relay._bootstrap_sink(
        sink, ext_head=_FLV_HEADER, cached_metadata=None, cached_avc_seq=_AVC_SEQUENCE,
        cached_aac_seq=aac_seq, gop_tags=[], ts_ms=5000, now_mono=10.0,
        last_audio_dts=last_audio_dts, audio_rate=16000,
    )
    expected_tag = aiport_flv.build_flv_tag(
        _AUDIO, aac_seq, expected_dts // 16, clockrate=16000, dts=expected_dts,
    )
    assert expected_tag in write.call_args.args[1]


@pytest.mark.parametrize("cqp_fallback", [False, True], ids=["rtsp-offline", "vaapi-cqp"])
async def test_aac_passthrough_survives_startup_failure(ffmpeg_launches, cqp_fallback):
    relay = make_relay(
        aac_passthrough="auto", local_consumers_wanted=lambda: True,
        vaapi_transcode=aiport_flv.VaapiTranscode("/dev/dri/renderD128", False, None, 29)
        if cqp_fallback else None,
    )
    relay.transcoding = cqp_fallback
    relay.start()
    try:
        async with asyncio.timeout(3):
            proc = await ffmpeg_launches.get()
            if cqp_fallback:
                proc.stderr.feed_data(
                    b"[h264_vaapi @ 0x123] Driver does not support any RC mode compatible with "
                    b"selected options (supported modes: CQP).\n"
                )
            else:
                proc.stderr.feed_data(b"[tcp @ 0x123] Connection refused\n")
            proc.exit(1)
            retried = await ffmpeg_launches.get()
            assert retried.args[retried.args.index("-c:a") + 1] == "copy"
            if cqp_fallback:
                assert retried.args[retried.args.index("-rc_mode") + 1] == "CQP"
            video = relay.subscribe_local()
            retried.stdout.feed_data(_FLV_HEADER)
            send_audio_metadata(retried, 16000)
            retried.tag(_AUDIO, b"\xaf\x00\x14\x08", 0)
            retried.tag(_VIDEO, _AVC_SEQUENCE, 0)
            retried.tag(_VIDEO, _KEYFRAME, 0)
            assert await video.read() is not None
            assert relay._audio_header_failures == 0
    finally:
        await relay.stop()


async def test_aac_passthrough_video_only_does_not_restart(ffmpeg_launches):
    relay = make_relay(aac_passthrough="auto")
    video = relay.subscribe_local()
    try:
        async with asyncio.timeout(2):
            proc = await ffmpeg_launches.get()
            proc.stdout.feed_data(b"FLV\x01\x01" + _FLV_HEADER[5:])
            proc.tag(_VIDEO, _AVC_SEQUENCE, 0)
            proc.tag(_VIDEO, _KEYFRAME, 0)
            assert await video.read() is not None
            assert relay._stream_established
            assert ffmpeg_launches.empty()
            proc.terminate.assert_not_called()
            assert relay._copy_audio
    finally:
        await relay.stop()


@pytest.mark.parametrize("config", [b"\x14\x08", b"\x11\x90", bytes.fromhex("14 08 56 e5 c0"), bytes.fromhex("14 08 56")], ids=["missing-rate", "stereo", "he-aac", "truncated"])
async def test_aac_auto_falls_back_to_transcoding(ffmpeg_launches, config):
    relay = make_relay(aac_passthrough="auto", local_consumers_wanted=lambda: True)
    waiting = relay.subscribe_local(video=False, audio=True)
    try:
        async with asyncio.timeout(2):
            copied = await ffmpeg_launches.get()
            assert copied.args[copied.args.index("-c:a") + 1] == "copy"
            copied.stdout.feed_data(_FLV_HEADER)
            if len(config) > 2:
                send_audio_metadata(copied, 16000)
            copied.tag(_AUDIO, b"\xaf\x00" + config, 0)
            assert await waiting.read() is None
            assert waiting.audio_upgraded
            transcoded = await ffmpeg_launches.get()
            assert transcoded.args[transcoded.args.index("-c:a") + 1] == "aac"
            assert transcoded.args[transcoded.args.index("-ar") + 1] == "48000"
            for proc in (copied, transcoded):
                media = proc.args.index("-allowed_media_types")
                assert proc.args[media + 1] == "video+audio" and media < proc.args.index("-i")
            video = relay.subscribe_local()
            audio = relay.subscribe_local(video=False, audio=True)
            transcoded.stdout.feed_data(_FLV_HEADER)
            transcoded.tag(_VIDEO, _AVC_SEQUENCE, 0)
            transcoded.tag(_AUDIO, b"\xaf\x00\x11\x88", 0)
            assert await audio.read() is not None
            transcoded.tag(_VIDEO, _KEYFRAME, 0)
            assert await video.read() is not None
            transcoded.tag(_AUDIO, b"\xaf\x01\x01", 21)
            assert await audio.read() is not None
            assert relay._gop[-1][1].endswith(aiport_flv.build_extended_trailer(1008, clockrate=48000))
            assert relay._audio_header_failures == 0
    finally:
        await relay.stop()


@pytest.mark.parametrize("late", [False, True])
async def test_substream_probe_renews_deadline_after_copy_timeout(monkeypatch, ffmpeg_launches, late):
    loop = asyncio.get_running_loop()
    start = loop.time()
    elapsed = 0.0
    monkeypatch.setattr(loop, "time", lambda: start + elapsed)
    relay = make_relay(aac_passthrough="off" if late else "auto", audio_header_timeout=15)
    probe = asyncio.create_task(relay.wait_until_ready(timeout=20))
    try:
        await ffmpeg_launches.get()
        await asyncio.sleep(0)
        if late:
            elapsed = 0.1
            relay.set_aac_passthrough("auto")
            await ffmpeg_launches.get()
            await asyncio.sleep(0)
        elapsed = 15.2
        transcoded = await ffmpeg_launches.get()
        await asyncio.sleep(0)
        elapsed = 21.1
        transcoded.stdout.feed_data(_FLV_HEADER)
        transcoded.tag(_VIDEO, _AVC_SEQUENCE, 0)
        transcoded.tag(_VIDEO, _KEYFRAME, 0)
        assert await probe
    finally:
        await relay.stop()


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


@pytest.mark.parametrize(
    ("aac_passthrough", "copy_failure"), [
        ("off", None), ("auto", "timeout"), ("auto", "missing_metadata"),
        ("auto", "stereo"), ("auto", "non_aac"), ("auto", "early_eof"),
    ],
)
async def test_video_only_fallback_retries_audio_while_healthy(
    monkeypatch, ffmpeg_launches, aac_passthrough, copy_failure,
):
    real_sleep = asyncio.sleep

    async def no_wait(_delay: float) -> None:
        await real_sleep(0)

    sleep = AsyncMock(side_effect=no_wait)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    relay = make_relay(
        audio_header_timeout=0.05, audio_retry_cooldown=0, local_consumers_wanted=lambda: True,
        aac_passthrough=aac_passthrough,
    )
    relay.subscribe_local()
    try:
        async with asyncio.timeout(5):
            if copy_failure:
                copy = await ffmpeg_launches.get()
                assert copy.args[copy.args.index("-c:a") + 1] == "copy"
                if copy_failure == "early_eof":
                    copy.stderr.feed_data(b"[flv @ 0x123] Audio codec pcm_s24le not compatible with flv\n")
                    copy.exit(1)
                elif copy_failure != "timeout":
                    copy.stdout.feed_data(_FLV_HEADER)
                    if copy_failure == "stereo":
                        send_audio_metadata(copy, 16000)
                    packet = {
                        "missing_metadata": b"\xaf\x00\x14\x08",
                        "stereo": b"\xaf\x00\x14\x10",
                        "non_aac": b"\x2f\x00",
                    }[copy_failure]
                    copy.tag(_AUDIO, packet, 0)
            for failures in range(1, aiport_flv._LIVE_AUDIO_RETRY_LIMIT + 2):
                with_audio = await ffmpeg_launches.get()
                assert with_audio.args[with_audio.args.index("-c:a") + 1] == "aac"
                # If transcoding also fails, retain the existing video-only retry behavior.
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


def test_config_header_uses_next_recovered_tick_without_consuming_it():
    clock = aiport_flv._AacSampleClock(44100)
    for ts in (0, 23, 46, 70):
        clock.advance(ts)
    assert clock.config_dts(93) == clock.advance(93) == 4096


@pytest.mark.parametrize("initial,desired", [("off", "auto"), ("auto", "off")])
async def test_mode_change_during_spawn(monkeypatch, ffmpeg_launches, initial, desired):
    relay = make_relay(aac_passthrough=initial, local_consumers_wanted=lambda: True)
    launch = asyncio.create_subprocess_exec

    async def switch(*args, **kwargs):
        relay.set_aac_passthrough(desired)
        return await launch(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", switch)
    relay.start()
    try:
        async with asyncio.timeout(2):
            stale = await ffmpeg_launches.get()
            current = await ffmpeg_launches.get()
            stale.terminate.assert_called_once()
            assert current.args[current.args.index("-c:a") + 1] == ("copy" if desired == "auto" else "aac")
    finally:
        await relay.stop()


@pytest.mark.parametrize("fourcc", [False, True])
async def test_copy_failure_resubscribes_before_silent_timeout(ffmpeg_launches, fourcc):
    relay = make_relay(aac_passthrough="auto", audio_header_timeout=0.1, local_consumers_wanted=lambda: True)
    waiting = relay.subscribe_local(video=False, audio=True)
    try:
        async with asyncio.timeout(relay.first_pcm_timeout(0.1)):
            proc = await ffmpeg_launches.get()
            if fourcc:
                proc.stderr.feed_data(b"Invalid codec FourCC write requested.\nAssertion 0 failed\n")
                proc.exit(1)
            assert await waiting.read() is None
            assert waiting.audio_upgraded
            fallback = await ffmpeg_launches.get()
            assert fallback.args[fallback.args.index("-c:a") + 1] == "aac"
    finally:
        await relay.stop()
