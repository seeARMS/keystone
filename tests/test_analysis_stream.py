"""Independent analysis selection, timing and sampling."""

import asyncio
import contextlib
import io
import shutil
import subprocess
import time
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from PIL import Image

from keystone.aiport import (
    AiPortService,
    PairedCameraState,
    _AnalysisFrameIdentity,
    _recording_frame_clocks,
    analyzer_video_filter,
    build_analyzer_ffmpeg_args,
    iter_jpeg_frames,
)
from keystone.aiport_camera_clock import CameraClock
from keystone.aiport_flv import FlvStreamRelay
from keystone.config import load_config
from keystone.onvif_substream import (
    OnvifProfile,
    OnvifSubstream,
    _parse_profiles,
    discover_onvif_substream,
    select_analysis_profiles,
)


def test_profile_selection_checks_source_crop_rotation_and_codec():
    main = OnvifProfile("main", "H264", 2560, 1440, 25, 4096, "source", (0, 0, 2560, 1440))
    sub = replace(main, token="sub", width=640, height=360, fps=5)
    other = replace(sub, token="other", source_token="other")
    crop = replace(sub, token="crop", bounds=(100, 0, 2460, 1440))
    rotated = replace(sub, token="rotated", rotation=("ON", "90"))
    unknown = replace(sub, token="unknown", bounds=None)
    hevc = replace(sub, token="hevc", encoding="H265")
    profiles = [main, sub, other, crop, rotated, unknown, hevc]
    assert select_analysis_profiles(profiles, main, "substream") == [sub]
    assert select_analysis_profiles(profiles, main, "profile:main") == [main]
    for token in ("other", "crop", "rotated", "unknown", "hevc", "missing"):
        assert select_analysis_profiles(profiles, main, token) == []
    assert select_analysis_profiles(profiles, replace(main, bounds=None), "sub") == []
    assert select_analysis_profiles(profiles, replace(main, source_token=""), "sub") == []
    assert select_analysis_profiles([replace(sub, token="follow")], main, "profile:follow")


def test_profile_parser_reads_source_configuration_bounds():
    xml = """<Profiles token="p"><VideoSourceConfiguration token="config">
      <SourceToken>source</SourceToken><Bounds x="0" y="2" width="2560" height="1440"/>
      <Extension><Rotate><Mode>ON</Mode><Degree>90</Degree></Rotate></Extension>
      </VideoSourceConfiguration><VideoEncoderConfiguration><Encoding>H264</Encoding>
      <Resolution><Width>640</Width><Height>360</Height></Resolution>
      </VideoEncoderConfiguration></Profiles>"""
    (profile,) = _parse_profiles(xml)
    assert profile.source_token == "source"
    assert profile.bounds == (0, 2, 2560, 1440)
    assert profile.rotation == ("ON", "90")

    (unverified,) = _parse_profiles(xml.replace("<SourceToken>source</SourceToken>", ""))
    assert unverified.source_token == "config" and not unverified.source_verified
    assert select_analysis_profiles([unverified], unverified, "profile:p") == []


async def test_discovery_verifies_paired_uri_and_bounds():
    profiles = {
        "main": ("source1", (0, 0, 2560, 1440), 2560, 1440),
        "sub": ("source1", (0, 0, 2560, 1440), 640, 360),
        "crop": ("source1", (100, 0, 2460, 1440), 640, 360),
        "other": ("source2", (0, 0, 2560, 1440), 640, 360),
    }

    async def device(request):
        return web.Response(text=(
            "<GetServicesResponse><Service><Namespace>http://www.onvif.org/ver10/media/wsdl</Namespace>"
            f"<XAddr>http://127.0.0.1:{request.url.port}/media</XAddr></Service></GetServicesResponse>"
        ))

    async def media(request):
        body = await request.text()
        if "GetProfiles" in body:
            items = []
            for token, (source, bounds, width, height) in profiles.items():
                x, y, bw, bh = bounds
                items.append(
                    f'<Profiles token="{token}"><VideoSourceConfiguration token="cfg">'
                    f'<SourceToken>{source}</SourceToken><Bounds x="{x}" y="{y}" width="{bw}" height="{bh}"/>'
                    f'</VideoSourceConfiguration><VideoEncoderConfiguration><Encoding>H264</Encoding>'
                    f'<Resolution><Width>{width}</Width><Height>{height}</Height></Resolution>'
                    '</VideoEncoderConfiguration></Profiles>'
                )
            return web.Response(text="<GetProfilesResponse>" + "".join(items) + "</GetProfilesResponse>")
        for token in profiles:
            if f">{token}<" in body:
                return web.Response(text=f"<GetStreamUriResponse><Uri>rtsp://127.0.0.1/{token}</Uri></GetStreamUriResponse>")
        return web.Response(status=400)

    app = web.Application()
    app.router.add_post("/onvif/device_service", device)
    app.router.add_post("/media", media)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async def discover(selection, path="main", diagnostics=None):
            return await discover_onvif_substream(
                f"rtsp://127.0.0.1/{path}", ports=(port,), analysis_stream=selection,
                diagnostics=diagnostics,
            )

        assert (await discover("substream")).profile_token == "sub"
        assert (await discover("profile:main")).profile_token == "main"
        assert await discover("crop") is None
        assert await discover("other") is None
        assert await discover("sub", "unknown") is None
        for selection, path, reason in (
            ("crop", "main", "crop mismatch"),
            ("other", "main", "video source mismatch"),
            ("missing", "main", "profile not found"),
            ("sub", "unknown", "paired profile not uniquely determined"),
        ):
            diagnostics = []
            assert await discover(selection, path, diagnostics) is None
            assert diagnostics == [reason]
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("value", ["substream", "profile:follow", "Profile_2"])
def test_camera_config_round_trip(tmp_path, value):
    path = tmp_path / "config.yaml"
    path.write_text(f'cameras:\n  "test-camera":\n    analysis_stream: "{value}"\n    analysis_fallback: main\n')
    cfg = load_config(path)
    camera = cfg.cameras["test-camera"]
    assert camera.analysis_stream == value and camera.analysis_fallback == "main"


@pytest.mark.parametrize("field,value", [("analysis_stream", '""'), ("analysis_fallback", "automatic")])
def test_invalid_camera_config(tmp_path, field, value):
    path = tmp_path / "config.yaml"
    path.write_text(f'cameras:\n  "test-camera":\n    {field}: {value}\n')
    with pytest.raises(ValueError, match=field):
        load_config(path)


def make_relay(url):
    return SimpleNamespace(
        rtsp_url=url, stream_established=True, observed_video_fps=5.0, restarts=0,
        fresh_video_clocks=lambda: (100_000, 42_000),
        stopped=False, avc_incompatible=False, unavailable=False,
        video_dimensions=(640, 360), hold_probe=contextlib.nullcontext,
        wait_until_ready=AsyncMock(return_value=True), stop=AsyncMock(),
    )


@pytest.mark.parametrize("fallback", ["retry", "main"])
async def test_missing_profile_respects_fallback(monkeypatch, fallback):
    svc = AiPortService.__new__(AiPortService)
    svc._stopping = False
    svc._ensure_analyzer = Mock()
    main = make_relay("rtsp://192.0.2.1/main")
    cam = PairedCameraState("CAM", main.rtsp_url, relay=main, analysis_stream="missing", analysis_fallback=fallback)
    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", AsyncMock(return_value=None))
    task = asyncio.create_task(svc._manage_analysis_stream(cam))
    try:
        async with asyncio.timeout(2):
            while cam.analysis_reason is None:
                await asyncio.sleep(0.01)
        assert cam.analysis_relay is (main if fallback == "main" else None)
        assert cam.analysis_active == ("main" if fallback == "main" else None)
        main.stop.assert_not_awaited()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_analysis_reuses_substream_without_stopping_it(monkeypatch):
    svc = AiPortService.__new__(AiPortService)
    svc._stopping = False
    svc._ensure_analyzer = Mock()
    main = make_relay("rtsp://192.0.2.1/main")
    sub = make_relay("rtsp://192.0.2.1/sub")
    cam = PairedCameraState("CAM", main.rtsp_url, relay=main, analysis_stream="substream",
                            substream_url=sub.rtsp_url, substream_ready=True, substream_relay=sub)
    svc._cameras_lock = asyncio.Lock()
    svc._cameras = {cam.device_id: cam}
    selected = OnvifSubstream(sub.rtsp_url, "sub", 640, 360, 5, 512)
    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", AsyncMock(return_value=selected))
    svc._ensure_substream_relay = AsyncMock(return_value=sub)
    svc._create_substream_relay = Mock()
    task = asyncio.create_task(svc._manage_analysis_stream(cam))
    try:
        async with asyncio.timeout(2):
            while cam.analysis_active != "profile":
                await asyncio.sleep(0.01)
        assert cam.analysis_relay is sub and cam.analysis_profile == "sub"
        svc._create_substream_relay.assert_not_called()
        sub.stop.assert_not_awaited()
        main.stop.assert_not_awaited()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_rejects_observed_resolution_mismatch(monkeypatch):
    svc = AiPortService.__new__(AiPortService)
    svc._stopping = False
    svc._ensure_analyzer = Mock()
    main = make_relay("rtsp://192.0.2.1/main")
    sub = make_relay("rtsp://192.0.2.1/sub")
    cam = PairedCameraState("CAM", main.rtsp_url, relay=main, analysis_stream="substream")
    svc._cameras_lock = asyncio.Lock()
    svc._cameras = {cam.device_id: cam}
    selected = OnvifSubstream(sub.rtsp_url, "sub", 1280, 720, 5, 512)
    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", AsyncMock(return_value=selected))
    svc._create_substream_relay = Mock(return_value=sub)
    task = asyncio.create_task(svc._manage_analysis_stream(cam))
    try:
        async with asyncio.timeout(2):
            while cam.analysis_reason is None:
                await asyncio.sleep(0.01)
        assert cam.analysis_relay is None and cam.analysis_active is None
        sub.stop.assert_awaited_once()
        main.stop.assert_not_awaited()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_matching_pts_after_dropped_frames():
    clock = CameraClock()
    for pts in (10000, 10400, 11200):
        clock.frame_times.put_nowait(pts)
    clock.discard_before(2)
    assert await clock.take_frame_pts(2) == 10400
    assert await clock.take_frame_pts(3) == 11200


def test_recording_clock_mapping_uses_each_wall_anchor():
    assert _recording_frame_clocks(100_000, 42_000, 99_750) == (99_750, 41_750)
    assert _recording_frame_clocks(101_000, 500, 100_800) == (100_800, 300)
    assert _recording_frame_clocks(101_000, 500, 100_000) is None
    assert _recording_frame_clocks(101_000, 500, 102_000) == (101_000, 500)
    assert _recording_frame_clocks(101_000, 500, 90_000) is None
    assert _recording_frame_clocks(101_000, 500, None) is None


@pytest.mark.parametrize(("wall", "expected"), [
    (100_000, (100_000, 42_000)),
    (99_900, (99_900, 41_900)),
    (99_500, (99_500, 41_500)),
    (90_000, (90_000, 32_000)),
    (89_999, None),
    (100_100, (100_000, 42_000)),
    (101_000, (100_000, 42_000)),
    (101_001, None),
    (103_000, None),
    (None, None),
])
def test_recording_clock_mapping_bounds(wall, expected):
    assert _recording_frame_clocks(100_000, 42_000, wall) == expected


def test_recording_clock_reset_and_queue_delay_are_not_counted_twice():
    assert _recording_frame_clocks(100_000, 20, 99_900) is None
    assert _recording_frame_clocks(100_000, 42_000, 99_750) == (99_750, 41_750)
    source_lag = 100_000 - 99_750
    queue_wait = 125
    assert source_lag + queue_wait == 375


@pytest.mark.parametrize("interval", [200, 1000, 2000, 4000])
def test_observed_fps_supports_slow_streams_and_expires(monkeypatch, interval):
    from keystone import aiport_flv

    now = [100.0]
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(monotonic=lambda: now[0]))
    relay = FlvStreamRelay(ffmpeg_path="ffmpeg", device_id="CAM", rtsp_url="rtsp://192.0.2.1/main")
    relay._stream_established = True
    for n in range(6):
        now[0] = 100 + n * interval / 1000
        relay._record_video_timestamp(7000 + n * interval, now[0])
    assert relay.observed_video_fps == pytest.approx(1000 / interval)
    now[0] += max(3, 3 * interval / 1000) + 0.01
    assert relay.observed_video_fps is None
    relay._record_video_timestamp(1, now[0])
    assert relay.observed_video_fps is None
    assert list(relay._video_timestamps) == [1]


def test_video_timestamp_duplicates_and_discontinuities():
    relay = FlvStreamRelay(ffmpeg_path="ffmpeg", device_id="CAM", rtsp_url="rtsp://192.0.2.1/main")
    relay._record_video_timestamp(5000, 100)
    relay._record_video_timestamp(5000, 100.1)
    assert list(relay._video_timestamps) == [5000]
    relay._record_video_timestamp(20_000, 100.2)
    assert list(relay._video_timestamps) == [20_000]
    relay._record_video_timestamp(100, 100.3)
    assert list(relay._video_timestamps) == [100]


def jpeg(width, height):
    out = io.BytesIO()
    Image.new("RGB", (width, height), "red").save(out, format="JPEG")
    return out.getvalue()


@pytest.mark.parametrize("analysis_size,recording_available", [((640, 360), True), ((640, 360), False), ((1280, 720), True)])
async def test_max_snapshot_uses_recording_when_needed(analysis_size, recording_available):
    svc = AiPortService.__new__(AiPortService)
    main = make_relay("rtsp://192.0.2.1/main")
    main.video_dimensions = (1280, 720) if recording_available else None
    live = jpeg(*analysis_size)
    cam = PairedCameraState("CAM", main.rtsp_url, relay=main, analysis_stream="substream",
                            latest_frame=live, latest_frame_at=time.monotonic())
    main._stream_established = True
    main.fresh_video_clocks = lambda: (100_000, 42_000)
    source = make_relay("rtsp://192.0.2.1/sub")
    source._stream_established = True
    source.video_dimensions = cam.analysis_dimensions = analysis_size
    cam.analysis_relay = source
    cam.latest_frame_identity = _AnalysisFrameIdentity.capture(cam, analysis_size)
    svc._source_snapshot = AsyncMock(return_value=b"recording" if recording_available else None)
    result = await svc._max_snapshot(cam)
    if analysis_size == (1280, 720):
        assert result == live
        svc._source_snapshot.assert_not_awaited()
    else:
        assert result == (b"recording" if recording_available else live)
        svc._source_snapshot.assert_awaited_once_with(cam)


def test_status_clears_observations_when_source_stops():
    svc = AiPortService.__new__(AiPortService)
    relay = make_relay("rtsp://192.0.2.1/sub")
    cam = PairedCameraState("CAM", "rtsp://192.0.2.1/main", analysis_stream="substream",
                            analysis_relay=relay, analysis_active="profile", analysis_profile="sub",
                            analysis_fps=1, latest_frame_at=time.monotonic())
    status = svc._analysis_stream_status(cam)
    assert status["inputResolution"] == {"width": 640, "height": 360}
    assert status["sourceFps"] == 5 and status["activeProfile"] == "sub"
    relay.stream_established = False
    status = svc._analysis_stream_status(cam)
    assert not status["available"] and status["inputResolution"] is None
    assert status["sourceFps"] is None and status["activeProfile"] is None


def test_follow_status_handles_direct_rtsp_after_avc_rejection():
    svc = AiPortService.__new__(AiPortService)
    relay = make_relay("rtsp://192.0.2.1/main")
    relay.stream_established = False
    relay.avc_incompatible = True
    cam = PairedCameraState(
        "CAM", relay.rtsp_url, relay=relay, analysis_fps=1, latest_frame_at=time.monotonic(),
    )
    status = svc._analysis_stream_status(cam)
    assert status["available"] and status["activeSource"] == "follow"
    assert status["inputResolution"] is None and status["inputCodec"] is None
    assert status["sourceFps"] is None and status["effectiveFps"] == 1
    relay.avc_incompatible = False
    assert not svc._analysis_stream_status(cam)["available"]


async def test_independent_reports_unavailable_recording_clock():
    svc = AiPortService.__new__(AiPortService)
    svc._stopping = False
    relay = make_relay("rtsp://192.0.2.1/main")
    relay.stream_established = False
    relay.avc_incompatible = True
    cam = PairedCameraState("CAM", relay.rtsp_url, relay=relay, analysis_stream="substream")
    task = asyncio.create_task(svc._manage_analysis_stream(cam))
    try:
        async with asyncio.timeout(2):
            while cam.analysis_reason is None:
                await asyncio.sleep(0.01)
        assert cam.analysis_reason == "recording relay cannot provide an H.264 clock"
        assert cam.analysis_relay is None
        relay.stop.assert_not_awaited()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
@pytest.mark.parametrize("source,target", [(1, 1), (1, 2), (2, 5), (5, 1), (5, 2), (5, 5), (15, 1), (20, 1), (25, 1), (25, 5), (2.5, 5)])
def test_real_sampling_never_duplicates(source, target):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
           f"testsrc=size=96x64:rate={source}:duration=2", "-vf",
           analyzer_video_filter(min(source, target), 96, nonduplicating=True),
           "-fps_mode", "passthrough", "-threads", "1", "-f", "framemd5", "-"]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    hashes = [line.rsplit(",", 1)[-1].strip() for line in result.stdout.splitlines() if not line.startswith("#")]
    assert hashes and len(hashes) == len(set(hashes))
    assert len(hashes) <= round(2 * min(source, target)) + 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_real_flv_sampling_preserves_nonzero_pts():
    encoded = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
         "testsrc2=size=96x64:rate=2.5:duration=2", "-c:v", "libx264", "-threads", "1",
         "-output_ts_offset", "10", "-f", "flv", "-"],
        check=True, capture_output=True,
    ).stdout
    args = build_analyzer_ffmpeg_args(
        ffmpeg_path="ffmpeg", stream_url="pipe:0", detect_fps=5, analyze_max_width=96,
        stdin_flv=True, nonduplicating=True,
    )
    result = subprocess.run(CameraClock.frame_stats_args(args), input=encoded, check=True, capture_output=True)
    frames = list(iter_jpeg_frames(bytearray(result.stdout)))
    pts = [line.split()[1:] for line in result.stderr.decode().splitlines() if line.startswith("keystone_frame ")]
    times = [float(int(ticks) * Fraction(base)) for ticks, base in pts]
    assert len(frames) == len(times) == 5
    assert times[0] >= 10 and times == sorted(set(times))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_real_encoded_sampling_with_irregular_frames(tmp_path, codec):
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], check=True, capture_output=True, text=True)
    if codec not in encoders.stdout:
        pytest.skip(f"FFmpeg lacks {codec}")
    path = tmp_path / "sample.mp4"
    extra = ["-x265-params", "pools=1:frame-threads=1:log-level=error"] if codec == "libx265" else []
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
        "testsrc2=size=96x64:rate=15:duration=2", "-vf", "select='not(mod(n,3))+not(mod(n,7))'",
        "-fps_mode", "passthrough", "-c:v", codec, "-threads", "1", *extra, str(path),
    ], check=True, capture_output=True)
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", str(path),
        "-vf", analyzer_video_filter(5, 96, nonduplicating=True), "-fps_mode", "passthrough",
        "-threads", "1", "-f", "framemd5", "-",
    ], check=True, capture_output=True, text=True)
    hashes = [line.rsplit(",", 1)[-1].strip() for line in result.stdout.splitlines() if not line.startswith("#")]
    assert 0 < len(hashes) <= 10 and len(hashes) == len(set(hashes))


@pytest.mark.parametrize(
    "size,hardware,expected",
    [
        ((640, 360), False, "2"),
        ((1280, 350), False, "2"),
        ((2560, 1440), False, "4"),
        ((5120, 1400), False, "4"),
        ((None, None), False, "4"),
        ((None, None), True, "2"),
        ((2560, 1440), True, "2"),
    ],
)
def test_analyzer_decoder_threads_use_input_dimensions(size, hardware, expected):
    args = build_analyzer_ffmpeg_args(
        ffmpeg_path="ffmpeg", stream_url="pipe:0", stdin_flv=True, detect_fps=1,
        analyze_max_width=640, stream_width=size[0], stream_height=size[1],
        vaapi_device="/dev/dri/renderD128" if hardware else None,
    )
    assert args[args.index("-threads") + 1] == expected


def test_analysis_profile_rejection_reasons():
    from keystone.onvif_substream import _analysis_profile_rejection

    main = OnvifProfile("main", "H264", 2560, 1440, 25, 4096, "source", (0, 0, 2560, 1440))
    sub = replace(main, token="sub", width=640, height=360)
    assert _analysis_profile_rejection(sub, main) is None
    assert _analysis_profile_rejection(replace(sub, source_verified=False), main) == "video source unverified"
    assert _analysis_profile_rejection(replace(sub, source_token="other"), main) == "video source mismatch"
    assert _analysis_profile_rejection(replace(sub, bounds=None), main) == "missing bounds"
    assert _analysis_profile_rejection(replace(sub, bounds=(1, 0, 2559, 1440)), main) == "crop mismatch"
    assert _analysis_profile_rejection(replace(sub, rotation=("ON", "90")), main) == "rotation mismatch"
    assert _analysis_profile_rejection(replace(sub, encoding="H265"), main) == "unsupported encoding"


def test_stream_target_does_not_merge_channel_aliases():
    from keystone.onvif_substream import _same_stream_target

    base = "rtsp://192.0.2.1/"
    assert _same_stream_target(base + "stream1", base + "stream1")
    assert not _same_stream_target(base + "stream1", base + "stream1&channel=1")
    assert not _same_stream_target(base + "stream1&channel=1", base + "stream1&channel=2")
