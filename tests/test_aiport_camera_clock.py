import asyncio
import struct
import zlib

import pytest

from keystone.aiport_camera_clock import NTP_UNIX_SECONDS, CameraClock


def _reference(clock, ticks, us, *, duplicate=False, offset=0, output="both"):
    """Feed both FFmpeg outputs, or just one to test pipe ordering."""
    if output != "mp4":
        crc = zlib.adler32(struct.pack("=qi4x", us, 24), 0)
        sr = "RTCP Sender Report, 32, 0x1234," if duplicate else ""
        clock.read_packet(f"0, 0, {ticks}, 3003, 100, 0, {sr} Producer Reference Time, 16, {crc:#x}".encode(), offset)
    if output != "framecrc":
        ntp = ((us // 1000 + NTP_UNIX_SECONDS * 1000) << 32) // 1000
        clock.observe(struct.pack(">IIQQ", 0x1000018, 1, ntp, ticks), 0)


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("duplicate", [0, 3003])
@pytest.mark.parametrize("reference", [1_700_000_000_000, 123_000, None])
async def test_utc_origin(monkeypatch, exact, duplicate, reference):
    arrival = 1_700_000_000_500
    monkeypatch.setattr("time.time_ns", lambda: arrival * 1_000_000)
    clock = CameraClock(utc=True, exact_frame_matching=exact)
    args = clock.probe_output_args(7)
    clock.configure_timing(args, direct=True)
    assert args.count("framecrc") == 1 and "side_data=select=prft" in args
    clock.read_packet(b"#tb 0: 1/90000")
    clock.read_packet(b"0, 0, 0, 3003, 100, 0xabc")
    if reference is not None:
        for tick in (3003, 6006):
            us = reference * 1000 + (6006 if duplicate else tick) * 100 // 9
            _reference(clock, tick, us, duplicate=duplicate)
    assert clock.calibrated == (reference == 1_700_000_000_000)
    expected = reference if reference and reference > 123_000 else arrival
    clock.frame_times.put_nowait(200)
    result = await clock.frame_timestamp(arrival + 9999, 0)
    if expected == arrival:
        assert result == (arrival + (200 if exact else 9999), None)
        clock.observe(_probe_packet(arrival // 1000, 0), 0)
        assert not clock.using_utc
    else:
        assert result == (expected + 200, clock.epoch)
        assert clock._calibration_for_pts(200) is None
        assert clock.origin_mono_ms is None
    await clock.align_flv(233)
    assert clock.wall_ms(433) == expected + 200


@pytest.mark.parametrize("boxes_first", [False, True])
@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("ahead_us", [250_000, 250_001, 400_000])
async def test_utc_trust_until_reconnect(monkeypatch, boxes_first, duplicate, ahead_us):
    now = 1_700_000_000_000_000
    monkeypatch.setattr("time.time_ns", lambda: now * 1000)

    def feed(ahead):
        nonlocal now
        for boxes in (boxes_first, not boxes_first):
            for ms in (40, 80):
                now = start + (ms + (500 if boxes and not boxes_first else 0)) * 1000
                us = start + ((80 if duplicate else ms) + 100) * 1000 + ahead
                _reference(clock, ms * 90, us, duplicate=duplicate, offset=100, output="mp4" if boxes else "framecrc")

    for ahead in (ahead_us, -500_000):
        start = now
        clock = CameraClock(utc=True, exact_frame_matching=True)
        clock.read_packet(b"#tb 0: 1/90000")
        clock.read_packet(b"0, 0, 0, 3600, 100, 0", 100)
        feed(ahead)
        await clock.align_flv(233)
        expected = start // 1000 + 100 + (ahead // 1000 if ahead <= 250_000 else 0)
        feed(-500_000 if ahead > 250_000 else 400_000)
        assert clock.using_utc == (ahead <= 250_000)
        clock.frame_times.put_nowait(433)
        wall, _ = await clock.frame_timestamp(expected + 2200, 0)
        assert wall == clock.wall_ms(433) == expected + 200


def _probe_packet(uptime_seconds: int, pts_seconds: int) -> bytes:
    return struct.pack(">IIQQ", 0x01000018, 1, (2_208_988_800 + uptime_seconds) << 32, pts_seconds * 90_000)


@pytest.mark.parametrize("utc", [False, True])
async def test_camera_clock_preserves_timing_when_inference_falls_behind(utc):
    clock = CameraClock(utc=utc)
    if utc:
        clock.configure_timing(clock.probe_output_args(7), direct=True)
        clock.read_packet(b"#tb 0: 1/90000")
        clock.read_packet(b"0, 0, 0, 3003, 100, 0xabc")
    for uptime, pts, arrival in [(100, 0, 1_005_400), (101, 1, 1_006_200), (102, 2, 1_007_250)]:
        clock.observe(_probe_packet(uptime, pts), arrival)

    stderr = asyncio.StreamReader()
    stderr.feed_data(b"some warning\nkeystone_frame 3 1/1\nkeystone_frame 4 1/1\n")
    stderr.feed_eof()
    assert await clock.read_stderr(stderr) == b"some warning\n"

    wall_ms, epoch = await clock.frame_timestamp(1_023_000, 1_022_950)
    assert wall_ms == 1_008_250
    assert epoch is not None
    assert await clock.frame_timestamp(1_041_000, 1_040_950) == (1_009_250, epoch)


async def test_camera_clock_recalibrates_after_reference_goes_backward():
    clock = CameraClock()
    for t in range(12):
        clock.observe(_probe_packet(100 + t, t), 1_005_000 + t * 1000)
    assert clock.samples == 12

    # A reordered packet with an older PTS does not trigger a reset.
    clock.observe(_probe_packet(110, 10), 1_016_500)
    assert clock.resets == 0

    clock.observe(_probe_packet(1, 12), 1_037_000)
    assert clock.resets == 1
    assert clock.samples == 1
    assert clock._calibration_for_pts(12_000) is None
    clock.observe(_probe_packet(2, 13), 1_037_800)
    clock.observe(_probe_packet(3, 14), 1_038_800)

    # A second reset can be observed before any queued JPEG has been analyzed.
    for pts in range(15, 18):
        clock.observe(_probe_packet(pts - 14, pts), 1_040_000 + (pts - 15) * 1000)
    assert clock.resets == 2
    for pts_ms in (11_000, 14_000, 15_000, 16_000):
        clock.frame_times.put_nowait(pts_ms)
    first = await clock.frame_timestamp(1_050_000, 1_050_000)
    second = await clock.frame_timestamp(1_051_000, 1_051_000)
    third = await clock.frame_timestamp(1_052_000, 1_052_000)
    assert [first[0], second[0], third[0]] == [1_016_000, 1_038_800, 1_040_000]
    assert None not in (first[1], second[1], third[1])
    assert len({first[1], second[1], third[1]}) == 3
    assert await clock.frame_timestamp(1_053_000, 1_053_000) == (1_041_000, third[1])


async def test_late_read_time_does_not_pin_calibrated_frames():
    clock = CameraClock()
    clock.frame_times.put_nowait(0)
    assert await clock.frame_timestamp(1_040_000, 1_040_000) == (1_040_000, None)

    for pts in range(3):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    clock.frame_times.put_nowait(3_000)
    wall_ms, epoch = await clock.frame_timestamp(1_041_000, 1_041_000)
    assert wall_ms == 1_008_000
    assert epoch is not None


async def test_camera_clock_falls_back_when_packet_pts_rewinds():
    clock = CameraClock()
    for pts in range(12):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    assert clock.calibrated

    clock.frame_times.put_nowait(11_000)
    for pts in range(3):
        clock.observe(_probe_packet(1 + pts, pts), 1_017_000 + pts * 1000)
    assert not clock.calibrated
    assert await clock.frame_timestamp(1_040_000, 1_040_000) == (1_040_000, None)
    assert await clock.frame_timestamp(1_041_000, 1_041_000) == (1_041_000, None)


def test_rolling_clock_origin_follows_drift_without_stepping():
    clock = CameraClock()
    for pts in range(4):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    assert clock.origin_mono_ms == 905_000

    for pts in range(4, 181):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_500 + pts * 1000)
    assert clock.origin_mono_ms == 905_000

    # Once the original minimum expires, a 500 ms change is slewed at 1 ms/s.
    clock.observe(_probe_packet(281, 181), 1_186_500)
    clock.observe(_probe_packet(282, 182), 1_187_500)
    clock.observe(_probe_packet(283, 183), 1_188_500)
    assert clock.origin_mono_ms == 905_001
    clock.observe(_probe_packet(284, 184), 1_188_980)
    assert clock.origin_mono_ms == 905_000


async def test_probe_drains_after_malformed_box():
    clock = CameraClock()
    stream = asyncio.StreamReader()
    stream.feed_data(struct.pack(">I4s", 4, b"mdat"))
    stream.feed_data(b"bytes following invalid box")
    stream.feed_eof()
    await clock.read_probe(stream, "GATE")
    assert clock.failed
    assert stream.at_eof()


async def test_camera_clock_propagates_material_wall_clock_correction():
    clock = CameraClock()
    for pts in range(3):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    for pts_ms in (3_000, 4_000, 5_000, 6_000):
        clock.frame_times.put_nowait(pts_ms)

    wall_ms, epoch = await clock.frame_timestamp(1_050_000, 1_020_000)
    assert wall_ms == 1_038_000
    assert await clock.frame_timestamp(1_050_000, 1_020_005) == (1_038_995, epoch)

    corrected_ms, corrected_epoch = await clock.frame_timestamp(1_020_000, 1_020_000)
    assert corrected_ms == 1_010_000
    assert corrected_epoch is not epoch
    assert await clock.frame_timestamp(1_021_000, 1_021_000) == (1_011_000, corrected_epoch)

    clock.frame_times.put_nowait(7_000)
    wall_ms, forward_epoch = await clock.frame_timestamp(1_052_000, 1_022_000)
    assert wall_ms == 1_042_000
    assert forward_epoch is not corrected_epoch


async def test_camera_clock_discards_large_dropped_burst_without_overflow():
    clock = CameraClock()
    for pts in range(3):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)

    stderr = asyncio.StreamReader()
    reader = asyncio.create_task(clock.read_stderr(stderr))
    try:
        # Frame 1 analyzed normally.
        stderr.feed_data(b"keystone_frame 10 1/1\n")
        clock.retain_frame(1)
        wall_ms, epoch = await clock.frame_timestamp(1_020_000, 1_020_000)
        assert wall_ms == 1_015_000 and epoch is not None

        # Simulate 80 (> MAX_PENDING_FRAMES = 64) frames dropped while inference is busy.
        for frame_index in range(2, 83):
            if frame_index > 2:
                clock.discard_before(frame_index)
            stderr.feed_data(f"keystone_frame {9 + frame_index} 1/1\n".encode())
            await asyncio.sleep(0)

        assert not clock.failed
        assert clock.frame_times.qsize() <= 2
        clock.retain_frame(82)
        wall_ms, next_epoch = await clock.frame_timestamp(1_110_000, 1_110_000)
        assert wall_ms == 1_096_000 and next_epoch is epoch
        assert clock.frame_times.empty() and not clock.failed

        # Also cover stdout running ahead of stderr for >64 dropped frames.
        clock.discard_before(160)
        stderr.feed_data(b"".join(f"keystone_frame {9 + idx} 1/1\n".encode() for idx in range(83, 161)))
        stderr.feed_eof()
        await reader
        assert not clock.failed
        clock.retain_frame(160)
        wall_ms, final_epoch = await clock.frame_timestamp(1_190_000, 1_190_000)
        assert wall_ms == 1_174_000 and final_epoch is epoch
        assert clock.frame_times.empty() and not clock.failed
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)


async def test_half_millisecond_rounds_up_and_missing_picture_stops_pairing():
    clock = CameraClock(exact_frame_matching=True)
    stream = asyncio.StreamReader()
    stream.feed_data(b"keystone_frame 0 945 1/90000\nkeystone_frame 2 3105 1/90000\n")
    stream.feed_eof()
    await clock.read_stderr(stream)
    assert clock.frame_times.get_nowait() == 11
    assert clock.failed and clock.frame_times.empty()


async def test_exact_picture_uses_uncalibrated_origin_without_claiming_sync(monkeypatch):
    monkeypatch.setattr("time.time_ns", lambda: 1_000_000_000)
    clock = CameraClock(exact_frame_matching=True)
    clock.configure_timing([], direct=True, offset_ms=25)
    stream = asyncio.StreamReader()
    stream.feed_data(b"#tb 0: 1/90000\n0, 0, 9000, 3000, 1, 0xabc\nkeystone_frame 0 36000 1/90000\n")
    stream.feed_eof()
    await clock.read_stderr(stream)
    assert await clock.frame_timestamp(9000, 8000) == (1325, None)
    assert not clock.calibrated


async def test_truncated_framecrc_drains_stderr():
    clock = CameraClock(exact_frame_matching=True)
    clock.configure_timing([], direct=True)
    stream = asyncio.StreamReader()
    stream.feed_data(b"#tb 0: 1/90000\n0, 22\nwarning after truncated row\n")
    stream.feed_eof()
    assert b"warning after" in await clock.read_stderr(stream)
    assert clock.failed and clock.origin_ms is None


async def test_exact_clock_stays_on_recording_after_relative_calibration():
    clock = CameraClock(exact_frame_matching=True)
    clock.origin_ms, clock.mono_origin_ms = 1_005_400, 1_005_300
    clock.flv_offset_ms = 0
    for t in range(3):
        clock.observe(_probe_packet(100 + t, t), 1_005_000 + t * 1000)
    assert clock.calibrated
    for step in (0, 2000, -2000):
        clock.frame_times.put_nowait(3000)
        wall, _ = await clock.frame_timestamp(1_020_000 + step, 1_019_900)
        assert wall == clock.wall_ms(3000) == 1_008_400


@pytest.mark.parametrize("leads,accepted", [
    ([218, 258], False), ([258, 218], False), ([218, 220, 230, 258], False),
    ([218, 250, 240], True),
])
@pytest.mark.parametrize("exact", [False, True])
async def test_utc_checks_all_startup_receipts_then_freezes(monkeypatch, leads, accepted, exact):
    start = 1_700_000_000_000
    now = start - 218
    monkeypatch.setattr("time.time_ns", lambda: now * 1_000_000)
    clock = CameraClock(utc=True, exact_frame_matching=exact)
    clock.read_packet(b"#tb 0: 1/90000")

    for i, lead in enumerate(leads):
        now = start + i * 100 - lead
        _reference(clock, i * 9000, (start + i * 100) * 1000)
    await clock.align_flv(0)
    assert clock.using_utc is accepted
    origin = clock.origin_ms, clock.mono_origin_ms
    now = start + 1000 - (400 if accepted else 0)
    _reference(clock, 90_000, (start + 1000) * 1000)
    assert (clock.origin_ms, clock.mono_origin_ms) == origin
    assert clock.using_utc is accepted
    if accepted:
        for step in (2000, -2000):
            clock.frame_times.put_nowait(1000)
            wall, _ = await clock.frame_timestamp(start + 5000 + step, 5000)
            assert wall == start + 1000


async def test_utc_does_not_extend_calibration_for_slow_audio(monkeypatch):
    start = 1_700_000_000_000
    monkeypatch.setattr("time.time_ns", lambda: start * 1_000_000)
    clock = CameraClock(utc=True)
    clock._utc_deadline = 0
    clock.read_packet(b"#tb 0: 1/90000")
    for ms in (0, 40):
        _reference(clock, ms * 90, (start + ms) * 1000)
    await clock.wait_origin(timeout=60)
    assert not clock.using_utc and clock.origin_ms == start
