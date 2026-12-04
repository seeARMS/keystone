import asyncio
import struct

from keystone.aiport_camera_clock import CameraClock


def _probe_packet(uptime_seconds: int, pts_seconds: int) -> bytes:
    return struct.pack(">IIQQ", 0x01000018, 1, (2_208_988_800 + uptime_seconds) << 32, pts_seconds * 90_000)


async def test_camera_clock_preserves_timing_when_inference_falls_behind():
    clock = CameraClock()
    for uptime, pts, arrival in [(100, 0, 1_005_400), (101, 1, 1_006_200), (102, 2, 1_007_250)]:
        clock.observe(_probe_packet(uptime, pts), arrival)

    stderr = asyncio.StreamReader()
    stderr.feed_data(b"some warning\nkeystone_frame 3 1/1\nkeystone_frame 4 1/1\n")
    stderr.feed_eof()
    assert await clock.read_stderr(stderr) == b"some warning\n"

    assert await clock.frame_timestamp(1_023_000, 50) == (1_008_250, True)
    assert await clock.frame_timestamp(1_041_000, 50) == (1_009_250, True)


async def test_camera_clock_recalibrates_after_reference_goes_backward():
    clock = CameraClock()
    for t in range(12):
        clock.observe(_probe_packet(100 + t, t), 1_005_000 + t * 1000)
    assert clock.samples == 6

    # A reordered packet with an older PTS does not trigger a reset.
    clock.observe(_probe_packet(110, 10), 1_016_500)
    assert clock.resets == 0

    clock.observe(_probe_packet(1, 12), 1_017_000)
    assert clock.resets == 1
    assert clock.samples == 1
    clock.frame_times.put_nowait(11_000)
    assert await clock.frame_timestamp(1_040_000, 0) == (1_016_000, True)
    clock.observe(_probe_packet(2, 13), 1_017_800)
    clock.observe(_probe_packet(3, 14), 1_018_800)
    clock.frame_times.put_nowait(14_000)
    assert await clock.frame_timestamp(1_041_000, 0) == (1_018_800, True)
    clock.frame_times.put_nowait(15_000)
    assert await clock.frame_timestamp(1_042_000, 0) == (1_019_800, True)


async def test_late_read_time_does_not_pin_calibrated_frames():
    clock = CameraClock()
    clock.frame_times.put_nowait(0)
    assert await clock.frame_timestamp(1_040_000, 0) == (1_040_000, False)

    for pts in range(3):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    clock.frame_times.put_nowait(3_000)
    assert await clock.frame_timestamp(1_041_000, 0) == (1_008_000, True)


async def test_camera_clock_falls_back_when_packet_pts_rewinds():
    clock = CameraClock()
    for pts in range(12):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    assert clock.calibrated

    clock.frame_times.put_nowait(11_000)
    for pts in range(3):
        clock.observe(_probe_packet(1 + pts, pts), 1_017_000 + pts * 1000)
    assert not clock.calibrated
    assert await clock.frame_timestamp(1_040_000, 0) == (1_040_000, False)
    assert await clock.frame_timestamp(1_041_000, 0) == (1_041_000, False)
