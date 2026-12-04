"""Opt-in experiment for timing native Protect camera detections."""

from __future__ import annotations

import asyncio
import logging
import struct
import time
from collections import deque
from fractions import Fraction

LOG = logging.getLogger(__name__)
NTP_UNIX_SECONDS = 2_208_988_800
CALIBRATION_MS = 6000
MIN_CALIBRATION_SAMPLES = 3
VIDEO_TIMESCALE = 90_000
MAX_PENDING_FRAMES = 64


class CameraClock:
    """Estimate a wall-clock origin from a stream-copy output."""

    def __init__(self) -> None:
        self.frame_times: asyncio.Queue[int] = asyncio.Queue(maxsize=MAX_PENDING_FRAMES)
        self.origin_ms: int | None = None
        self.reference_at_zero_ms: int | None = None
        self.epoch = object()
        self.calibration_history: deque[tuple[int, int, int, object]] = deque(maxlen=MAX_PENDING_FRAMES)
        self.last_calibrated_epoch: object | None = None
        self.last_calibrated_wall_ms = 0
        self.failed = False
        self.samples = 0
        self.last_reference_ms: int | None = None
        self.last_pts_ms: int | None = None
        self.calibration_pts_ms = 0
        self.resets = 0

    @property
    def calibrated(self) -> bool:
        return not self.failed and self.samples >= MIN_CALIBRATION_SAMPLES

    @staticmethod
    def ffmpeg_args(args: list[str], probe_fd: int) -> list[str]:
        """Use the same input timeline for the packet probe and JPEG sampler."""
        args = args.copy()
        args.insert(1, "-copyts")
        output = args.index("-an")
        args[output:output] = [
            "-map", "0:v:0", "-c:v", "copy",
            "-movflags", "+empty_moov+frag_every_frame",
            "-video_track_timescale", str(VIDEO_TIMESCALE), "-write_prft", "wallclock",
            "-flush_packets", "1", "-f", "mp4", f"pipe:{probe_fd}",
        ]
        args[-1:-1] = ["-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "keystone_frame {pts} {tb}"]
        return args

    def observe(self, payload: bytes, arrival_ms: int) -> None:
        if self.failed:
            return
        version_flags, _track, ntp, pts = struct.unpack(">IIQQ", payload)
        if version_flags >> 24 != 1:
            return
        reference_ms = (ntp * 1000 >> 32) - NTP_UNIX_SECONDS * 1000
        # This experiment targets relative clocks. The muxer can synthesize
        # an absolute reference from its local clock when RTCP is missing.
        if not 0 < reference_ms < 10 * 365 * 86_400_000:
            return
        pts_ms = pts * 1000 // VIDEO_TIMESCALE
        at_zero = reference_ms - pts_ms

        reference_shift = (
            self.reference_at_zero_ms is not None
            and abs(at_zero - self.reference_at_zero_ms) > 250
        )
        if self.last_pts_ms is not None and pts_ms <= self.last_pts_ms:
            # B-frames can arrive out of order while staying on the same clock.
            if not reference_shift and self.last_pts_ms - pts_ms <= 2000:
                return
            # An overlapping PTS range cannot identify the epoch of queued JPEGs.
            # Keep analyzing them with read timestamps until FFmpeg reconnects.
            self.failed = True
            LOG.warning("AI Port camera clock media PTS rewound; using read timestamps until reconnect")
            return
        if reference_shift or (
            self.last_reference_ms is not None and reference_ms < self.last_reference_ms
        ):
            if self.calibrated:
                assert self.origin_ms is not None and self.reference_at_zero_ms is not None
                self.calibration_history.append((
                    self.calibration_pts_ms, pts_ms, self.origin_ms + self.reference_at_zero_ms, self.epoch,
                ))
            self.epoch = object()
            self.reference_at_zero_ms = None
            self.origin_ms = None
            self.samples = 0
            self.resets += 1
        self.last_pts_ms = pts_ms
        self.last_reference_ms = reference_ms

        if self.reference_at_zero_ms is None:
            self.reference_at_zero_ms = at_zero
            self.calibration_pts_ms = pts_ms
        if pts_ms - self.calibration_pts_ms < CALIBRATION_MS:
            candidate = arrival_ms - reference_ms
            self.origin_ms = candidate if self.origin_ms is None else min(candidate, self.origin_ms)
            self.samples += 1

    async def read_probe(self, stream: asyncio.StreamReader, device_id: str) -> None:
        try:
            while True:
                size, kind = struct.unpack(">I4s", await stream.readexactly(8))
                header_size = 8
                if size == 1:
                    size, = struct.unpack(">Q", await stream.readexactly(8))
                    header_size = 16
                remaining = size - header_size
                if remaining < 0:
                    self.failed = True
                    return
                if kind == b"prft" and remaining == 24:
                    resets = self.resets
                    samples = self.samples
                    self.observe(await stream.readexactly(24), time.time_ns() // 1_000_000)
                    if self.resets != resets:
                        LOG.info("AI Port camera clock reset cam=%s; recalibrating", device_id)
                    if self.samples == MIN_CALIBRATION_SAMPLES and samples != self.samples:
                        LOG.info("AI Port camera clock calibrated cam=%s originMs=%d", device_id, self.origin_ms)
                    continue
                while remaining:
                    chunk = await stream.readexactly(min(remaining, 65536))
                    remaining -= len(chunk)
        except asyncio.IncompleteReadError:
            pass
        finally:
            LOG.info(
                "AI Port camera clock probe cam=%s samples=%d originMs=%s valid=%s",
                device_id, self.samples, self.origin_ms, not self.failed and self.samples > 0,
            )

    async def read_stderr(self, stream: asyncio.StreamReader) -> bytes:
        tail = bytearray()
        while line := await stream.readline():
            if line.startswith(b"keystone_frame "):
                if not self.failed:
                    try:
                        _, ticks, time_base = line.split()
                        self.frame_times.put_nowait(round(int(ticks) * Fraction(time_base.decode()) * 1000))
                    except (ValueError, ZeroDivisionError, asyncio.QueueFull):
                        self.failed = True
            else:
                tail.extend(line)
                del tail[:-4096]
        return bytes(tail)

    async def frame_timestamp(self, read_wall_ms: int, protect_offset_ms: int) -> tuple[int, object | None]:
        """Return the timestamp and its calibration identity, or None for read time."""
        if not self.failed:
            try:
                pts_ms = await asyncio.wait_for(self.frame_times.get(), timeout=0.5)
            except TimeoutError:
                # Losing one PTS makes the remaining FIFO association unsafe.
                self.failed = True
            else:
                calibration = self._calibration_for_pts(pts_ms)
                if calibration is not None:
                    pts_origin_ms, epoch = calibration
                    wall_ms = min(pts_origin_ms + pts_ms + protect_offset_ms, read_wall_ms)
                    if epoch is self.last_calibrated_epoch:
                        wall_ms = max(self.last_calibrated_wall_ms, wall_ms)
                    self.last_calibrated_epoch = epoch
                    self.last_calibrated_wall_ms = wall_ms
                    return wall_ms, epoch
        # Read timestamps can be far ahead of the camera timeline during a backlog.
        return read_wall_ms, None

    def _calibration_for_pts(self, pts_ms: int) -> tuple[int, object] | None:
        if pts_ms >= self.calibration_pts_ms:
            if self.calibrated or self.calibration_history:
                assert self.origin_ms is not None and self.reference_at_zero_ms is not None
                return self.origin_ms + self.reference_at_zero_ms, self.epoch
            return None
        for start_ms, end_ms, origin_ms, epoch in reversed(self.calibration_history):
            if start_ms <= pts_ms < end_ms:
                return origin_ms, epoch
        return None
