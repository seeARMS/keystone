"""Opt-in experiment for timing native Protect camera detections."""

from __future__ import annotations

import asyncio
import logging
import struct
import time
import zlib
from collections import deque
from fractions import Fraction

LOG = logging.getLogger(__name__)
NTP_UNIX_SECONDS = 2_208_988_800
INITIAL_CALIBRATION_MS = 6000
CALIBRATION_WINDOW_MS = 180_000
ORIGIN_SLEW_PER_MS = 0.001
MIN_CALIBRATION_SAMPLES = 3
VIDEO_TIMESCALE = 90_000
UTC_STARTUP_LIMIT_S = 15.0
UTC_REFERENCE_WAIT_S = 0.5
UTC_MAX_LEAD_US = 250_000
MAX_PENDING_FRAMES = 64
CLOCK_STEP_TOLERANCE_MS = 1000


def frame_clock_changed(
    previous: tuple[int, int, object | None] | None, wall_ms: int, stream_ms: int, epoch: object | None,
) -> bool:
    """Whether a frame can no longer be compared with the preceding frame's timestamps."""
    return previous is not None and (
        epoch is not previous[2]
        or previous[0] - wall_ms > CLOCK_STEP_TOLERANCE_MS
        or previous[1] - stream_ms > CLOCK_STEP_TOLERANCE_MS
    )


class CameraClock:
    """Estimate a monotonic-clock origin from a stream-copy output."""

    def __init__(self, *, exact_frame_matching: bool = False, utc: bool = False) -> None:
        self.exact_frame_matching = exact_frame_matching
        self.origin_ms = self.mono_origin_ms = self.flv_offset_ms = None  # type: int | None
        self.packet_ready, self.flv_ready = asyncio.Event(), asyncio.Event()
        self._offset_ms: int | None = None
        self._time_base = None
        self.utc = utc
        self._utc_samples: list[tuple[int, bytes | None, int, int]] = []
        self._utc_box: tuple[int, int] | None = None
        self._reference_us: int | None = None
        if utc:
            self._utc_deadline = time.monotonic() + UTC_STARTUP_LIMIT_S
        self.using_utc = False
        self._origin_locked = False
        self._receipt_origin_ms = None
        self.frame_times: asyncio.Queue[int] = asyncio.Queue(maxsize=MAX_PENDING_FRAMES)
        self._next_frame_index = 1
        self._discard_before = 1
        self._retained_index: int | None = None
        self.origin_mono_ms: float | None = None
        self._offset_minima: deque[tuple[int, int]] = deque()
        self.reference_at_zero_ms: int | None = None
        self.epoch = object()
        self.calibration_history: deque[tuple[int, int, int, object]] = deque(maxlen=MAX_PENDING_FRAMES)
        self._output_calibration_epoch: object | None = None
        self._output_epoch = object()
        self._output_wall_offset_ms = 0
        self._output_wall_ms = 0
        self.failed = False
        self.samples = 0
        self.last_reference_ms: int | None = None
        self.last_pts_ms: int | None = None
        self.calibration_pts_ms = 0
        self.resets = 0

    def read_packet(self, line: bytes, offset_ms: int = 0) -> None:
        if self._origin_locked or (self.packet_ready.is_set() and (not self.utc or self.failed)):
            return
        try:
            if line.startswith(b"#tb 0:"):
                self._time_base = Fraction(line.split()[-1].decode())
            elif self._time_base and line.startswith(b"0,"):
                _, _, pts, _, _, metadata = line.split(b",", 5)
                ticks = int(pts)
                if ticks == -(1 << 63):  # AV_NOPTS_VALUE
                    return
                if self.utc and self.origin_ms is not None:
                    return self._read_reference(metadata, ticks, offset_ms)
                self._first_pts = (ticks * self._time_base * 1000 + Fraction(1, 2)) // 1
                self.origin_ms = time.time_ns() // 1_000_000 + offset_ms - self._first_pts
                self.mono_origin_ms = time.monotonic_ns() // 1_000_000 - self._first_pts
                if self.utc:
                    self._receipt_origin_ms = self.origin_ms
                    self._utc_deadline = min(self._utc_deadline, time.monotonic() + UTC_REFERENCE_WAIT_S)
                    return self._read_reference(metadata, ticks, offset_ms)
                self.packet_ready.set()
        except (ValueError, ZeroDivisionError):
            # Drain stderr even if the first packet has no usable timestamp.
            self.failed = True
            if self.using_utc:
                self.using_utc = False
                self.origin_ms = self._receipt_origin_ms
            self.packet_ready.set()

    async def wait_origin(self, timeout: float = 0.5) -> None:
        if self._origin_locked:
            return
        try:
            if self.utc:
                timeout = min(timeout, UTC_REFERENCE_WAIT_S, max(0.0, self._utc_deadline - time.monotonic()))
            async with asyncio.timeout(timeout):
                await self.packet_ready.wait()
        except TimeoutError:
            if self.origin_ms is None:
                raise
            self.packet_ready.set()
        if not self._origin_locked and self.using_utc:
            self.mono_origin_ms += self.origin_ms - self._receipt_origin_ms
        self._origin_locked = True

    async def align_flv(self, pts: int) -> None:
        await self.wait_origin()
        if self.origin_ms is None:
            raise ValueError("No usable packet origin")
        self.flv_offset_ms = pts - self._first_pts
        self.origin_ms -= self.flv_offset_ms
        self.mono_origin_ms -= self.flv_offset_ms
        self.flv_ready.set()

    def wall_ms(self, pts: int) -> int:
        return self.origin_ms + pts

    def configure_timing(self, args: list[str], *, direct: bool, offset_ms: int = 0) -> None:
        """Keep the existing probe and sampler on the original presentation timeline."""
        if not (self.exact_frame_matching or self.utc):
            return
        sampler = "-stats_mux_pre_fmt" in args
        if self.exact_frame_matching and sampler:
            args[args.index("-stats_mux_pre_fmt") + 1] = "keystone_frame {n} {ptsi} {tbi}"
        if "-write_prft" in args:
            if self.utc:
                # Filter before MP4 can synthesize a local timestamp for packets without PRFT.
                start = args.index("-movflags")
                args[start:start] = ["-bsf:v", "side_data=select=prft"]
            args[args.index("-avoid_negative_ts") + 1] = "disabled"
        if direct:
            output = args.index("-an") if sampler and "-an" in args else len(args)
            self._offset_ms = offset_ms
            args[output:output] = [
                "-map", "0:v:0", "-c:v", "copy", "-frames:v", str(MAX_PENDING_FRAMES if self.utc else 1),
                "-avoid_negative_ts", "disabled", "-flush_packets", "1", "-f", "framecrc", "pipe:2",
            ]

    @property
    def calibrated(self) -> bool:
        return not self.failed and (self.using_utc or self.samples >= MIN_CALIBRATION_SAMPLES)

    @staticmethod
    def ffmpeg_args(args: list[str], probe_fd: int) -> list[str]:
        """Use the same input timeline for the packet probe and JPEG sampler."""
        args = args.copy()
        args.insert(1, "-copyts")
        output = args.index("-an")
        args[output:output] = CameraClock.probe_output_args(probe_fd)
        return CameraClock.frame_stats_args(args)

    @staticmethod
    def probe_output_args(probe_fd: int) -> list[str]:
        return [
            "-map", "0:v:0", "-c:v", "copy",
            "-avoid_negative_ts", "make_non_negative",
            # Without skip_trailer, FFmpeg retains one index entry per frame until exit.
            "-movflags", "+empty_moov+frag_every_frame+skip_trailer",
            "-video_track_timescale", str(VIDEO_TIMESCALE), "-write_prft", "wallclock",
            "-flush_packets", "1", "-f", "mp4", f"pipe:{probe_fd}",
        ]

    @staticmethod
    def frame_stats_args(args: list[str]) -> list[str]:
        args = args.copy()
        args[-1:-1] = ["-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "keystone_frame {pts} {tb}"]
        return args

    def _read_reference(self, metadata: bytes, ticks: int, offset_ms: int) -> None:
        if time.monotonic() > self._utc_deadline:
            self.packet_ready.set()
            return
        if len(self._utc_samples) < MAX_PENDING_FRAMES and b"Producer Reference Time" in metadata:
            fields = [field.strip() for field in metadata.split(b",")]
            try:
                crc = int(fields[fields.index(b"Producer Reference Time") + 2], 16)
                sr = fields[fields.index(b"RTCP Sender Report") + 2] if b"RTCP Sender Report" in fields else None
            except (IndexError, ValueError):
                return
            pts = ticks * self._time_base * VIDEO_TIMESCALE
            received_us = time.time_ns() // 1000 + offset_ms * 1000
            self._utc_samples.append(((pts + Fraction(1, 2)) // 1, sr, crc, received_us))
            self._calibrate_utc()

    def _calibrate_utc(self) -> None:
        if self._utc_box is None or len(self._utc_samples) < 2 or self.failed or time.monotonic() > self._utc_deadline:
            return
        ticks, wall = self._utc_box
        (first, report, checksum, _), (second, next_report, next_checksum, _) = self._utc_samples[:2]
        if ticks != first:
            return
        # A duplicated sender report describes the second picture.
        samples = self._utc_samples
        if report is not None and report == next_report and checksum == next_checksum:
            ticks = second
            samples = samples[1:]
        if self._reference_us is None:
            # Recover the unrounded reference only once, regardless of pipe order.
            matches = [us for us in range(wall * 1000, wall * 1000 + 1000)
                       if zlib.adler32(struct.pack("=qi4x", us, 24), 0) == checksum]
            if len(matches) != 1:
                return
            self._reference_us = matches[0]
        # Test the candidate against every packet received before the first
        # consumer commits the mapping. Compare before millisecond rounding.
        reference = self._reference_us
        origin = ((reference * 9 + 50) // 100 - ticks + 45) // 90
        self.using_utc = abs(origin - self._receipt_origin_ms) < 86_400_000 and all(
            (reference - received - UTC_MAX_LEAD_US) * VIDEO_TIMESCALE + (pts - ticks) * 1_000_000 <= 0
            for pts, _, _, received in samples
        )
        self.origin_ms = origin if self.using_utc else self._receipt_origin_ms
        self.packet_ready.set()

    def observe(self, payload: bytes, arrival_mono_ms: int) -> None:
        if self.failed or self.using_utc:
            return
        version_flags, _track, ntp, pts = struct.unpack(">IIQQ", payload)
        if version_flags >> 24 != 1:
            return
        reference_ms = (ntp * 1000 >> 32) - NTP_UNIX_SECONDS * 1000
        # Only trust absolute references verified against the input packet.
        if not 0 < reference_ms < 10 * 365 * 86_400_000:
            if self.utc and self._utc_box is None and not self.packet_ready.is_set():
                wall = ((ntp * 1000 + (1 << 31)) >> 32) - NTP_UNIX_SECONDS * 1000
                self._utc_box = pts, wall
                self._calibrate_utc()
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
            self.failed = True
            if self.exact_frame_matching:
                LOG.warning("AI Port camera clock media PTS rewound; invalidating calibration")
                return
            LOG.warning("AI Port camera clock media PTS rewound; using read timestamps until reconnect")
            return
        if reference_shift or (
            self.last_reference_ms is not None and reference_ms < self.last_reference_ms
        ):
            if self.calibrated:
                assert self.origin_mono_ms is not None and self.reference_at_zero_ms is not None
                self.calibration_history.append((
                    self.calibration_pts_ms, pts_ms, round(self.origin_mono_ms) + self.reference_at_zero_ms, self.epoch,
                ))
            self.epoch = object()
            self.reference_at_zero_ms = None
            self.origin_mono_ms = None
            self._offset_minima.clear()
            self.samples = 0
            self.resets += 1
        elapsed_pts_ms = 0 if self.last_pts_ms is None else pts_ms - self.last_pts_ms
        self.last_pts_ms = pts_ms
        self.last_reference_ms = reference_ms

        if self.reference_at_zero_ms is None:
            self.reference_at_zero_ms = at_zero
            self.calibration_pts_ms = pts_ms
        self._update_origin(pts_ms, arrival_mono_ms - reference_ms, elapsed_pts_ms)
        self.samples += 1

    def _update_origin(self, pts_ms: int, offset_ms: int, elapsed_pts_ms: int) -> None:
        # Keep only candidates that can still become the minimum as older samples expire.
        while self._offset_minima and self._offset_minima[0][0] <= pts_ms - CALIBRATION_WINDOW_MS:
            self._offset_minima.popleft()
        while self._offset_minima and self._offset_minima[-1][1] >= offset_ms:
            self._offset_minima.pop()
        self._offset_minima.append((pts_ms, offset_ms))
        target_ms = self._offset_minima[0][1]
        if self.origin_mono_ms is None or pts_ms - self.calibration_pts_ms < INITIAL_CALIBRATION_MS:
            self.origin_mono_ms = target_ms
        else:
            # Let the origin follow oscillator drift without stepping when a low-delay
            # sample expires or a stalled RTSP pipeline catches up.
            limit_ms = elapsed_pts_ms * ORIGIN_SLEW_PER_MS
            delta_ms = target_ms - self.origin_mono_ms
            self.origin_mono_ms += max(-limit_ms, min(delta_ms, limit_ms))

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
                    # The box boundary is lost. Drain the pipe so the JPEG output can continue.
                    while await stream.read(65536):
                        pass
                    return
                if kind == b"prft" and remaining == 24:
                    resets = self.resets
                    samples = self.samples
                    self.observe(await stream.readexactly(24), time.monotonic_ns() // 1_000_000)
                    if self.resets != resets:
                        LOG.info("AI Port camera clock reset cam=%s; recalibrating", device_id)
                    if self.samples == MIN_CALIBRATION_SAMPLES and samples != self.samples:
                        LOG.info("AI Port camera clock calibrated cam=%s originMonoMs=%d", device_id, self.origin_mono_ms)
                    continue
                while remaining:
                    chunk = await stream.readexactly(min(remaining, 65536))
                    remaining -= len(chunk)
        except asyncio.IncompleteReadError:
            pass
        finally:
            LOG.info(
                "AI Port camera clock probe cam=%s samples=%d originMonoMs=%s valid=%s",
                device_id, self.samples, self.origin_mono_ms, self.calibrated,
            )

    def _prune_discarded(self) -> None:
        if self._retained_index is not None:
            return
        while not self.frame_times.empty() and self._next_frame_index < self._discard_before:
            self.frame_times.get_nowait()
            self._next_frame_index += 1

    def discard_before(self, frame_index: int) -> None:
        """Drop queued PTS entries superseded by a newer live JPEG."""
        if frame_index > self._discard_before:
            self._discard_before = frame_index
        self._prune_discarded()

    def retain_frame(self, frame_index: int) -> None:
        """Hold PTS pruning while fetching the timestamp for ``frame_index``."""
        self._retained_index = frame_index

    async def read_stderr(self, stream: asyncio.StreamReader, audio_packets=None) -> bytes:
        tail = bytearray()
        count = 0
        while not stream.at_eof():
            try:
                line = await stream.readline()
            except ValueError:  # Oversized diagnostic. Drain until the decoder stops.
                if not self.exact_frame_matching:
                    raise
                self.failed, count = True, -1
                continue
            if line.startswith(b"keystone_frame "):
                if count >= 0 and (self.exact_frame_matching or not self.failed):
                    try:
                        if self.exact_frame_matching:
                            _, index, ticks, time_base, *sizes = line.split()
                            if int(index) != count or (audio_packets is None and (sizes or int(ticks) < 0)):
                                raise ValueError("Picture sequence lost")
                            count += 1
                            if audio_packets is not None:
                                size, = sizes
                                if time_base != b"1/16000" or int(size) <= 0 or int(ticks) == -(1 << 63):
                                    raise ValueError("Invalid PCM timestamp")
                                audio_packets.put_nowait((int(ticks), int(size)))
                                continue
                        else:
                            _, ticks, time_base = line.split()
                        pts = int(ticks) * Fraction(time_base.decode()) * 1000
                        pts_ms = int(pts + Fraction(1, 2)) if self.exact_frame_matching else round(pts)
                        self._prune_discarded()
                        self.frame_times.put_nowait(pts_ms)
                        self._prune_discarded()
                    except (ValueError, ZeroDivisionError, asyncio.QueueFull):
                        count = -1  # Drain diagnostics, never pair subsequent PTS with earlier pictures.
                        self.failed = True
            else:
                if self._offset_ms is not None:
                    self.read_packet(line, self._offset_ms)
                tail.extend(line)
                del tail[:-4096]
        return bytes(tail)

    async def frame_timestamp(
        self, read_wall_ms: int, read_mono_ms: int, *, pts_source: CameraClock | None = None,
    ) -> tuple[int, object | None]:
        """Return the picture wall time and a calibration identity when available."""
        source = self if pts_source is None else pts_source
        source.picture_ms = None
        target = source._retained_index
        try:
            if not source.failed or (source.exact_frame_matching and (target is not None or not source.frame_times.empty())):
                if target is not None and source._next_frame_index > target:
                    source.failed = True
                else:
                    try:
                        async with asyncio.timeout(0.5):
                            if target is not None:
                                while source._next_frame_index < target:
                                    await source.frame_times.get()
                                    source._next_frame_index += 1
                            pts_ms = await source.frame_times.get()
                            source._next_frame_index += 1
                    except TimeoutError:
                        # Losing one PTS makes the remaining FIFO association unsafe.
                        source.failed = True
                    else:
                        source.picture_ms = pts_ms
                        if pts_source is not None and self.utc:
                            await self.flv_ready.wait()
                        elif self._offset_ms is not None and not self._origin_locked:
                            await self.wait_origin()
                        if (self.using_utc or source.exact_frame_matching) and self.origin_ms is not None:
                            # Once an input is anchored, later probe samples must not
                            # move detection independently of recording and audio.
                            return self.wall_ms(pts_ms), self.epoch if self.using_utc else None
                        if self.utc:
                            pts_ms -= self.flv_offset_ms or 0
                        calibration = None if self.failed else self._calibration_for_pts(pts_ms)
                        if calibration is not None:
                            pts_origin_ms, epoch = calibration
                            # Arrival calibration stays on the monotonic clock. Apply host
                            # and Protect wall-clock corrections only when stamping the frame.
                            wall_offset_ms = read_wall_ms - read_mono_ms
                            wall_ms = min(pts_origin_ms + pts_ms + wall_offset_ms, read_wall_ms)
                            return self._timestamp_in_protect_clock(wall_ms, epoch, wall_offset_ms)
            # Read timestamps can be far ahead of the camera timeline during a backlog.
            return read_wall_ms, None
        finally:
            if target is not None:
                source._retained_index = None
                source._prune_discarded()

    def _timestamp_in_protect_clock(
        self, wall_ms: int, calibration_epoch: object, wall_offset_ms: int,
    ) -> tuple[int, object]:
        if (
            calibration_epoch is not self._output_calibration_epoch
            or abs(wall_offset_ms - self._output_wall_offset_ms) > CLOCK_STEP_TOLERANCE_MS
        ):
            self._output_calibration_epoch = calibration_epoch
            self._output_epoch = object()
            self._output_wall_offset_ms = wall_offset_ms
        else:
            wall_ms = max(self._output_wall_ms, wall_ms)
        self._output_wall_ms = wall_ms
        return wall_ms, self._output_epoch

    def _calibration_for_pts(self, pts_ms: int) -> tuple[int, object] | None:
        if self.using_utc:
            return None
        if pts_ms >= self.calibration_pts_ms:
            if self.calibrated:
                assert self.origin_mono_ms is not None and self.reference_at_zero_ms is not None
                return round(self.origin_mono_ms) + self.reference_at_zero_ms, self.epoch
            return None
        for start_ms, end_ms, origin_ms, epoch in reversed(self.calibration_history):
            if start_ms <= pts_ms < end_ms:
                return origin_ms, epoch
        return None
