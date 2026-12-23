"""Parse ONVIF Profile M VideoAnalytics metadata from an RTSP metadata track."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, replace
from io import BytesIO
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET
from xml.parsers import expat

import aiohttp
import numpy as np
from keystone_perception.media_ops import decode_media
from PIL import Image
from yarl import URL

from .aiport_basic_motion import BasicMotionPolicy, MotionSample
from .aiport_detector import Detection, SmartDetectTracker, box_norm_to_1000, build_motion_zone_mask
from .aiport_flv import terminate_process
from .config import normalize_camera_id
from .onvif_events import (
    SCHEMA,
    _Client,
    _datetime,
    onvif_endpoint_url,
)
from .onvif_features import OBJECT_TYPES, OnvifCapabilities, snapshot_uri

if TYPE_CHECKING:
    from .aiport import AiPortService, PairedCameraState
    from .aiport_flv import FlvStreamRelay

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class OnvifDetection(Detection):
    image_ref: str | None = None
    image_data: str | None = None
    source_object_id: int | None = None

MAX_METADATA = 256 * 1024
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MOTION_GRID_TIMEOUT_S = 2.0


def coordinate_transform(element: ET.Element, parent=(1.0, 1.0, 0.0, 0.0)):
    transformation = element.find(f"{{{SCHEMA}}}Transformation")
    if transformation is None:
        return parent
    scale = transformation.find(f"{{{SCHEMA}}}Scale")
    translate = transformation.find(f"{{{SCHEMA}}}Translate")
    sx, sy, tx, ty = parent
    return (
        sx * float(scale.get("x") or "1") if scale is not None else sx,
        sy * float(scale.get("y") or "1") if scale is not None else sy,
        tx + sx * float(translate.get("x") or "0") if translate is not None else tx,
        ty + sy * float(translate.get("y") or "0") if translate is not None else ty,
    )


@dataclass(frozen=True)
class MotionCells:
    cells: np.ndarray
    transform: tuple[float, float, float, float] | None = None

    def zones(self, polygons, exclusions) -> tuple[int, ...]:
        if self.transform is not None:
            sx, sy, tx, ty = self.transform
            rows, columns = self.cells.shape

            def to_grid(zone):
                return replace(zone, polygon=[
                    (((x - (tx + 1) * 500) / (sx * 500) + .5) * 1000 / columns,
                     ((y - (1 - ty) * 500) / (-sy * 500) + .5) * 1000 / rows)
                    for x, y in zone.polygon
                ])

            polygons = tuple(map(to_grid, polygons))
            exclusions = list(map(to_grid, exclusions))
        active = []
        for zone in polygons:
            mask = build_motion_zone_mask(self.cells.shape, [zone], exclusions, frozenset())
            allowed = mask.allow if mask.exclude is None else mask.allow & ~mask.exclude
            if self.cells[allowed].any():
                active.append(zone.zone_id)
        return tuple(active)


def motion_in_cells(frame: ET.Element) -> MotionCells | None:
    """Decode ONVIF MotionInCells (row-major, MSB-first, PackBits)."""
    cells = frame.find(f"{{{SCHEMA}}}Extension/{{{SCHEMA}}}MotionInCells")
    if cells is None:
        return None
    try:
        columns = int(cells.attrib["Columns"])
        rows = int(cells.attrib["Rows"])
        if not (0 < rows <= 1024 and 0 < columns <= 1024 and rows * columns <= 65536):
            return None
        packed = base64.b64decode("".join(cells.attrib["Cells"].split()), validate=True)
    except (KeyError, ValueError):
        return None
    expected = (rows * columns + 7) // 8
    decoded = bytearray()
    index = 0
    while index < len(packed):
        control = packed[index]
        index += 1
        if control == 128:
            continue
        size = control + 1 if control < 128 else 257 - control
        consumed = size if control < 128 else 1
        if index + consumed > len(packed) or len(decoded) + size > expected:
            return None
        block = packed[index:index + consumed]
        decoded.extend(block if consumed == size else block * size)
        index += consumed
    if len(decoded) != expected:
        return None
    bits = np.unpackbits(np.frombuffer(decoded, dtype=np.uint8))
    if bits[rows * columns:].any():
        return None
    grid = bits[:rows * columns].reshape(rows, columns).astype(bool)
    if frame.find(f"{{{SCHEMA}}}Transformation") is not None:
        try:
            transform = coordinate_transform(frame)
        except ValueError:
            return None
        if not all(math.isfinite(value) for value in transform) or not transform[0] or not transform[1]:
            return None
        return MotionCells(grid, transform)
    return MotionCells(grid)


def parse_metadata(root: ET.Element):
    """Translate standard Frame/Object metadata into the existing report format."""
    if root.tag != f"{{{SCHEMA}}}MetadataStream":
        raise ValueError("Expected an ONVIF MetadataStream")
    for frame in root.findall(f".//{{{SCHEMA}}}Frame"):
        try:
            capture = _datetime(frame.get("UtcTime", ""))
            if capture is None:
                continue
            capture_us = int(round(capture.timestamp() * 1_000_000))
            transformation = coordinate_transform(frame)
        except (ValueError, OverflowError):
            continue
        detections = []
        for obj in frame.findall(f"{{{SCHEMA}}}Object"):
            try:
                identifier = int(obj.get("ObjectId", "0"))
                appearance = obj.find(f"{{{SCHEMA}}}Appearance")
                if appearance is None or not 0 < identifier < 2**32:
                    continue
                candidates = []
                for classification in appearance.findall(f"{{{SCHEMA}}}Class"):
                    for item in classification.findall(f"{{{SCHEMA}}}Type"):
                        kind = (item.text or "").strip().lower()
                        if kind in OBJECT_TYPES:
                            candidates.append((OBJECT_TYPES[kind], float(item.get("Likelihood") or "1"), kind))
                    for candidate in classification.findall(f"{{{SCHEMA}}}ClassCandidate"):
                        kind = candidate.findtext(f"{{{SCHEMA}}}Type", "").strip().lower()
                        if kind in OBJECT_TYPES:
                            candidates.append((OBJECT_TYPES[kind], float(candidate.findtext(f"{{{SCHEMA}}}Likelihood") or "1"), kind))
                bounds = appearance.find(f"{{{SCHEMA}}}Shape/{{{SCHEMA}}}BoundingBox")
                if not candidates or bounds is None:
                    continue
                category, confidence, kind = max(candidates, key=lambda item: item[1])
                vehicle_type = appearance.findtext(f"{{{SCHEMA}}}VehicleInfo/{{{SCHEMA}}}Type", kind).strip().lower()
                vehicle_type = vehicle_type if category == "vehicle" and vehicle_type in {"bus", "truck"} else None
                sx, sy, tx, ty = coordinate_transform(appearance, transformation)
                left, top, right, bottom = [float(bounds.get(key)) for key in ("left", "top", "right", "bottom")]
                if not all(math.isfinite(v) for v in (left, top, right, bottom, sx, sy, tx, ty, confidence)):
                    continue
                # Normalized ONVIF coordinates have positive Y upwards.
                x1, x2 = sorted((sx * left + tx, sx * right + tx))
                y1, y2 = sorted((sy * top + ty, sy * bottom + ty), reverse=True)
                def clamp(v):
                    return max(0, min(1000, round(v)))
                x, right = clamp((x1 + 1) * 500), clamp((x2 + 1) * 500)
                y, bottom = clamp((1 - y1) * 500), clamp((1 - y2) * 500)
                if not 0 <= confidence <= 1 or right <= x or bottom <= y:
                    continue
                box = (x / 1000, y / 1000, right / 1000, bottom / 1000)
                detections.append(OnvifDetection(
                    category, confidence, box_norm_to_1000(box), box, vehicle_type=vehicle_type,
                    image_ref=appearance.findtext(f"{{{SCHEMA}}}ImageRef"),
                    image_data=appearance.findtext(f"{{{SCHEMA}}}Image"), source_object_id=identifier,
                ))
            except (ValueError, TypeError, OverflowError):
                continue
        grid = motion_in_cells(frame)
        if not detections and (grid is not None or frame.get("Source") == "motion"):
            # A separate spatial report is not an object-empty frame.
            detections = None
        yield (capture_us, detections, grid) if grid is not None else (capture_us, detections)


class _DocumentComplete(Exception):
    def __init__(self, end: int):
        self.end = end


class MetadataDocuments:
    """Build ElementTree documents in a single incremental Expat pass."""

    def __init__(self):
        self._reset()

    def _reset(self):
        self.buffer = bytearray()
        self.depth = 0
        self.builder = ET.TreeBuilder()
        self.parser = expat.ParserCreate(namespace_separator="}")
        self.parser.buffer_text = True
        self.parser.CharacterDataHandler = self.builder.data
        self.parser.StartElementHandler = self._start
        self.parser.EndElementHandler = self._end
        self.parser.StartDoctypeDeclHandler = self._reject_doctype

    @staticmethod
    def _reject_doctype(*_args):
        raise ValueError("DTD in ONVIF metadata document")

    @staticmethod
    def _expanded_name(name):
        return "{" + name if "}" in name else name

    def _start(self, name, attributes):
        self.depth += 1
        if self.depth > 64:
            raise ValueError("Excessive ONVIF metadata nesting")
        self.builder.start(self._expanded_name(name), {
            self._expanded_name(key): value for key, value in attributes.items()
        })

    def _end(self, name):
        self.builder.end(self._expanded_name(name))
        self.depth -= 1
        if self.depth:
            return
        # For a normal end tag Expat reports its starting byte; for an
        # empty element it reports the byte immediately following the tag.
        end = self.parser.CurrentByteIndex
        if self.buffer[end:end + 2] == b"</":
            end = self.buffer.index(b">", end) + 1
        raise _DocumentComplete(end)

    def feed(self, data: bytes):
        while data:
            if not self.buffer:
                data = data.lstrip()
                if not data:
                    return
            self.buffer.extend(data)
            try:
                self.parser.Parse(data, False)
                # Like XMLPullParser.flush(), process a deferred final token
                # promptly instead of waiting for the next network chunk.
                if data.rstrip().endswith(b">") and hasattr(self.parser, "GetReparseDeferralEnabled"):
                    defer = self.parser.GetReparseDeferralEnabled()
                    if defer:
                        self.parser.SetReparseDeferralEnabled(False)
                        try:
                            self.parser.Parse(b"", False)
                        finally:
                            self.parser.SetReparseDeferralEnabled(defer)
            except _DocumentComplete as complete:
                if not 0 < complete.end <= MAX_METADATA:
                    raise ValueError("Invalid ONVIF metadata document size") from None
                document = self.builder.close()
                data = bytes(self.buffer[complete.end:])
                self._reset()
                yield document
            except expat.ExpatError as error:
                raise ValueError("Malformed ONVIF metadata XML stream") from error
            else:
                if len(self.buffer) > MAX_METADATA:
                    raise ValueError("ONVIF metadata document exceeds size limit")
                return


async def metadata_frames(uri: str, ffmpeg_path: str):
    """Read metadata with periodic empty batches for the existing motion tracker."""
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            ffmpeg_path, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-rtsp_transport", "tcp", "-allowed_media_types", "data", "-timeout", "20000000",
            "-i", uri, "-copy_unknown", "-map", "0:d:0", "-c", "copy",
            "-flush_packets", "1", "-f", "data", "pipe:1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        documents = MetadataDocuments()
        assert process.stdout is not None
        while True:
            try:
                chunk = await asyncio.wait_for(process.stdout.read(65536), timeout=0.25)
            except TimeoutError:
                yield []
                continue
            if not chunk:
                break
            for document in documents.feed(chunk):
                try:
                    frames = list(parse_metadata(document))
                except ValueError:
                    continue
                yield frames
    except (OSError, ValueError):
        LOG.warning("ONVIF analytics metadata stream interrupted")
    finally:
        await terminate_process(process)
    yield None  # Metadata transport failed; automatic selection can fall back.


class MetadataImages:
    """Fetch bounded image references only from the identity-verified camera services."""

    def __init__(self, session: aiohttp.ClientSession, stream_url: str, capabilities: OnvifCapabilities):
        self.session = session
        self.capabilities = capabilities
        self.origins = {url.origin() for url in capabilities.services.values()}
        self.snapshot_uri = capabilities.snapshot_uri
        stream = URL(stream_url)
        self.client = _Client(session, stream.user or "", stream.password or "", challenge=True)

    async def _jpeg(self, url: URL, timeout: float) -> bytes | None:
        if url.origin() not in self.origins:
            return None
        async with self.session.get(url, allow_redirects=False, headers={"Accept-Encoding": "identity"},
                                    timeout=aiohttp.ClientTimeout(total=timeout),
                                    middlewares=(self.client.digest,) if self.client.digest else ()) as response:
            if response.status != 200:
                return None
            try:
                await response.content.readexactly(MAX_IMAGE_BYTES + 1)
            except asyncio.IncompleteReadError as exc:
                return exc.partial
            raise ValueError("ONVIF image too large")

    @staticmethod
    def _verified_jpeg(jpeg: bytes) -> tuple[bytes, int, int] | None:
        with Image.open(BytesIO(jpeg)) as image:
            if image.format == "JPEG" and image.width * image.height <= 16_000_000:
                image.verify()
                return jpeg, image.width, image.height
        return None

    async def snapshot(self) -> bytes | None:
        """Fetch an on-demand preview from the identity-verified paired video profile."""
        if self.session.closed:
            return None
        try:
            if self.snapshot_uri is None and self.capabilities.profile is not None:
                self.snapshot_uri = await snapshot_uri(self.client, self.capabilities.profile, self.capabilities.services)
            if self.snapshot_uri is not None:
                jpeg = await self._jpeg(self.snapshot_uri, timeout=8)
                if jpeg and self._verified_jpeg(jpeg):
                    return jpeg
        except (aiohttp.ClientError, TimeoutError, OSError, ValueError, Image.DecompressionBombError):
            LOG.debug("ONVIF snapshot unavailable")
        except RuntimeError:
            if not self.session.closed:
                raise
        self.snapshot_uri = None
        return None

    async def cache(self, tracks, detections, wall_ms: int) -> None:
        refs = {(det.object_type, det.source_object_id, det.box_1000): det
                for det in detections if det.image_ref or det.image_data}
        tracks = [(track, refs.get((track.object_type, track.tracker_id, track.best_box_1000)))
                  for track in tracks
                  if track.best_wall_ms == wall_ms and track.best_crop is None]
        for track, detection in tracks:
            if detection is None:
                continue
            try:
                if detection.image_data:
                    jpeg = decode_media("".join(detection.image_data.split()), MAX_IMAGE_BYTES)
                else:
                    jpeg = await self._jpeg(onvif_endpoint_url(detection.image_ref), timeout=0.5)
                    if jpeg is None:
                        continue
                if crop := self._verified_jpeg(jpeg):
                    track.best_crop = crop
            except (aiohttp.ClientError, TimeoutError, OSError, ValueError, Image.DecompressionBombError):
                LOG.debug("ONVIF analytics image unavailable")


def needs_spatial_motion(cam: PairedCameraState, policy: BasicMotionPolicy | None) -> bool:
    return bool(policy and policy.polygons and (
        policy.requires_spatial_motion or cam.current_motion_level is None or cam.exclude_zones
    ))


def metadata_stream_time(service: AiPortService, relay: FlvStreamRelay, capture_ms: int) -> int | None:
    clock = getattr(relay, "_camera_clock", None)
    if clock is not None and not clock.failed and clock.reference_is_utc:
        if not clock.calibrated or clock.reference_at_zero_ms is None:
            return None
        pts_ms = capture_ms - clock.reference_at_zero_ms
        return pts_ms if pts_ms >= clock.calibration_pts_ms else None
    return relay.last_video_stream_clock_ms + capture_ms + service._clock_offset_ms - relay.last_video_wall_clock_ms


async def aligned_metadata_frames(service: AiPortService, cam: PairedCameraState, *, motion_only: bool = False):
    """Read metadata once and align capture timestamps to the current recording."""
    await cam.onvif.sync_object_rules(service, cam)
    async with contextlib.aclosing(metadata_frames(cam.stream_url, service.config.ffmpeg_path)) as source:
        async for frames in source:
            if frames is None:
                yield None
                return
            if not service._camera_active(cam):
                return
            relay = cam.relay
            if relay is None:
                continue
            generation = relay.restarts

            observations = []
            for capture, detections, *motion in frames:
                if motion_only and not motion:
                    continue
                capture_ms = capture // 1000
                deadline = time.monotonic() + 0.75
                stream_ms = metadata_stream_time(service, relay, capture_ms)
                while (
                    (stream_ms is None or relay.last_video_stream_clock_ms < stream_ms)
                    and cam.relay is relay and relay.restarts == generation and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.025)
                    stream_ms = metadata_stream_time(service, relay, capture_ms)
                if stream_ms is None or cam.relay is not relay or relay.restarts != generation:
                    continue
                age = relay.last_video_stream_clock_ms - stream_ms
                if relay.last_video_wall_clock_ms and age > 5000 and stream_ms >= 0:
                    if not motion_only and detections and cam.onvif.objects:
                        observations.append((relay.last_video_wall_clock_ms - age, stream_ms, detections, None))
                    continue
                if relay.last_video_wall_clock_ms and 0 <= age <= 5000 and stream_ms >= 0:
                    observations.append((relay.last_video_wall_clock_ms - age, stream_ms, detections, motion[0] if motion else None))
            if cam.relay is relay and relay.restarts == generation:
                yield relay, generation, observations


class SmartMotionHistory:
    """Smart events overlapping delayed spatial motion observations on one recording."""

    def __init__(self):
        self.started: int | None = None
        self.intervals: deque[tuple[int, int]] = deque(maxlen=32)

    def clear(self) -> None:
        self.started = None
        self.intervals.clear()

    def observe(self, event: dict) -> None:
        if event.get("edgeType") == "enter":
            self.started = event["clockWall"]
        elif event.get("edgeType") == "leave":
            if self.started is not None:
                self.intervals.append((self.started, event["clockWall"]))
            self.started = None

    def overlaps(self, sample: MotionSample, tracker: SmartDetectTracker) -> bool:
        started = self.started
        if started is None and tracker._event_open:
            started = tracker._event_started_ms
        return (started is not None and started <= sample.wall_ms) or any(
            start <= sample.wall_ms and end >= sample.wall_ms - sample.period_ms for start, end in self.intervals
        )


def due_polygon_samples(samples: deque, cam: PairedCameraState, stream_ms: int, generation: int):
    """Discard observations from old recording generations or motion policies."""
    while samples:
        if samples[0] is None:
            samples.popleft()
            cam.basic_motion.end_local()
            continue
        sample_generation, frame_mono, sample, zones = samples[0]
        if sample_generation == generation and sample.stream_ms > stream_ms:
            break
        samples.popleft()
        if sample_generation == generation and frame_mono >= cam.basic_policy_since_ms:
            yield sample, zones


class MotionCellFeed:
    """Bounded, recording-timestamped camera motion samples, independent of object detection."""

    def __init__(self):
        self.samples = deque(maxlen=32)
        self.reset()

    def reset(self) -> None:
        self.samples.clear()
        self.samples.append(None)
        self.key = None
        self.last_stream = -1
        self.last_received = time.monotonic()
        self.active = False

    @property
    def expired(self) -> bool:
        return time.monotonic() - self.last_received >= MOTION_GRID_TIMEOUT_S

    def fresh(self, cam: PairedCameraState) -> bool:
        relay = cam.relay
        return bool(
            relay is not None and self.key == (relay, relay.restarts, cam.basic_policy_since_ms)
            and self.last_stream >= 0 and not self.expired
        )

    def due(self, stream_ms: int) -> bool:
        return any(item is not None and item[2].stream_ms <= stream_ms for item in self.samples)

    def motion_at(self, cam: PairedCameraState, stream_ms: int) -> bool:
        if not self.fresh(cam):
            return False
        for item in reversed(self.samples):
            if item is not None and item[2].stream_ms <= stream_ms:
                return bool(item[3])
        return self.active

    def drain(self, cam: PairedCameraState, stream_ms: int, generation: int):
        for sample, zones in due_polygon_samples(self.samples, cam, stream_ms, generation):
            self.active = bool(zones)
            yield sample, zones

    def add(
        self, service: AiPortService, cam: PairedCameraState, relay: FlvStreamRelay, generation: int,
        wall_ms: int, stream_ms: int, grid: MotionCells, policy: BasicMotionPolicy,
    ) -> bool:
        if cam.relay is not relay or relay.restarts != generation:
            return False
        key = relay, generation, cam.basic_policy_since_ms
        if self.key == key and stream_ms <= self.last_stream:
            return False
        if not 0 <= relay.last_video_stream_clock_ms - stream_ms <= MOTION_GRID_TIMEOUT_S * 1000:
            return False
        if self.key != key or self.expired:
            self.reset()
            self.key = key
        read_wall, _, read_mono = service._motion_clocks(cam)
        frame_mono = read_mono - max(0, read_wall - wall_ms)
        if frame_mono < cam.basic_policy_since_ms:
            return False
        period = stream_ms - self.last_stream if self.last_stream >= 0 else 250
        self.last_stream = stream_ms
        self.last_received = time.monotonic()
        if len(self.samples) == self.samples.maxlen:
            self.active = False
            self.samples.clear()
            self.samples.append(None)
        self.samples.append((
            generation, frame_mono,
            MotionSample(b"", wall_ms, stream_ms, min(period, MOTION_GRID_TIMEOUT_S * 1000)),
            grid.zones(policy.polygons, cam.exclude_zones),
        ))
        return True

    async def read(
        self, service: AiPortService, cam: PairedCameraState, *,
        recovery: contextlib.AsyncExitStack | None = None,
    ):
        """Collect motion cells and hand off live metadata when camera objects return."""
        cells = cam.onvif.supports(service.config.aiport, "motion_cells") and cam.onvif.motion_enabled(service.config.aiport)
        while service._camera_active(cam):
            async with contextlib.AsyncExitStack() as connection:
                source = await connection.enter_async_context(contextlib.aclosing(
                    aligned_metadata_frames(service, cam, motion_only=recovery is None)
                ))
                async for batch in source:
                    if batch is None:
                        break
                    relay, generation, observations = batch
                    if (recovery is not None and cam.onvif.can_infer(service.config.aiport, cam)
                            and any(detections is not None for _, _, detections, _ in observations)):
                        recovery.push_async_callback(connection.pop_all().aclose)
                        return source, batch
                    policy = service._motion_policies.get(normalize_camera_id(cam.device_id))
                    if not cells or not needs_spatial_motion(cam, policy):
                        self.reset()
                        continue
                    for wall_ms, stream_ms, _, grid in observations:
                        if grid is not None:
                            self.add(service, cam, relay, generation, wall_ms, stream_ms, grid, policy)
            self.reset()
            if service._camera_active(cam):
                await asyncio.sleep(2)
