"""Per-camera ONVIF analytics support and native Protect report construction."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from xml.dom.minidom import Element

from yarl import URL

from .aiport_basic_motion import BasicMotionPolicy, MotionSample
from .aiport_camera_clock import frame_clock_changed
from .aiport_detector import SmartDetectTracker, _Track, point_in_polygon
from .config import AiPortConfig, normalize_camera_id
from .control import join_cancelled_task
from .onvif_events import (
    EVENTS,
    OBJECT_TOPIC,
    REGION_TOPIC,
    SCHEMA,
    _camera_session,
    _children,
    _notifications,
    listen_motion,
)
from .onvif_features import (
    _MOTION_RULE_PREFIX,
    _OBJECT_RULE_PREFIX,
    OBJECT_TYPES,
    OnvifCapabilities,
    discover_onvif_capabilities,
    sync_onvif_motion_rules,
    sync_onvif_object_rules,
    zone_confidence,
)
from .onvif_metadata import (
    MetadataImages,
    MotionCellFeed,
    OnvifDetection,
    SmartMotionHistory,
    aligned_metadata_frames,
    due_polygon_samples,
    metadata_stream_time,
    needs_spatial_motion,
)

if TYPE_CHECKING:
    from .aiport import AiPortService, PairedCameraState

LOG = logging.getLogger(__name__)

BACKFILL_MS = 2000


@dataclass(frozen=True)
class MotionReport:
    policy: BasicMotionPolicy
    sample: MotionSample
    zones: tuple[int, ...] | set[int]


@dataclass(frozen=True)
class MotionIntervalReport:
    policy: BasicMotionPolicy
    start: dict[str, Any]
    stop: dict[str, Any]


@dataclass
class OnvifTrack(_Track):
    best_crop: tuple[bytes, int, int] | None = None
    reported_streams: set[int] = field(default_factory=set)

    def capture_best(self, frame_bytes, *, wall_ms, stream_ms):
        super().capture_best(frame_bytes, wall_ms=wall_ms, stream_ms=stream_ms)
        self.best_crop = None


@dataclass
class OnvifCameraSupport:
    """Own camera capability flags, source selection, native reports and fallback state."""

    enabled: bool = False
    capabilities: OnvifCapabilities | None = None
    inference_active: bool = False
    object_settings_received: bool = False
    object_rules_active: bool = False
    settings_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    history: SmartMotionHistory | None = None
    motion_feed: MotionCellFeed | None = None
    motion_cells_active: bool = False
    polygon_samples: deque | None = None
    polygon_epoch: object | None = None
    region_source_active: bool = False
    objects: dict[int, OnvifTrack] = field(default_factory=dict)
    object_clocks: tuple[int, int, object | None] | None = None
    object_empty_until: int | None = None
    object_closed_clock: tuple[int, object | None] | None = None
    object_classes: dict[int, frozenset[str]] = field(default_factory=dict)
    region_ids: set[int] = field(default_factory=set)
    region_levels: dict[int, bool] = field(default_factory=dict)
    region_notices: deque = field(default_factory=lambda: deque(maxlen=128))
    region_starts: dict[int, tuple[int, int]] = field(default_factory=dict)
    property_times: dict[tuple[str, int], int] = field(default_factory=dict)
    rule_resync: asyncio.Event = field(default_factory=asyncio.Event)
    motion_rule_zones: tuple | None = None
    listened_topics: tuple[str, ...] = ()

    @property
    def supported_features(self) -> dict[str, bool]:
        flags = dict.fromkeys(("smart_detection", "motion_cells", "detection_images", "snapshots",
                               "object_events", "motion_region_events", "motion_alarm"), False)
        if self.capabilities is not None:
            flags.update(self.capabilities.feature_map)
        objects = flags.get("smart_detection", False)
        return {**flags, "inference": objects, "tracking": objects, "boxes": objects,
                "ordinary_motion": flags.get("motion_cells", False) or flags.get("motion_region_events", False) or flags.get("motion_alarm", False)}

    def supports(self, config: AiPortConfig, feature: str) -> bool:
        canonical = "smart_detection" if feature in {"inference", "tracking", "boxes"} else feature
        return self.enabled and self.supported_features.get(feature, False) and config.camera_feature(canonical)

    def can_infer(self, config: AiPortConfig, cam: PairedCameraState) -> bool:
        return bool(self.supports(config, "smart_detection") and cam.enabled_types
                    and cam.enabled_types <= self.capabilities.object_types and not cam.lines and not cam.loiter_zones)

    @staticmethod
    def motion_enabled(config: AiPortConfig) -> bool:
        return config.camera_motion_events == "auto" and config.ordinary_motion_events in (True, "auto")

    def uses_motion_cells(self, config: AiPortConfig) -> bool:
        return self.supports(config, "motion_cells") and self.motion_enabled(config)

    async def select(self, service: AiPortService, cam: PairedCameraState, *, onvif: bool) -> None:
        self.enabled = onvif and service.config.aiport.use_camera_onvif_capabilities
        self.capabilities = None
        self.inference_active = self.object_rules_active = False
        self.region_ids.clear()
        self.motion_rule_zones = None
        await self.reset_rules(None, None)
        if self.enabled:
            self.capabilities = await discover_onvif_capabilities(cam.stream_url, cam.device_id)
            self.inference_active = self.can_infer(service.config.aiport, cam)

    async def sync_object_rules(self, service: AiPortService, cam: PairedCameraState) -> None:
        if not self.object_settings_received:
            return
        async with self.settings_lock:
            if service._camera_active(cam) and self.supports(service.config.aiport, "smart_detection"):
                self.object_rules_active = await sync_onvif_object_rules(
                    cam.stream_url, self.capabilities, cam.zones, cam.enabled_types,
                )
                self.object_classes.clear()
                self.rule_resync.set()

    async def update_smart_settings(self, service, cam, payload):
        was_eligible = self.can_infer(service.config.aiport, cam)
        reply = service._handle_smart_detect_settings(payload)
        await self.settings_changed(service, cam, payload, was_eligible)
        return reply

    async def settings_changed(self, service: AiPortService, cam: PairedCameraState, payload, was_eligible):
        if any(isinstance(payload.get(key), expected) for key, expected in (
            ("objectTypes", list), ("enableSmartDetect", list), ("zones", dict),
        )):
            self.object_settings_received = True
        await self.sync_object_rules(service, cam)
        await self.sync_motion_rules(service, cam, service._motion_policies.get(normalize_camera_id(cam.device_id)))
        eligible = self.can_infer(service.config.aiport, cam)
        if (self.inference_active and not eligible) or (eligible and not was_eligible and not self.inference_active):
            if service._camera_active(cam) and cam.analyzer_task is not None:
                cam.analyzer_task.cancel()
                await join_cancelled_task(cam.analyzer_task)
            if service._camera_active(cam):
                if eligible:
                    self.inference_active = True
                else:
                    self._release_detector(cam)
                service._ensure_analyzer(cam)

    def confidence_threshold(self, service: AiPortService, cam: PairedCameraState):
        if self.object_rules_active:
            return None
        default = service.config.aiport.confidence_threshold
        configured = service._camera_confidence_threshold(cam.device_id)
        return {kind: configured.get(kind, default) for kind in cam.enabled_types} if isinstance(configured, dict) else (default if configured is None else configured)

    async def snapshot(self, config: AiPortConfig, stream_url: str) -> bytes | None:
        if self.supports(config, "snapshots"):
            async with _camera_session() as session:
                return await MetadataImages(session, stream_url, self.capabilities).snapshot()
        return None

    def observe_smart_event(self, payload):
        if self.history is not None:
            self.history.observe(payload)

    def reset_motion(self):
        if self.history is not None:
            self.history.clear()
        if self.motion_feed is not None:
            self.motion_feed.reset()
        self.region_starts.clear()
        self.region_notices.clear()
        self.region_levels.clear()
        self.region_source_active = False
        self.rule_resync.set()

    def motion_at(self, cam, stream_ms):
        return any(self.region_levels.values()) if self.regions_ready else bool(self.motion_feed and self.motion_feed.motion_at(cam, stream_ms))

    def stop_motion_cells(self, cam):
        if self.motion_cells_active:
            cam.basic_motion.end_local()
            self.motion_cells_active = False

    def motion_source(self, cam):
        if self.region_source_active:
            return "camera-regions"
        if self.motion_cells_active:
            return "camera-cells"
        return "camera" if cam.current_motion_level is not None else "frames"

    def uses_live_analytics(self, config):
        return self.inference_active or self.uses_motion_cells(config) or self.supports(config, "motion_region_events")

    def prepare_motion_report(self, service, cam, report):
        if isinstance(report, MotionReport):
            cam.basic_motion.observe_local(
                report.sample, report.policy, report.zones, cam.tracker._motion_edge,
                smart=service.config.aiport.ordinary_motion_events == "auto" and bool(
                    self.history and self.history.overlaps(report.sample, cam.tracker)),
            )
            return report.sample.wall_ms, report.sample.stream_ms
        cam.basic_motion.enqueue_region(report.start, report.stop, report.policy)
        return report.stop["clockWall"], report.stop["clockStream"]

    def motion_reports(self, service, cam, policy, sample):
        if self.regions_ready:
            cam.basic_motion.observe(sample)
            self.stop_motion_cells(cam)
            if self.motion_feed is not None and cam.relay is not None:
                list(self.motion_feed.drain(cam, sample.stream_ms, cam.relay.restarts))
            return self.region_reports(service, cam, policy, sample.wall_ms, sample.stream_ms)
        self.region_source_active = False
        feed = self.motion_feed
        if not (feed and feed.fresh(cam) and (self.motion_cells_active or feed.due(sample.stream_ms))):
            self.stop_motion_cells(cam)
            return None
        if not self.motion_cells_active:
            cam.basic_motion.end_local()
            self.motion_cells_active = True
        cam.basic_motion.observe(sample)
        return [MotionReport(policy, cell_sample, zones) for cell_sample, zones in feed.drain(cam, sample.stream_ms, cam.relay.restarts)]

    def collect_local_motion(self, cam, policy, sample, gate, frame_mono_ms, epoch, local_generation):
        queue = self.polygon_samples
        if queue is None:
            return
        if self.polygon_epoch is not None and self.polygon_epoch is not epoch:
            self.clear_local_motion()
        self.polygon_epoch = epoch
        if local_generation is not None and (cam.relay is None or cam.relay.restarts != local_generation):
            return
        if policy and policy.polygons and cam.relay is not None:
            gate.has_motion(sample.jpeg)
            alarm = cam.tracker.camera_motion
            local_policy = policy if policy.requires_spatial_motion or alarm is None or cam.exclude_zones else None
            zones = cam.basic_motion.polygon_zone_ids(local_policy, gate if policy.requires_spatial_motion or alarm is not False else None,
                                                       cam.exclude_zones) if local_policy else ()
            queue.append((cam.relay.restarts, frame_mono_ms, sample, zones))

    def clear_local_motion(self):
        if self.polygon_samples is not None:
            self.polygon_samples.clear()
            self.polygon_samples.append(None)
        self.polygon_epoch = None

    def object_hold_due(self, wall, stream, epoch):
        return self.object_empty_until is not None and (wall >= self.object_empty_until or frame_clock_changed(self.object_clocks, wall, stream, epoch))

    def finish_objects(self, tracker: SmartDetectTracker, clocks=None):
        if not self.objects:
            return []
        wall, stream, *_ = clocks or self.object_clocks
        payload = tracker._build_leave_payload(wall_ms=wall, stream_ms=stream, observed_durations=True,
                                               event_tracks=list(self.objects.values()),
                                               crop_source=lambda track: track.best_crop)
        self.object_closed_clock = (stream, self.object_clocks[2])
        self.objects.clear()
        self.object_empty_until = self.object_clocks = None
        return [payload]

    def object_zones(self, tracker, det, threshold):
        if self.object_rules_active:
            # The camera has qualified this observation. Only assign Protect's
            # rule IDs, preserving local exclusions which cannot be delegated.
            if tracker.exclude_zones and tracker._excluded(det):
                return []
            if tracker.zones is None:
                return [1]
            candidates = [zone for zone in tracker.zones
                          if zone.object_types is None or det.object_type in zone.object_types]
            if len(candidates) <= 1:
                return [zone.zone_id for zone in candidates]
            active = {zone.zone_id for zone in candidates if det.object_type in self.object_classes.get(zone.zone_id, ())}
            x, y, w, h = det.box_1000
            cx, cy, by = x + w * 0.5, y + h * 0.5, min(1000.0, float(y + h))
            attributed = [zone.zone_id for zone in candidates if len(zone.polygon) < 3
                          or point_in_polygon(cx, cy, zone.polygon) or point_in_polygon(cx, by, zone.polygon)]
            return ([zone for zone in attributed if zone in active] or attributed
                    or [zone.zone_id for zone in candidates if zone.zone_id in active]
                    or [zone.zone_id for zone in candidates])

        zones = tracker._matching_zones(det)
        if threshold is None:
            return zones
        fallback = threshold.get(det.object_type, 0.0) if isinstance(threshold, Mapping) else threshold
        if tracker.zones is None:
            return zones if det.confidence >= fallback else []
        return [zone.zone_id for zone in tracker.zones if zone.zone_id in zones
                and det.confidence >= (zone_confidence(zone) if zone.sensitivity is not None else fallback)
                and (zone.object_types is None or det.object_type in zone.object_types)]

    def object_reports(self, tracker: SmartDetectTracker, detections: list[OnvifDetection], *, wall_ms: int, stream_ms: int,
                       clock_epoch=None, confidence_threshold: float | Mapping[str, float] | None = None):
        wall, stream, epoch = wall_ms, stream_ms, clock_epoch
        reports = self.finish_objects(tracker) if frame_clock_changed(self.object_clocks, wall, stream, epoch) else []
        self.object_clocks = wall, stream, epoch
        entering = not self.objects
        observed = []
        for det in detections:
            if (tid := det.source_object_id) is None or not (zones := self.object_zones(tracker, det, confidence_threshold)):
                continue
            tr = self.objects.get(tid) or OnvifTrack(tid, det.object_type, det.vehicle_type, det.box_norm,
                                                  det.box_1000, det.confidence, wall, wall, confirmed=True)
            changed_class = tr.object_type != det.object_type
            tr.object_type, tr.vehicle_type = det.object_type, det.vehicle_type
            tr.box_norm, tr.box_1000, tr.confidence, tr.zones = det.box_norm, det.box_1000, det.confidence, zones
            tr.last_seen_ms = wall
            tr.reported_streams = {stamp for stamp in tr.reported_streams if stream - stamp <= BACKFILL_MS}
            tr.reported_streams.add(stream)
            if changed_class or not tr.best_wall_ms or tr.confidence > tr.best_conf:
                tr.capture_best(b"", wall_ms=wall, stream_ms=stream)
            self.objects[tid] = tr
            observed.append(tr)
        if observed:
            self.object_empty_until = None
            if tracker._camera_interval is not None:
                tracker._camera_interval.published_smart = True
            reports.append(tracker._build_payload("enter" if entering else "moving", observed, wall_ms=wall, stream_ms=stream))
        elif self.objects:
            self.object_empty_until = self.object_empty_until or max(tr.last_seen_ms for tr in self.objects.values()) + 250
            active = self.object_rules_active and any(self.object_classes.values())
            if not active and wall >= self.object_empty_until:
                reports.extend(self.finish_objects(tracker, (wall, stream)))
        return reports

    def historical_reports(
        self, tracker: SmartDetectTracker, detections: list[OnvifDetection], *,
        wall_ms: int, stream_ms: int, clock_epoch=None,
    ):
        # A camera can qualify a vehicle after observing its earlier boxes.
        # Late descriptors may extend an open event, but cannot open or close one.
        if not self.objects or self.object_clocks is None:
            return []
        live_wall, live_stream, epoch = self.object_clocks
        if epoch is not clock_epoch or not 0 < live_stream - stream_ms <= BACKFILL_MS:
            return []
        if self.object_closed_clock is not None:
            closed_stream, closed_epoch = self.object_closed_clock
            if closed_epoch is epoch and stream_ms <= closed_stream:
                return []
        samples = []
        for det in detections:
            track = self.objects.get(det.source_object_id)
            if (track is None or track.object_type != det.object_type or stream_ms in track.reported_streams
                    or not (zones := self.object_zones(tracker, det, None))):
                continue
            track.reported_streams.add(stream_ms)
            track.first_seen_ms = min(track.first_seen_ms, wall_ms)
            sample = replace(track, box_norm=det.box_norm, box_1000=det.box_1000,
                             confidence=det.confidence, zones=zones)
            if det.confidence > track.best_conf:
                track.best_conf = det.confidence
                track.best_wall_ms, track.best_stream_ms = wall_ms, stream_ms
                track.best_box_norm, track.best_box_1000 = det.box_norm, det.box_1000
                track.best_frame_bytes, track.best_crop = b"", None
            samples.append(sample)
        if not samples:
            return []
        published_boxes, last_moving_ms = tracker._published_boxes, tracker._last_moving_ms
        try:
            payload = tracker._build_payload("moving", samples, wall_ms=live_wall, stream_ms=live_stream)
        finally:
            tracker._published_boxes, tracker._last_moving_ms = published_boxes, last_moving_ms
        for descriptor in payload["descriptors"]:
            descriptor["timestamp"] = wall_ms
            descriptor["duration"] = max(500, wall_ms - descriptor["firstShownTimeMs"])
        return [payload]

    def mark_motion_overlap(self, tracker):
        if self.objects and tracker._camera_interval is not None:
            tracker._camera_interval.published_smart = True

    @property
    def regions_ready(self) -> bool:
        return bool(self.region_ids and self.region_ids <= self.region_levels.keys())

    async def sync_motion_rules(self, service, cam, policy):
        if not self.supports(service.config.aiport, "motion_region_events"):
            return
        zones = policy.polygons if (policy and self.motion_enabled(service.config.aiport) and not cam.exclude_zones
                                    and {zone.zone_id for zone in policy.polygons} == set(policy.zone_ids)) else ()
        async with self.settings_lock:
            if zones == self.motion_rule_zones:
                return
            self.region_ids.clear()
            self.region_levels.clear()
            self.region_notices.clear()
            self.region_starts.clear()
            self.property_times = {key: value for key, value in self.property_times.items() if key[0] != REGION_TOPIC}
            accepted = await sync_onvif_motion_rules(cam.stream_url, self.capabilities, zones)
            self.motion_rule_zones = zones if accepted or not zones else None
            if accepted:
                self.region_ids.update(zone.zone_id for zone in zones)
                self.rule_resync.set()

    async def reset_rules(self, _state, _stamp):
        self.object_classes.clear()
        self.region_levels.clear()
        self.region_notices.clear()
        self.region_starts.clear()
        self.region_source_active = False
        self.property_times.clear()

    @staticmethod
    def object_classes_from_message(msg: Element) -> frozenset[str] | None:
        classes = [item.getAttribute("Value") for data in _children(msg, "Data", SCHEMA)
                   for item in _children(data, "SimpleItem", SCHEMA)
                   if item.getAttribute("Name") == "ClassTypes"]
        return frozenset(classes[0].split()) if len(classes) == 1 else None

    async def observe_rule_messages(self, reply: Element, cam):
        for topic, prefix in ((OBJECT_TOPIC, _OBJECT_RULE_PREFIX), (REGION_TOPIC, _MOTION_RULE_PREFIX)):
            if topic not in self.listened_topics:
                continue
            decode_state = self.object_classes_from_message if topic == OBJECT_TOPIC else None
            for identity, value, stamp in _notifications(reply, topic, "", decode_state=decode_state):
                if identity is None:
                    continue
                source = {key: data for part, key, data in identity if part == "Source"}
                analytics = source.get("AnalyticsConfiguration", source.get("VideoAnalyticsConfigurationToken"))
                if analytics and self.capabilities and self.capabilities.profile and analytics != self.capabilities.profile.analytics_token:
                    continue
                name = source.get("RuleName", source.get("Rule", ""))
                suffix = name.removeprefix(prefix)
                if not name.startswith(prefix) or not suffix.isdecimal():
                    continue
                zone = int(suffix)
                key = topic, zone
                if stamp is not None and stamp < self.property_times.get(key, -1):
                    continue
                if stamp is not None:
                    self.property_times[key] = stamp
                if topic == OBJECT_TOPIC:
                    if isinstance(value, frozenset):
                        self.object_classes[zone] = frozenset(OBJECT_TYPES[k.lower()] for k in value if k.lower() in OBJECT_TYPES)
                    else:
                        self.object_classes.pop(zone, None)
                elif zone in self.region_ids:
                    if isinstance(value, bool):
                        # Duplicate property values carry no new transition.
                        if self.region_levels.get(zone) != value:
                            if len(self.region_notices) == self.region_notices.maxlen:
                                self.region_levels.clear()
                                self.region_notices.clear()
                                self.region_starts.clear()
                                self.rule_resync.set()
                                continue
                            self.region_levels[zone] = value
                            self.region_notices.append((zone, value, stamp))
                    else:
                        self.region_levels.pop(zone, None)
                        self.region_starts.pop(zone, None)
        if cam.motion_video is not None and self.regions_ready:
            cam.motion_video.motion_changed.set()

    def start_rule_listener(self, cam, config):
        topics = tuple(topic for feature, topic in (("object_events", OBJECT_TOPIC), ("motion_region_events", REGION_TOPIC))
                       if self.supports(config, feature))
        self.listened_topics = topics
        if not topics:
            return None
        stream = URL(cam.stream_url)
        endpoint = self.capabilities.services.get(EVENTS)
        if endpoint is None:
            return None

        async def resolve(_session):
            return endpoint

        async def messages(reply):
            await self.observe_rule_messages(reply, cam)

        return asyncio.create_task(listen_motion(resolve, self.reset_rules, username=stream.user or "",
                                                  password=stream.password or "", property_topics=topics, on_messages=messages, resync=self.rule_resync))

    def region_reports(self, service, cam, policy, wall, stream):
        if not self.regions_ready or cam.relay is None:
            return []
        if not self.region_source_active:
            cam.basic_motion.end_local()
            cam.basic_motion.begin(None)
            self.region_source_active = True
        reports = []
        pending = deque(maxlen=self.region_notices.maxlen)
        relay = cam.relay
        while self.region_notices:
            zone, active, stamp = self.region_notices.popleft()
            at = metadata_stream_time(service, relay, stamp) if stamp is not None else stream
            if at is None or at > stream:
                pending.append((zone, active, stamp))
                continue
            edge_wall = wall - (stream - at)
            if at < 0 or stream - at > 60_000 or zone not in policy.zone_ids:
                self.region_starts.pop(zone, None)
                continue
            if active:
                self.region_starts[zone] = (edge_wall, at)
            elif (start := self.region_starts.pop(zone, None)) is not None and start[1] <= at:
                interval = MotionSample(b"", edge_wall, at, max(1, edge_wall - start[0]))
                if (service.config.aiport.ordinary_motion_events == "auto" and self.history
                        and self.history.overlaps(interval, cam.tracker)):
                    continue
                reports.append(MotionIntervalReport(BasicMotionPolicy((zone,), policy.start_ms, policy.stop_ms),
                    cam.tracker._motion_edge("start", *start), cam.tracker._motion_edge("stop", edge_wall, at)))
        self.region_notices = pending
        return reports

    async def run(self, service: AiPortService, cam: PairedCameraState, emit) -> None:
        cells = self.uses_motion_cells(service.config.aiport)
        self.history = SmartMotionHistory()
        if cam.tracker is not None and cam.tracker._event_open:
            self.history.started = cam.tracker._event_started_ms
        listener = None
        try:
            await self.sync_motion_rules(service, cam, service._motion_policies.get(normalize_camera_id(cam.device_id)))
            listener = self.start_rule_listener(cam, service.config.aiport)
            if self.inference_active:
                if (await self._analyze_metadata(service, cam, emit)) is not True or not service._camera_active(cam):
                    return
                self._release_detector(cam)
            while service._camera_active(cam):
                async with contextlib.AsyncExitStack() as recovery:
                    can_recover = self.can_infer(service.config.aiport, cam)
                    if not cells and not can_recover:
                        await service._analyze_camera_loop(cam)
                        return
                    feed = MotionCellFeed()
                    self.motion_feed = feed if cells else None
                    if can_recover:
                        reader = asyncio.create_task(feed.read(service, cam, recovery=recovery))
                    else:
                        reader = asyncio.create_task(feed.read(service, cam))
                    local = asyncio.create_task(
                        service._analyze_camera_loop(cam)
                    )
                    try:
                        done, _ = await asyncio.wait((local, reader), return_when=asyncio.FIRST_COMPLETED)
                        if local in done:
                            await local
                            return
                        try:
                            recovered = reader.result()
                        except Exception as exc:
                            LOG.warning("ONVIF metadata reader for %s failed (%s)", cam.device_id, type(exc).__name__)
                            await local
                            return
                        if recovered is None:
                            await local
                            return
                    finally:
                        local.cancel()
                        reader.cancel()
                        await asyncio.gather(local, reader, return_exceptions=True)
                        self.motion_cells_active = False
                        self.motion_feed = None
                        cam.basic_motion.end_local()
                    if not service._camera_active(cam):
                        return
                    if not self.can_infer(service.config.aiport, cam):
                        continue
                    self.inference_active = True
                    LOG.info("Resuming ONVIF object detection for %s", cam.device_id)
                    # The recovery stack owns the live metadata stream until it ends.
                    if (await self._analyze_metadata(service, cam, emit, recovered=recovered)) is not True:
                        return
                    if not service._camera_active(cam):
                        return
                    self._release_detector(cam)
        finally:
            if listener is not None:
                listener.cancel()
                await join_cancelled_task(listener)
            self.history = None
            self.motion_feed = None
            self.listened_topics = ()
            await self.reset_rules(None, None)

    def _release_detector(self, cam: PairedCameraState) -> None:
        LOG.info("Using Keystone detection for %s; camera analytics cannot supply the requested features", cam.device_id)
        self.inference_active = False
        cam.basic_motion.clear()

    async def _analyze_metadata(self, service: AiPortService, cam: PairedCameraState, emit, *, recovered=None) -> bool:
        """Use camera metadata with the existing motion and smart detection tracker."""
        assert cam.tracker is not None
        last_metadata = 0.0
        last_stream = -1
        generation = None
        recording_relay = None
        clock_epoch = object()
        assert self.capabilities is not None
        image_refs = self.supports(service.config.aiport, "detection_images")
        snapshots = self.supports(service.config.aiport, "snapshots")
        motion_cells = self.uses_motion_cells(service.config.aiport)
        async with contextlib.AsyncExitStack() as stack:
            # Close a previous local episode before the camera supplies its own objects.
            if cam.tracker._event_open and cam.tracker._last_frame_clocks is not None:
                wall, stream, _ = cam.tracker._last_frame_clocks
                await emit(cam.tracker._close_event(wall_ms=wall, stream_ms=stream))
            cam.tracker._tracks.clear()

            async def finish_objects():
                for report in self.finish_objects(cam.tracker):
                    if service._camera_active(cam):
                        await emit(report)

            stack.push_async_callback(finish_objects)
            polygon_samples = deque(maxlen=32)
            cell_feed = MotionCellFeed()
            history = self.history
            assert history is not None
            use_local_polygons = service.config.aiport.ordinary_motion_events in (True, "auto")
            sampler_task = None
            snapshot_task = None
            alarm_preview = False

            stack.callback(setattr, self, "motion_cells_active", False)

            async def stop_sampler() -> None:
                nonlocal sampler_task
                if sampler_task is not None:
                    sampler_task.cancel()
                    await join_cancelled_task(sampler_task)
                    sampler_task = None
                    self.polygon_samples = None

            async def stop_snapshot() -> None:
                nonlocal snapshot_task
                if snapshot_task is not None:
                    snapshot_task.cancel()
                    await join_cancelled_task(snapshot_task)
                    snapshot_task = None

            async def reset_spatial_motion() -> None:
                self.motion_cells_active = False
                cell_feed.reset()
                await stop_snapshot()
                polygon_samples.clear()
                cam.basic_motion.end_local()

            async def request_preview(sample: MotionSample, policy_since: int, generation: int) -> None:
                jpeg = await service._capture_source_snapshot(cam)
                if (jpeg and (self.motion_cells_active or self.regions_ready or alarm_preview) and cam.relay is not None and cam.relay.restarts == generation
                        and cam.basic_policy_since_ms == policy_since and service._camera_active(cam)):
                    # ONVIF snapshots have no capture clock. Use the request's recording
                    # timestamp as an estimate while keeping motion event clocks unchanged.
                    cam.basic_motion.observe(replace(sample, jpeg=jpeg))

            async def drain_polygons(wall: int, stream: int, generation: int) -> None:
                nonlocal snapshot_task
                policy = service._motion_policies.get(normalize_camera_id(cam.device_id))
                if policy is None:
                    return
                if self.regions_ready:
                    if snapshots and any(self.region_levels.values()) and not cam.basic_motion.pending and (snapshot_task is None or snapshot_task.done()):
                        snapshot_task = asyncio.create_task(request_preview(MotionSample(b"", wall, stream, 250), cam.basic_policy_since_ms, generation))
                    for report in self.region_reports(service, cam, policy, wall, stream):
                        await emit(report)
                    return
                samples = (cell_feed.drain(cam, stream, generation) if self.motion_cells_active
                           else due_polygon_samples(polygon_samples, cam, stream, generation))
                for sample, zones in samples:
                    if ((self.motion_cells_active) and snapshots and zones and not cam.basic_motion.pending
                            and (snapshot_task is None or snapshot_task.done())):
                        snapshot_task = asyncio.create_task(request_preview(sample, cam.basic_policy_since_ms, generation))
                    await emit(MotionReport(policy, sample, zones))

            async def metadata_batches():
                if recovered is not None:
                    source, first = recovered
                    yield first
                    async for batch in source:
                        yield batch
                else:
                    async with contextlib.aclosing(aligned_metadata_frames(service, cam)) as source:
                        async for batch in source:
                            yield batch

            source = await stack.enter_async_context(contextlib.aclosing(metadata_batches()))
            images = None
            if image_refs:
                session = await stack.enter_async_context(_camera_session())
                images = MetadataImages(session, cam.stream_url, self.capabilities)
            stack.push_async_callback(stop_sampler)
            stack.push_async_callback(stop_snapshot)
            async for batch in source:
                if batch is None:
                    return True
                relay, relay_generation, aligned = batch
                if recording_relay is not relay or generation != relay_generation:
                    recording_relay = relay
                    generation = relay_generation
                    clock_epoch = object()
                    last_stream = -1
                    last_metadata = 0.0
                    history.clear()
                    polygon_samples.clear()
                    await reset_spatial_motion()
                policy = service._motion_policies.get(normalize_camera_id(cam.device_id))
                needs_grid = use_local_polygons and needs_spatial_motion(cam, policy)
                alarm_preview = bool(
                    use_local_polygons and policy and not needs_grid and cam.current_motion_level is not None and snapshots
                )
                wants_grid = needs_grid and motion_cells and not self.regions_ready
                observations = []
                for wall_ms, stream_ms, detections, grid in aligned:
                    if wants_grid and grid is not None and cell_feed.add(service, cam, relay, generation, wall_ms, stream_ms, grid, policy):
                        if not self.motion_cells_active:
                            await stop_sampler()
                            polygon_samples.clear()
                            cam.basic_motion.end_local()
                            self.motion_cells_active = True
                            LOG.info("Using ONVIF motion cells for %s", cam.device_id)
                    if detections is not None and stream_ms > last_stream:
                        last_stream = stream_ms
                        observations.append((wall_ms, stream_ms, detections, False))
                    elif detections and 0 < last_stream - stream_ms <= BACKFILL_MS:
                        observations.append((wall_ms, stream_ms, detections, True))
                if not needs_grid or self.regions_ready:
                    await stop_sampler()
                    if self.motion_cells_active:
                        await reset_spatial_motion()
                elif not wants_grid or cell_feed.expired or (self.motion_cells_active and not cell_feed.fresh(cam)):
                    if self.motion_cells_active:
                        await reset_spatial_motion()
                        LOG.info("ONVIF motion cells unavailable for %s; sampling video", cam.device_id)
                    if sampler_task is None or sampler_task.done():
                        self.polygon_samples = polygon_samples
                        sampler_task = asyncio.create_task(service._analyze_camera_loop(cam))
                if not observations and relay.last_video_wall_clock_ms:
                    observations.append((relay.last_video_wall_clock_ms, relay.last_video_stream_clock_ms, None, False))
                for wall, stream, detections, historical in observations:
                    if historical:
                        for report in self.historical_reports(cam.tracker, detections, wall_ms=wall, stream_ms=stream,
                                                              clock_epoch=clock_epoch):
                            await emit(report)
                        if images is not None and image_refs:
                            await images.cache(self.objects.values(), detections, wall)
                        continue
                    read_wall, _, now_mono = service._motion_clocks(cam)
                    delay_ms = max(0, read_wall - wall)
                    was_active = cam.tracker.camera_motion is True
                    await service._apply_motion_edges(
                        cam, wall_ms=wall, stream_ms=stream, frame_mono_ms=now_mono - delay_ms,
                        read_mono_ms=now_mono, clock_epoch=clock_epoch, observe_frame=False,
                    )
                    if (alarm_preview and not was_active and cam.tracker.camera_motion is True
                            and (snapshot_task is None or snapshot_task.done())):
                        snapshot_task = asyncio.create_task(request_preview(
                            MotionSample(b"", wall, stream, 250), cam.basic_policy_since_ms, generation,
                        ))
                    if detections is not None:
                        last_metadata = time.monotonic()
                    elif ((self.object_rules_active and any(self.object_classes.values()))
                          or ((not last_metadata or time.monotonic() - last_metadata <= 2.5)
                              and not self.object_hold_due(wall, stream, clock_epoch))):
                        if use_local_polygons:
                            await drain_polygons(wall, stream, generation)
                        continue
                    for report in self.object_reports(cam.tracker, detections or [], wall_ms=wall, stream_ms=stream, clock_epoch=clock_epoch,
                                                      confidence_threshold=self.confidence_threshold(service, cam)):
                        await emit(report)
                    if use_local_polygons:
                        await drain_polygons(wall, stream, generation)
                    if images is not None and image_refs and detections:
                        await images.cache(self.objects.values(), detections, wall)
        return False
