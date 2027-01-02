"""Translate qualified motion intervals into Protect's ordinary motion confirmations."""

import logging
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from io import BytesIO
from typing import Any
from uuid import uuid4

from PIL import Image, ImageOps

from .aiport_detector import MotionGate, SmartDetectTracker, parse_protect_zones, segments_intersect

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class MotionSample:
    jpeg: bytes
    wall_ms: int
    stream_ms: int
    period_ms: float


@dataclass
class _Preview:
    fields: dict[str, Any]
    files: dict[str, bytes]


def _preview(sample: MotionSample) -> _Preview:
    # A binary motion alarm has no object box. Protect uses a centered square
    # for Find Anything and a separate image for the original field of view.
    with Image.open(BytesIO(sample.jpeg)) as source:
        view = source.convert("RGB")
    view.thumbnail((640, 640), Image.Resampling.LANCZOS)
    side = min(360, view.width, view.height)
    tile = ImageOps.fit(view, (side, side), method=Image.Resampling.LANCZOS)
    stem = f"motionsnap_{uuid4().hex}"
    cropped, full = stem + ".jpg", stem + "_fullfov.jpg"
    files = {}
    for name, image in ((cropped, tile), (full, view)):
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=90)
        files[name] = buf.getvalue()
    return _Preview({
        "motionSnapshot": cropped, "motionSnapshotWidth": side, "motionSnapshotHeight": side,
        "motionSnapshotFullFoV": full, "motionSnapshotFullFoVWidth": view.width,
        "motionSnapshotFullFoVHeight": view.height,
        "clockBestWall": sample.wall_ms, "clockBestMonotonic": sample.stream_ms,
    }, files)


@dataclass(frozen=True)
class BasicMotionPolicy:
    zone_ids: tuple[int, ...]
    start_ms: int = 0
    stop_ms: int = 0
    local_thresholds: tuple[tuple[int, float], ...] = ()
    polygons: tuple[tuple[int, tuple[tuple[float, float], ...]], ...] = ()

    @classmethod
    def from_settings(cls, payload: dict[str, Any], zone_ids: tuple[int, ...]) -> "BasicMotionPolicy | None":
        if payload.get("enable") is not True or not zone_ids:
            return None
        start = payload.get("lingerEventStartMSec", 0)
        stop = payload.get("lingerEventStopMSec", 0)
        if type(start) is not int or type(stop) is not int or min(start, stop) < 0:
            return None
        return cls(tuple(sorted(set(zone_ids))), start, stop)

    @classmethod
    def automatic(cls, payload: dict[str, Any], zone_ids: tuple[int, ...], *, camera: bool) -> "BasicMotionPolicy | None":
        polygons = ()
        if not camera:
            polygons = tuple((z.zone_id, tuple(z.polygon)) for z in parse_protect_zones(payload.get("zones"))
                             if z.zone_id not in zone_ids and _valid_motion_polygon(z.polygon))
            zone_ids += tuple(zid for zid, _ in polygons)
        policy = cls.from_settings(payload, zone_ids)
        if policy is None:
            return None
        # Each 25-point increase halves the required motion relative to sensitivity 50.
        zones = payload.get("zones")
        thresholds = tuple(
            (zid, 2 ** ((50 - sensitivity) / 25)) for zid in policy.zone_ids
            if isinstance(zone := zones.get(str(zid)), dict)
            and type(sensitivity := zone.get("sensitivity")) in (int, float) and 0 <= sensitivity <= 100
        ) if isinstance(zones, dict) else ()
        ids = policy.zone_ids if camera else tuple(zid for zid, _ in thresholds)
        polygons = tuple((zid, points) for zid, points in polygons if zid in ids)
        return cls(ids, policy.start_ms, policy.stop_ms, thresholds, polygons) if ids else None


def _valid_motion_polygon(points: list[tuple[float, float]]) -> bool:
    if points and points[0] == points[-1]:
        points = points[:-1]
    if len(points) < 3 or len(set(points)) != len(points) or any(not (0 <= x <= 1000 and 0 <= y <= 1000) for x, y in points):
        return False
    edges = list(zip(points, points[1:] + points[:1], strict=True))
    # Adjacent edges share a vertex, including the closing edge and the first.
    if not sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in edges):
        return False
    for i, edge in enumerate(edges):
        others = edges[i + 2:-1] if i == 0 else edges[i + 2:]
        if any(segments_intersect(*edge, *other) for other in others):
            return False
    return True


def _confirmation(edge: dict[str, Any], delay_ms: int, zones: tuple[int, ...], has_stream: bool) -> dict[str, Any]:
    payload = {**edge, "levels": {str(zone): 1 for zone in zones}}
    keys = ("clockWall", "clockBestWall")
    if has_stream:
        keys += ("clockStream", "clockMonotonic", "clockBestMonotonic")
    for key in keys:
        payload[key] += delay_ms
    return payload


@dataclass
class _Interval:
    start: tuple[int, int]
    last: MotionSample | None  # An explicit level stays active until cleared.
    preview: MotionSample | None = None


class BasicMotionDelivery:
    """One camera's unpublished pairs. The analyzer drains them as its frame clocks advance."""

    def __init__(self) -> None:
        self._started_under: BasicMotionPolicy | None = None
        self._recent: deque[MotionSample] = deque(maxlen=8)  # Short backlog of already sampled camera JPEGs.
        self._first: MotionSample | None = None
        self.local_policy_since_ms = 0
        self._epoch: object | None = None
        self._interrupted = False
        self._previous: MotionSample | None = None
        self._open: dict[int, _Interval] = {}
        self._pending: deque[tuple[dict[str, Any], dict[str, Any], _Preview | None]] = deque()

    def observe(self, sample: MotionSample) -> None:
        self._recent.append(sample)
        if self._started_under is not None and self._first is None:
            self._first = sample
        for interval in self._open.values():
            if interval.preview is None:
                interval.preview = sample

    def _adjacent(self, wall_ms: int, stream_ms: int) -> bool:
        prev = self._previous
        return (prev is not None and 0 <= wall_ms - prev.wall_ms <= 2 * prev.period_ms
                and 0 <= stream_ms - prev.stream_ms <= 2 * prev.period_ms)

    def begin(self, policy: BasicMotionPolicy | None) -> None:
        self._started_under = policy
        self._first = None

    def reset_comparison(self) -> None:
        self._previous = None
        self._open = {z: i for z, i in self._open.items() if i.last is None}

    def observe_frame(self, sample: MotionSample, policy: BasicMotionPolicy, gate: MotionGate,
                      tracker: SmartDetectTracker, epoch: object | None) -> None:
        now = sample.wall_ms, sample.stream_ms
        valid = self._epoch is epoch and self._adjacent(*now)
        self._epoch = epoch
        if tracker.camera_motion is not None:
            self._previous = sample if tracker.camera_motion and not gate.scene_transition else None
            return
        zones = gate.qualified_motion_zones(policy.local_thresholds, tracker.exclude_zones, policy.polygons) if valid else None
        if zones is None:
            self._open.clear()
            self._previous = sample
        else:
            self.update(tracker, policy, tuple(zones), *now, sample, sampled=True)

    def update(
        self, tracker: SmartDetectTracker, policy: BasicMotionPolicy, zones: tuple[int, ...],
        wall_ms: int, stream_ms: int, sample: MotionSample | None = None, *, sampled: bool = False,
    ) -> None:
        """An explicit clear ends motion now. Sampled motion ends at the last positive observation."""
        now = wall_ms, stream_ms
        if self._interrupted and not sampled:
            self._open.clear()  # No intervening samples bridged the interruption.
        self._interrupted = False
        completed = {}
        for zid, interval in self._open.copy().items():
            last = interval.last
            if sampled != (last is not None):
                # Across sources only continuous, still-qualified motion survives.
                if zid not in zones or not self._adjacent(*now) or (last is not None and last is not self._previous):
                    del self._open[zid]
                continue
            end = now
            if last is not None:
                quiet = min(wall_ms - last.wall_ms, stream_ms - last.stream_ms)
                if quiet < policy.stop_ms or (zid in zones and last is self._previous):
                    continue
                end = last.wall_ms, last.stream_ms
            elif zid in zones:
                continue
            del self._open[zid]
            if sampled or (end[0] > interval.start[0] and end[1] >= interval.start[1]):
                completed.setdefault((interval.start, end), (interval.preview, []))[1].append(zid)
        for (first, end), (preview, ids) in completed.items():
            start, stop = tracker.motion_pair(first, end)
            selected = BasicMotionPolicy(tuple(sorted(ids)), policy.start_ms, policy.stop_ms)
            self.begin(selected)
            self._first = preview
            self.enqueue(start, stop, selected, sample)
        self._previous = sample if sampled else None
        for zid in zones:
            if interval := self._open.get(zid):
                interval.last = self._previous
            else:
                self._open[zid] = _Interval(now, self._previous, self._previous)

    def clear(self) -> None:
        self.begin(None)
        self._previous = None
        self._open.clear()
        self._recent.clear()
        self._pending.clear()

    def discard_unconfirmed(self, wall_ms: int, stream_ms: int) -> None:
        """Only a comparable sample can continue motion after subscription loss."""
        self.begin(None)
        self._interrupted = True
        if self._previous is None:
            self._open.clear()
        self._recent.clear()
        self._pending = deque(pair for pair in self._pending
                              if pair[1]["clockWall"] <= wall_ms and pair[1]["clockStream"] <= stream_ms)

    @property
    def pending(self) -> bool:
        return bool(self._pending)

    def enqueue(
        self, start: dict[str, Any], stop: dict[str, Any], policy: BasicMotionPolicy | None,
        current: MotionSample | None = None,
    ) -> None:
        started_under, first = self._started_under, self._first
        self.begin(None)
        if policy is None or started_under != policy:
            return
        if stop["clockWall"] - start["clockWall"] < policy.start_ms:
            return  # The sensor cleared before Protect's minimum sustained motion.
        # A completed interval can precede the first media packet after pairing.
        has_stream = bool(start["clockStream"] or stop["clockStream"])
        confirmed_start = _confirmation(start, policy.start_ms, policy.zone_ids, has_stream)
        confirmed_stop = _confirmation(stop, policy.stop_ms, policy.zone_ids, has_stream)
        if confirmed_start["clockStream"] > confirmed_stop["clockStream"]:
            return
        if len(self._pending) >= 64:
            return
        lo, hi = start["clockWall"], stop["clockWall"]
        sample = next((f for f in (first, *self._recent, current) if f and lo <= f.wall_ms <= hi), None)
        # For a pulse entirely between samples, the first scene just after its
        # clear is useful only on the same uninterrupted stream and policy.
        if sample is None and current and 0 <= current.wall_ms - hi <= current.period_ms:
            sample = current
        preview = None
        if sample is not None:
            try:
                preview = _preview(sample)
            except (OSError, ValueError):
                LOG.warning("Could not encode ordinary motion preview")
        self._pending.append((confirmed_start, confirmed_stop, preview))

    def ready(
        self, wall_ms: int, stream_ms: int, put_snapshot: Callable[[str, bytes], None] | None = None,
    ) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
        while self._pending:
            start, stop, preview = self._pending[0]
            if wall_ms < stop["clockWall"] or stream_ms < stop["clockStream"]:
                break
            self._pending.popleft()
            if preview and put_snapshot:
                for name, data in preview.files.items():
                    put_snapshot(name, data)
                # Both edges describe the same captured image. The event clocks
                # still carry the separate confirmation delays requested by Protect.
                start.update(preview.fields)
                stop.update(preview.fields)
            yield start, stop
