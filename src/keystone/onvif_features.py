"""Resolve features of the identity-verified ONVIF profile used by Protect."""
from __future__ import annotations

import asyncio
import logging
import math
from contextlib import suppress
from dataclasses import dataclass, field
from xml.dom.minidom import Element, parseString
from xml.sax.saxutils import escape, quoteattr

import aiohttp
from yarl import URL

from .aiport_detector import SmartZone
from .onvif_discovery import discover_events
from .onvif_events import (
    _MOTION,
    ANALYTICS,
    EVENTS,
    MEDIA,
    MEDIA2,
    OBJECT_TOPIC,
    REGION_TOPIC,
    SCHEMA,
    _advertised,
    _bindings,
    _camera_session,
    _child,
    _children,
    _Client,
    _Endpoint,
    _ProtocolError,
    _text,
    onvif_endpoint_url,
)
from .onvif_substream import _get_stream_uri_body, _same_stream_target

LOG = logging.getLogger(__name__)

OBJECT_TYPES = {
    "human": "person", "person": "person", "vehicle": "vehicle", "car": "vehicle",
    "truck": "vehicle", "bus": "vehicle", "motorcycle": "vehicle", "animal": "animal",
}


@dataclass(frozen=True)
class OnvifProfile:
    namespace: str
    endpoint: URL
    token: str
    analytics_token: str
    metadata: bool


@dataclass(frozen=True)
class OnvifCapabilities:
    services: dict[str, URL] = field(default_factory=dict)
    profile: OnvifProfile | None = None
    object_types: frozenset[str] = frozenset()
    motion_cells: bool = False
    image_refs: bool = False
    snapshot_uri: URL | None = None
    event_topics: frozenset[str] = frozenset()

    @property
    def feature_map(self) -> dict[str, bool]:
        metadata = bool(self.profile and self.profile.metadata)
        return {
            "smart_detection": metadata and bool(self.object_types),
            "motion_cells": metadata and self.motion_cells,
            "detection_images": metadata and self.image_refs,
            "snapshots": self.snapshot_uri is not None,
            "motion_alarm": bool(self.event_topics.intersection(_MOTION)),
            "object_events": bool(self.profile and self.profile.analytics_token and OBJECT_TOPIC in self.event_topics),
            "motion_region_events": bool(self.profile and self.profile.analytics_token and REGION_TOPIC in self.event_topics),
        }


def _uri(reply: Element, namespace: str) -> str:
    return _text(_child(reply, "Uri", namespace, SCHEMA) or
                 _child(_child(reply, "MediaUri", namespace), "Uri", SCHEMA))


def zone_confidence(zone: SmartZone) -> float | None:
    return (1000 - 9 * zone.sensitivity) / 1000 if zone.sensitivity is not None else None


def _stream_uri_fields(namespace: str, token: str) -> str:
    body = parseString(_get_stream_uri_body(namespace, token)).documentElement
    return "".join(
        child.toxml() if child.namespaceURI != namespace else
        child.toxml().replace("<" + child.tagName, "<" + child.tagName + f' xmlns="{namespace}"', 1)
        for child in body.childNodes if isinstance(child, Element)
    )


async def discover_services(session: aiohttp.ClientSession, stream: URL, mac: str) -> dict[str, URL]:
    return await discover_events(session, stream, mac, services_only=True)


async def paired_profile(client: _Client, stream: URL, services: dict[str, URL]) -> OnvifProfile | None:
    """Match the advertised RTSP path to the paired stream, preferring Media2."""
    for namespace in (MEDIA2, MEDIA):
        if namespace not in services:
            continue
        endpoint = _Endpoint(services[namespace])
        matches: list[tuple[bool, OnvifProfile]] = []
        try:
            profiles = await client.call(
                endpoint, "GetProfiles", "<rpc:Type>All</rpc:Type>" if namespace == MEDIA2 else "",
                namespace=namespace, timeout=2,
            )
            for profile in _children(profiles, "Profiles", namespace):
                token = profile.getAttribute("token")
                if not token:
                    continue
                try:
                    reply = await client.call(
                        endpoint, "GetStreamUri", _stream_uri_fields(namespace, token),
                        namespace=namespace, timeout=2,
                    )
                    advertised = URL(_uri(reply, namespace))
                except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
                    continue
                if advertised.host != stream.host or not _same_stream_target(
                    str(advertised.with_port(stream.port)), str(stream),
                ):
                    continue
                configs = _child(profile, "Configurations", MEDIA2) if namespace == MEDIA2 else profile
                analytics = _child(configs, "Analytics", MEDIA2) if namespace == MEDIA2 else _child(configs, "VideoAnalyticsConfiguration", SCHEMA)
                metadata = _child(configs, "Metadata", MEDIA2) if namespace == MEDIA2 else _child(configs, "MetadataConfiguration", SCHEMA)
                matches.append((_same_stream_target(str(advertised), str(stream)), OnvifProfile(
                    namespace, endpoint.url, token, analytics.getAttribute("token") if analytics else "",
                    metadata is not None and _text(_child(metadata, "Analytics", SCHEMA)).lower() != "false",
                )))
        except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
            continue
        # Protect can connect through a different local RTSP port. A unique
        # same-host/path profile is safe; never guess between multiple profiles.
        candidates = [profile for exact, profile in matches if exact] or [profile for _, profile in matches]
        if len(candidates) == 1:
            return candidates[0]
    return None


async def snapshot_uri(client: _Client, profile: OnvifProfile, services: dict[str, URL]) -> URL | None:
    try:
        reply = await client.call(_Endpoint(profile.endpoint), "GetSnapshotUri",
                                  f"<rpc:ProfileToken>{escape(profile.token)}</rpc:ProfileToken>",
                                  namespace=profile.namespace, timeout=2)
        uri = onvif_endpoint_url(_uri(reply, profile.namespace))
        return uri if uri.origin() in {url.origin() for url in services.values()} else None
    except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
        return None


async def _metadata_capabilities(client: _Client, endpoint: _Endpoint) -> tuple[frozenset[str], bool, bool]:
    reply = await client.call(endpoint, "GetSupportedMetadata", timeout=2)
    classes = set()
    for obj in reply.getElementsByTagNameNS(SCHEMA, "Object"):
        if not obj.getElementsByTagNameNS(SCHEMA, "BoundingBox"):
            continue
        for classification in obj.getElementsByTagNameNS(SCHEMA, "Class"):
            for node in classification.getElementsByTagNameNS(SCHEMA, "Type"):
                if kind := OBJECT_TYPES.get(_text(node).lower()):
                    classes.add(kind)
    return (
        frozenset(classes), bool(reply.getElementsByTagNameNS(SCHEMA, "MotionInCells")),
        bool(reply.getElementsByTagNameNS(SCHEMA, "ImageRef") or reply.getElementsByTagNameNS(SCHEMA, "Image")),
    )


async def discover_onvif_capabilities(stream_url: str, mac: str) -> OnvifCapabilities:
    """Query read-only capabilities; unavailable features retain Keystone's fallback."""
    try:
        stream = URL(stream_url)
        async with _camera_session() as session:
            async with asyncio.timeout(10):
                services = await discover_services(session, stream, mac)
                services = {name: url for name, url in services.items() if url.host == stream.host}
                client = _Client(session, stream.user or "", stream.password or "", challenge=True)
                profile = await paired_profile(client, stream, services)
                object_types, cells, images = frozenset(), False, False
                preview = None
                if profile and profile.metadata and ANALYTICS in services:
                    endpoint = _Endpoint(services[ANALYTICS])
                    with suppress(aiohttp.ClientError, OSError, TimeoutError, _ProtocolError):
                        object_types, cells, images = await _metadata_capabilities(client, endpoint)
                    if not profile.analytics_token:
                        object_types = frozenset()
                if profile:
                    preview = await snapshot_uri(client, profile, services)
                topics = frozenset()
                if profile and EVENTS in services:
                    with suppress(aiohttp.ClientError, OSError, TimeoutError, _ProtocolError):
                        reply = await client.call(_Endpoint(services[EVENTS]), "GetEventProperties", timeout=2)
                        topics = frozenset(_advertised(reply, (*_MOTION, OBJECT_TOPIC, REGION_TOPIC)))
                return OnvifCapabilities(services, profile, object_types, cells, images, preview, topics)
    except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
        return OnvifCapabilities()


# Rule names identify only those managed by this client; other camera rules
# remain independently configurable.
_OBJECT_RULE_PREFIX = "keystone-object-"
_MOTION_RULE_PREFIX = "keystone-motion-"
_OBJECT_CLASSES = {"person": "Human", "vehicle": "Vehicle", "animal": "Animal"}
_FULL_FRAME = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]


def _rule_type(node: Element, attribute: str, rule_type: str) -> bool:
    prefix, _, local = node.getAttribute(attribute).rpartition(":")
    binding = f"xmlns:{prefix}" if prefix else "xmlns"
    return local == rule_type and _bindings(node).get(binding) == SCHEMA


def _object_rule_fields(
    zones: list[SmartZone] | None, enabled: set[str], *, field_polygon: bool = True,
    confidence_scale: float = 1.0, class_labels: dict[str, set[str]] | None = None,
) -> dict[str, str]:
    desired = {}
    for zone in zones if zones is not None else [SmartZone(1, _FULL_FRAME)]:
        types = enabled if zone.object_types is None else enabled & zone.object_types
        classes = " ".join(sorted({label for kind in types for label in
                                   (class_labels or {}).get(kind, {_OBJECT_CLASSES[kind]} if kind in _OBJECT_CLASSES else set())}))
        if not classes:
            continue
        polygon = zone.polygon if len(zone.polygon) >= 3 else _FULL_FRAME
        if not all(math.isfinite(value) and 0 <= value <= 1000 for point in polygon for value in point):
            raise ValueError("Invalid Protect smart detection polygon")
        confidence = zone_confidence(zone)
        if confidence is None:
            # If any active zone lacks a confidence setting, leave the complete
            # scene available to Keystone for its own per-zone filtering.
            return {}
        points = "".join(f'<tt:Point x="{x / 500 - 1:.9g}" y="{1 - y / 500:.9g}"/>' for x, y in polygon)
        name = f"{_OBJECT_RULE_PREFIX}{zone.zone_id}"
        field = f'<tt:ElementItem Name="Field"><tt:Polygon>{points}</tt:Polygon></tt:ElementItem>' if field_polygon else ""
        desired[name] = (
            f'<rpc:Rule Name={quoteattr(name)} Type="tt:ObjectDetection"><tt:Parameters>'
            f'<tt:SimpleItem Name="ClassFilter" Value={quoteattr(classes)}/>'
            f'<tt:SimpleItem Name="ConfidenceLevel" Value="{confidence * confidence_scale:.9g}"/>'
            f"{field}"
            '</tt:Parameters></rpc:Rule>'
        )
    return desired


async def _sync_rules(
    stream_url: str, capabilities: OnvifCapabilities, desired: dict[str, str], *,
    prefix: str, rule_type: str, simple_required: set[str], fields_required: set[str],
    fallback_desired: dict[str, str] | None = None,
    object_settings: tuple[list[SmartZone] | None, set[str]] | None = None,
) -> bool:
    """Return whether the camera accepted all requested managed rules."""
    profile = capabilities.profile
    endpoint_url = capabilities.services.get(ANALYTICS)
    if not profile or not profile.analytics_token or endpoint_url is None:
        return False
    try:
        stream = URL(stream_url)
        token = f"<rpc:ConfigurationToken>{escape(profile.analytics_token)}</rpc:ConfigurationToken>"
        endpoint = _Endpoint(endpoint_url)
        async with _camera_session() as session, asyncio.timeout(8):
            client = _Client(session, stream.user or "", stream.password or "", challenge=True)
            try:
                supported = await client.call(endpoint, "GetSupportedRules", token, namespace=ANALYTICS, timeout=2)
            except _ProtocolError:
                return False
            field_polygon = True
            for description in supported.getElementsByTagNameNS(SCHEMA, "RuleDescription"):
                if not _rule_type(description, "Name", rule_type):
                    continue
                parameters = _child(description, "Parameters", SCHEMA)
                simple = {item.getAttribute("Name") for item in _children(parameters, "SimpleItemDescription", SCHEMA)}
                fields = {item.getAttribute("Name") for item in _children(parameters, "ElementItemDescription", SCHEMA)}
                if simple_required <= simple:
                    if fields_required <= fields:
                        break
                    if fallback_desired is not None:
                        desired = fallback_desired
                        field_polygon = False
                        break
            else:
                return False
            if object_settings is not None and desired:
                # ONVIF devices advertise the supported confidence range and class labels.
                # In particular, both 0–1 and 0–100 ranges are used by cameras.
                with suppress(aiohttp.ClientError, OSError, TimeoutError, _ProtocolError, ValueError):
                    options = await client.call(endpoint, "GetRuleOptions", token + "<rpc:RuleType>tt:ObjectDetection</rpc:RuleType>",
                                                namespace=ANALYTICS, timeout=2)
                    scale, labels = 1.0, {}
                    for option in options.getElementsByTagNameNS(ANALYTICS, "RuleOptions"):
                        if option.getAttribute("Name") == "ConfidenceLevel":
                            bounds = _child(option, "FloatRange", SCHEMA)
                            upper = _text(_child(bounds, "Max", SCHEMA))
                            if upper and float(upper) in (1.0, 100.0):
                                scale = float(upper)
                        elif option.getAttribute("Name") == "ClassFilter":
                            for label in _text(_child(option, "StringList", SCHEMA)).split():
                                if kind := OBJECT_TYPES.get(label.lower()):
                                    labels.setdefault(kind, set()).add(label)
                    zones, enabled = object_settings
                    if labels and not enabled <= labels.keys():
                        return False
                    desired = _object_rule_fields(zones, enabled, field_polygon=field_polygon,
                                                  confidence_scale=scale, class_labels=labels)
            current = await client.call(endpoint, "GetRules", token, namespace=ANALYTICS, timeout=2)
            owned = {
                rule.getAttribute("Name") for rule in _children(current, "Rule", ANALYTICS)
                if _rule_type(rule, "Type", rule_type) and rule.getAttribute("Name").startswith(prefix)
            }
            for operation, names in (
                ("ModifyRules", sorted(owned & desired.keys())),
                ("DeleteRules", sorted(owned - desired.keys())),
                ("CreateRules", sorted(desired.keys() - owned)),
            ):
                if not names:
                    continue
                fields = "".join(
                    desired[name] if operation != "DeleteRules" else f"<rpc:RuleName>{escape(name)}</rpc:RuleName>"
                    for name in names
                )
                await client.call(endpoint, operation, token + fields, namespace=ANALYTICS, timeout=2)
            return bool(desired)
    except (aiohttp.ClientError, OSError, TimeoutError, ValueError) as exc:
        LOG.warning("ONVIF %s settings synchronization failed (%s)", rule_type, type(exc).__name__)
        return False


async def sync_onvif_object_rules(stream_url, capabilities, zones, enabled) -> bool:
    try:
        desired = _object_rule_fields(zones, enabled & capabilities.object_types)
        fallback = (_object_rule_fields(zones, enabled & capabilities.object_types, field_polygon=False)
                    if zones is None or all(len(z.polygon) < 3 or set(z.polygon) == set(_FULL_FRAME) for z in zones) else None)
    except ValueError:
        return False
    return await _sync_rules(stream_url, capabilities, desired, prefix=_OBJECT_RULE_PREFIX,
                             rule_type="ObjectDetection", simple_required={"ClassFilter", "ConfidenceLevel"},
                             fields_required={"Field"}, fallback_desired=fallback,
                             object_settings=(zones, enabled & capabilities.object_types))


async def sync_onvif_motion_rules(stream_url, capabilities, zones: tuple[SmartZone, ...]) -> bool:
    desired = {}
    for zone in zones:
        name = f"{_MOTION_RULE_PREFIX}{zone.zone_id}"
        points = "".join(f'<tt:Point x="{x / 500 - 1:.9g}" y="{1 - y / 500:.9g}"/>' for x, y in zone.polygon)
        sensitivity = f' Sensitivity="{zone.sensitivity / 100:.9g}"' if zone.sensitivity is not None else ""
        desired[name] = (
            f'<rpc:Rule Name="{name}" Type="tt:MotionRegionDetector"><tt:Parameters>'
            '<tt:ElementItem Name="MotionRegion"><axt:MotionRegionConfig xmlns:axt="http://www.onvif.org/ver20/analytics"'
            f' Armed="true"{sensitivity}><axt:Polygon>{points}</axt:Polygon></axt:MotionRegionConfig>'
            '</tt:ElementItem></tt:Parameters></rpc:Rule>'
        )
    return await _sync_rules(stream_url, capabilities, desired, prefix=_MOTION_RULE_PREFIX,
                             rule_type="MotionRegionDetector", simple_required=set(), fields_required={"MotionRegion"})
