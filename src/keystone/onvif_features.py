"""Resolve features of the identity-verified ONVIF profile used by Protect."""
from __future__ import annotations

import asyncio
import logging
import math
from contextlib import suppress
from dataclasses import dataclass, field
from xml.dom.minidom import Element
from xml.sax.saxutils import escape, quoteattr

import aiohttp
from yarl import URL

from .aiport_detector import SmartZone
from .onvif_discovery import discover_services
from .onvif_events import (
    ANALYTICS,
    MEDIA,
    MEDIA2,
    SCHEMA,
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
from .onvif_substream import _get_stream_uri_fields, _same_stream_target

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

    @property
    def feature_map(self) -> dict[str, bool]:
        metadata = bool(self.profile and self.profile.metadata)
        return {
            "smart_detection": metadata and bool(self.object_types),
            "motion_cells": metadata and self.motion_cells,
            "detection_images": metadata and self.image_refs,
            "snapshots": self.snapshot_uri is not None,
        }


def _uri(reply: Element, namespace: str) -> str:
    return _text(_child(reply, "Uri", namespace, SCHEMA) or
                 _child(_child(reply, "MediaUri", namespace), "Uri", SCHEMA))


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
                        endpoint, "GetStreamUri", _get_stream_uri_fields(namespace, token, prefix="rpc:"),
                        namespace=namespace, timeout=2,
                    )
                    advertised = URL(_uri(reply, namespace))
                except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
                    continue
                if advertised.host != stream.host or not _same_stream_target(
                    str(advertised), str(stream), match_port=False,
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
                return OnvifCapabilities(services, profile, object_types, cells, images, preview)
    except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
        return OnvifCapabilities()


# Rule names identify only those managed by this client; other camera rules
# remain independently configurable.
_OBJECT_RULE_PREFIX = "keystone-object-"
_OBJECT_CLASSES = {"person": "Human", "vehicle": "Vehicle", "animal": "Animal"}
_FULL_FRAME = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]


def _object_rule_type(node: Element, attribute: str) -> bool:
    prefix, _, local = node.getAttribute(attribute).rpartition(":")
    binding = f"xmlns:{prefix}" if prefix else "xmlns"
    return local == "ObjectDetection" and _bindings(node).get(binding) == SCHEMA


def _object_rule_fields(zones: list[SmartZone] | None, enabled: set[str]) -> dict[str, str]:
    desired = {}
    for zone in zones if zones is not None else [SmartZone(1, _FULL_FRAME)]:
        types = enabled if zone.object_types is None else enabled & zone.object_types
        classes = " ".join(sorted(_OBJECT_CLASSES[kind] for kind in types if kind in _OBJECT_CLASSES))
        if not classes:
            continue
        polygon = zone.polygon if len(zone.polygon) >= 3 else _FULL_FRAME
        if not all(math.isfinite(value) and 0 <= value <= 1000 for point in polygon for value in point):
            raise ValueError("Invalid Protect smart detection polygon")
        confidence = zone.confidence
        if confidence is None:
            # If any active zone lacks a confidence setting, leave the complete
            # scene available to Keystone for its own per-zone filtering.
            return {}
        points = "".join(f'<tt:Point x="{x / 500 - 1:.9g}" y="{1 - y / 500:.9g}"/>' for x, y in polygon)
        name = f"{_OBJECT_RULE_PREFIX}{zone.zone_id}"
        desired[name] = (
            f'<rpc:Rule Name={quoteattr(name)} Type="tt:ObjectDetection"><tt:Parameters>'
            f'<tt:SimpleItem Name="ClassFilter" Value={quoteattr(classes)}/>'
            f'<tt:SimpleItem Name="ConfidenceLevel" Value="{confidence:.9g}"/>'
            f'<tt:ElementItem Name="Field"><tt:Polygon>{points}</tt:Polygon></tt:ElementItem>'
            '</tt:Parameters></rpc:Rule>'
        )
    return desired


async def sync_onvif_object_rules(
    stream_url: str, capabilities: OnvifCapabilities,
    zones: list[SmartZone] | None, enabled: set[str],
) -> bool:
    """Return whether the camera accepted all requested confidence rules."""
    profile = capabilities.profile
    endpoint_url = capabilities.services.get(ANALYTICS)
    if not profile or not profile.analytics_token or endpoint_url is None:
        return False
    try:
        stream = URL(stream_url)
        desired = _object_rule_fields(zones, enabled & capabilities.object_types)
        token = f"<rpc:ConfigurationToken>{escape(profile.analytics_token)}</rpc:ConfigurationToken>"
        endpoint = _Endpoint(endpoint_url)
        async with _camera_session() as session, asyncio.timeout(8):
            client = _Client(session, stream.user or "", stream.password or "", challenge=True)
            try:
                supported = await client.call(endpoint, "GetSupportedRules", token, namespace=ANALYTICS, timeout=2)
            except _ProtocolError:
                return False
            for description in supported.getElementsByTagNameNS(SCHEMA, "RuleDescription"):
                if not _object_rule_type(description, "Name"):
                    continue
                parameters = _child(description, "Parameters", SCHEMA)
                simple = {item.getAttribute("Name") for item in _children(parameters, "SimpleItemDescription", SCHEMA)}
                fields = {item.getAttribute("Name") for item in _children(parameters, "ElementItemDescription", SCHEMA)}
                if {"ClassFilter", "ConfidenceLevel"} <= simple and "Field" in fields:
                    break
            else:
                return False
            current = await client.call(endpoint, "GetRules", token, namespace=ANALYTICS, timeout=2)
            owned = {
                rule.getAttribute("Name") for rule in _children(current, "Rule", ANALYTICS)
                if _object_rule_type(rule, "Type") and rule.getAttribute("Name").startswith(_OBJECT_RULE_PREFIX)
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
        LOG.warning("ONVIF object settings synchronization failed (%s)", type(exc).__name__)
        return False
