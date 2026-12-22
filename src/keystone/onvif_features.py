"""Resolve features of the identity-verified ONVIF profile used by Protect."""
from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
from xml.dom.minidom import Element
from xml.sax.saxutils import escape

import aiohttp
from yarl import URL

from .onvif_discovery import discover_services
from .onvif_events import (
    ANALYTICS,
    MEDIA,
    MEDIA2,
    SCHEMA,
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
