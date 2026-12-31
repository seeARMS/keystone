"""ONVIF sub-stream discovery for AI Port Medium/Low Protect channels.

Queries the camera's ONVIF Media service (``GetProfiles`` + ``GetStreamUri``) using the
host and credentials already present in the paired main RTSP URL so Protect's ``video2``
(Medium/live grid) and ``video3`` (Low) channels can relay a native lower-resolution H.264
sub-stream instead of duplicating the full main stream three times.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from xml.sax.saxutils import escape as _xml_escape

import aiohttp

_SOAP_ENV_NS = "http://www.w3.org/2003/05/soap-envelope"
_TDS_NS = "http://www.onvif.org/ver10/device/wsdl"
_TRT_NS = "http://www.onvif.org/ver10/media/wsdl"
_TR2_NS = "http://www.onvif.org/ver20/media/wsdl"
_TT_NS = "http://www.onvif.org/ver10/schema"

_SUBSTREAM_PREFERRED_MAX_WIDTH = 1280
_H264_ENCODINGS = ("H264", "H.264")
_H265_ENCODINGS = ("H265", "H.265", "HEVC")
# 2020 is where TP-Link Tapo cameras serve ONVIF.
_DEFAULT_ONVIF_HTTP_PORTS = (80, 8000, 8080, 2020)
_DEFAULT_ONVIF_HTTPS_PORTS = (443, 8443)
_MAX_SOAP_RESPONSE_BYTES = 512 * 1024
_DIGEST_PARAM_RE = re.compile(r'(\w+)\s*=\s*(?:"([^"]*)"|([^,\s]+))')


@dataclass(frozen=True)
class OnvifProfile:
    token: str
    encoding: str
    width: int
    height: int
    fps: int
    bitrate_kbps: int
    source_token: str = ""  # SourceToken, or the source configuration's own token when there is none
    named_source: str = ""  # SourceToken only: configuration tokens can repeat across services
    media_ns: str = _TRT_NS


@dataclass(frozen=True)
class OnvifSubstream:
    url: str
    profile_token: str
    width: int
    height: int
    fps: int
    bitrate_kbps: int


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_port(parsed: urllib.parse.ParseResult) -> tuple[bool, int | None]:
    try:
        return True, parsed.port
    except ValueError:
        return False, None


def _default_port_for_scheme(scheme: str) -> int | None:
    return {
        "http": 80,
        "https": 443,
        "rtsp": 554,
        "rtsps": 322,
    }.get(scheme.lower())


def _soap_envelope(body: str, header: str = "") -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<s:Envelope xmlns:s="{_SOAP_ENV_NS}">{header}<s:Body>{body}</s:Body></s:Envelope>'
    ).encode()


def _wsse_header(username: str, password: str, created: str) -> str:
    nonce = os.urandom(16)
    digest = base64.b64encode(
        hashlib.sha1(nonce + created.encode() + password.encode()).digest()
    ).decode("ascii")
    nonce_b64 = base64.b64encode(nonce).decode("ascii")
    return (
        '<s:Header><wsse:Security '
        'xmlns:wsse="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd" '
        'xmlns:wsu="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-utility-1.0.xsd">'
        f"<wsse:UsernameToken><wsse:Username>{_xml_escape(username)}</wsse:Username>"
        '<wsse:Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">'
        f"{digest}</wsse:Password>"
        '<wsse:Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">'
        f"{nonce_b64}</wsse:Nonce>"
        f"<wsu:Created>{created}</wsu:Created>"
        "</wsse:UsernameToken></wsse:Security></s:Header>"
    )


def _build_digest_auth(
    www_authenticate_headers: list[str],
    *,
    method: str,
    uri: str,
    username: str,
    password: str,
    nonce_counts: dict[str, int],
) -> str | None:
    """Build an RFC 2617/7616 Digest Authorization header from WWW-Authenticate headers."""
    for header in www_authenticate_headers:
        stripped = header.strip()
        if not stripped.lower().startswith("digest "):
            continue
        params = {
            m.group(1).lower(): (m.group(2) if m.group(2) is not None else m.group(3))
            for m in _DIGEST_PARAM_RE.finditer(stripped[7:])
        }
        realm = params.get("realm")
        nonce = params.get("nonce")
        if realm is None or nonce is None:
            continue

        algo = params.get("algorithm", "MD5").upper()
        if algo in ("MD5", "MD5-SESS"):
            hasher = hashlib.md5
        elif algo in ("SHA-256", "SHA256", "SHA-256-SESS"):
            hasher = hashlib.sha256
        else:
            continue

        def h(value: str, _hasher=hasher) -> str:
            return _hasher(value.encode()).hexdigest()

        count = nonce_counts.get(nonce, 0) + 1
        nonce_counts[nonce] = count
        nc = f"{count:08x}"
        cnonce = os.urandom(8).hex()

        ha1 = h(f"{username}:{realm}:{password}")
        if algo.endswith("-SESS"):
            ha1 = h(f"{ha1}:{nonce}:{cnonce}")
        ha2 = h(f"{method}:{uri}")

        qop_raw = params.get("qop", "")
        qop_opts = [opt.strip() for opt in qop_raw.split(",") if opt.strip()]
        if "auth" in qop_opts:
            response = h(f"{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}")
            qop_part = f', qop=auth, nc={nc}, cnonce="{cnonce}"'
        elif not qop_opts:
            response = h(f"{ha1}:{nonce}:{ha2}")
            qop_part = ""
        else:
            continue

        opaque = params.get("opaque")
        opaque_part = f', opaque="{opaque}"' if opaque else ""
        algo_part = f", algorithm={algo}" if "algorithm" in params else ""
        return (
            f'Digest username="{username}", realm="{realm}", nonce="{nonce}", '
            f'uri="{uri}", response="{response}"{qop_part}{opaque_part}{algo_part}'
        )
    return None


def _parse_media_xaddr(xml_text: str) -> str | None:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for el in root.iter():
        if _local_name(el.tag) == "Media":
            for child in el:
                if _local_name(child.tag) == "XAddr" and child.text:
                    return child.text.strip()
    return None


def _parse_service_xaddrs(xml_text: str) -> dict[str, str]:
    """Parse ONVIF GetServices response into {namespace: xaddr}."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return {}
    services: dict[str, str] = {}
    for el in root.iter():
        if _local_name(el.tag) != "Service":
            continue
        ns = xaddr = ""
        for child in el:
            name = _local_name(child.tag)
            text = (child.text or "").strip()
            if name == "Namespace" and text:
                ns = text
            elif name == "XAddr" and text:
                xaddr = text
        if ns and xaddr and ns not in services:
            services[ns] = xaddr
    return services


def _parse_system_utc(xml_text: str) -> str | None:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for el in root.iter():
        if _local_name(el.tag) != "UTCDateTime":
            continue
        fields: dict[str, int] = {}
        for child in el.iter():
            name = _local_name(child.tag)
            if name in ("Year", "Month", "Day", "Hour", "Minute", "Second") and child.text:
                try:
                    fields[name] = int(child.text.strip())
                except ValueError:
                    return None
        if len(fields) == 6 and fields["Year"] >= 2000:
            return (
                f"{fields['Year']:04d}-{fields['Month']:02d}-{fields['Day']:02d}"
                f"T{fields['Hour']:02d}:{fields['Minute']:02d}:{fields['Second']:02d}Z"
            )
    return None


def _parse_profiles(xml_text: str, media_ns: str) -> list[OnvifProfile]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    profiles: list[OnvifProfile] = []
    for el in root.iter():
        if _local_name(el.tag) != "Profiles":
            continue
        token = el.attrib.get("token", "").strip()
        if not token:
            continue

        vec = next(
            (
                sub
                for sub in el.iter()
                if _local_name(sub.tag) in ("VideoEncoderConfiguration", "VideoEncoder")
            ),
            None,
        )
        if vec is None:
            continue

        source_token = named_source = ""
        vsc = next(
            (
                sub
                for sub in el.iter()
                if _local_name(sub.tag) in ("VideoSourceConfiguration", "VideoSource")
            ),
            None,
        )
        if vsc is not None:
            for item in vsc.iter():
                if _local_name(item.tag) == "SourceToken" and item.text and item.text.strip():
                    named_source = item.text.strip()
                    break
            source_token = named_source or vsc.attrib.get("token", "").strip()

        encoding = ""
        width = height = fps = bitrate = 0
        for item in vec.iter():
            name = _local_name(item.tag)
            text = (item.text or "").strip()
            if not text:
                continue
            if name == "Encoding" and not encoding:
                encoding = text
            elif name == "Width" and not width:
                try:
                    width = int(text)
                except ValueError:
                    pass
            elif name == "Height" and not height:
                try:
                    height = int(text)
                except ValueError:
                    pass
            elif name == "FrameRateLimit" and not fps:
                try:
                    fps = int(float(text))
                except ValueError:
                    pass
            elif name == "BitrateLimit" and not bitrate:
                try:
                    bitrate = int(float(text))
                except ValueError:
                    pass

        if encoding and width > 0 and height > 0:
            profiles.append(
                OnvifProfile(
                    token=token,
                    encoding=encoding,
                    width=width,
                    height=height,
                    fps=fps,
                    bitrate_kbps=bitrate,
                    source_token=source_token,
                    named_source=named_source,
                    media_ns=media_ns,
                )
            )
    return profiles


def _parse_stream_uri(xml_text: str) -> str | None:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for el in root.iter():
        if _local_name(el.tag) == "Uri" and el.text:
            return el.text.strip()
    return None


def select_substream_profiles(
    profiles: list[OnvifProfile], *, main_width: int = 0, allow_h265: bool = False
) -> list[OnvifProfile]:
    """Return H.264 substream candidates ordered from best to fallback.

    Prefers the highest-resolution H.264 profile strictly smaller than ``main_width`` and
    at most 1280px wide (e.g. 1280x720 over 640x360 on a 4K camera). If all sub-profiles
    are wider than 1280px (e.g. 1080p substream on a 4K camera), falls back to the smallest
    H.264 profile still strictly smaller than ``main_width``. With ``allow_h265``, H.265
    profiles follow the H.264 ones in the same order.
    """
    encodings = (_H264_ENCODINGS, _H265_ENCODINGS) if allow_h265 else (_H264_ENCODINGS,)
    by_codec = [[p for p in profiles if p.encoding.upper() in names] for names in encodings]
    usable = [p for group in by_codec for p in group]
    if not usable:
        return []

    ceiling = main_width if main_width > 0 else max(p.width for p in usable)
    candidates: list[OnvifProfile] = []
    for group in by_codec:
        smaller = [p for p in group if 0 < p.width < ceiling]
        preferred = [p for p in smaller if p.width <= _SUBSTREAM_PREFERRED_MAX_WIDTH]
        oversized = [p for p in smaller if p.width > _SUBSTREAM_PREFERRED_MAX_WIDTH]
        preferred.sort(key=lambda p: (-p.width, -p.height, p.bitrate_kbps or 10**9))
        oversized.sort(key=lambda p: (p.width, p.height, p.bitrate_kbps or 10**9))
        candidates += [*preferred, *oversized]
    return candidates


def _normalize_endpoint_url(
    xaddr: str,
    camera_host: str,
    fallback_port: int,
    *,
    require_https: bool = False,
) -> str | None:
    parsed = urllib.parse.urlparse(xaddr)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        scheme = "https" if require_https else "http"
    if require_https and scheme != "https":
        return None

    ok, port = _parse_port(parsed)
    if not ok:
        return None
    if port is None:
        port = 443 if scheme == "https" else fallback_port

    host = f"[{camera_host}]" if ":" in camera_host else camera_host
    path = parsed.path or "/onvif/media"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{scheme}://{host}:{port}{path}{query}"


def _build_rtsp_url(raw_uri: str, main_parsed: urllib.parse.ParseResult) -> str | None:
    parsed = urllib.parse.urlparse(raw_uri)
    scheme = parsed.scheme.lower()
    main_scheme = main_parsed.scheme.lower()
    if scheme not in ("rtsp", "rtsps") or not main_parsed.hostname:
        return None
    # Never downgrade an rtsps:// pairing to plaintext rtsp://.
    if main_scheme == "rtsps" and scheme != "rtsps":
        return None

    ok_sub, parsed_port = _parse_port(parsed)
    ok_main, main_port = _parse_port(main_parsed)
    if not ok_sub or not ok_main:
        return None

    effective_port = parsed_port or main_port
    effective_sub_port = effective_port or _default_port_for_scheme(scheme)
    effective_main_port = main_port or _default_port_for_scheme(main_scheme)

    host = main_parsed.hostname
    host_fmt = f"[{host}]" if ":" in host else host
    port_part = f":{effective_port}" if effective_port else ""

    if parsed.username is not None:
        userinfo = f"{parsed.username}:{parsed.password or ''}@"
    elif (
        main_parsed.username is not None
        and scheme == main_scheme
        and effective_sub_port == effective_main_port
    ):
        # Only inherit credentials when transport scheme and effective port match.
        userinfo = f"{main_parsed.username}:{main_parsed.password or ''}@"
    else:
        userinfo = ""

    return urllib.parse.urlunparse(
        (
            scheme,
            f"{userinfo}{host_fmt}{port_part}",
            parsed.path,
            parsed.params,
            parsed.query,
            "",
        )
    )


def _same_stream_target(url_a: str, url_b: str) -> bool:
    a = urllib.parse.urlparse(url_a)
    b = urllib.parse.urlparse(url_b)
    _, port_a_raw = _parse_port(a)
    _, port_b_raw = _parse_port(b)
    port_a = port_a_raw or _default_port_for_scheme(a.scheme)
    port_b = port_b_raw or _default_port_for_scheme(b.scheme)
    return (
        a.scheme.lower() == b.scheme.lower()
        and port_a == port_b
        and (a.path or "/") == (b.path or "/")
        and a.params == b.params
        and a.query == b.query
    )


async def _read_capped_text(resp: aiohttp.ClientResponse) -> str | None:
    chunks = bytearray()
    while len(chunks) <= _MAX_SOAP_RESPONSE_BYTES:
        remaining = _MAX_SOAP_RESPONSE_BYTES + 1 - len(chunks)
        chunk = await resp.content.read(min(65536, remaining))
        if not chunk:
            break
        chunks.extend(chunk)
    if len(chunks) > _MAX_SOAP_RESPONSE_BYTES:
        return None
    return chunks.decode("utf-8", errors="replace")


async def _post_soap(
    session: aiohttp.ClientSession,
    url: str,
    body: str,
    *,
    username: str,
    password: str,
    timeout: float,
    nonce_counts: dict[str, int],
    wsse_created: str | None = None,
) -> tuple[int, str]:
    header = _wsse_header(username, password, wsse_created) if (wsse_created and username) else ""
    payload = _soap_envelope(body, header=header)
    headers = {"Content-Type": "application/soap+xml; charset=utf-8"}
    req_timeout = aiohttp.ClientTimeout(total=timeout)

    async with session.post(
        url, data=payload, headers=headers, timeout=req_timeout, allow_redirects=False
    ) as resp:
        text = await _read_capped_text(resp)
        if text is None:
            return 413, ""
        if resp.status != 401 or not username:
            return resp.status, text
        www_auth_headers = resp.headers.getall("WWW-Authenticate", [])

    parsed = urllib.parse.urlparse(url)
    req_uri = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    auth_hdr = _build_digest_auth(
        www_auth_headers,
        method="POST",
        uri=req_uri,
        username=username,
        password=password,
        nonce_counts=nonce_counts,
    )
    if auth_hdr:
        retry_headers = {**headers, "Authorization": auth_hdr}
        async with session.post(
            url, data=payload, headers=retry_headers, timeout=req_timeout, allow_redirects=False
        ) as resp:
            retry_text = await _read_capped_text(resp)
            if retry_text is None:
                return 413, ""
            return resp.status, retry_text

    # Do not send plaintext HTTP Basic credentials to unverified HTTP endpoints;
    # callers fall back to WSSE PasswordDigest instead.
    return 401, text


async def _authenticated_soap(
    session: aiohttp.ClientSession,
    url: str,
    body: str,
    *,
    device_url: str,
    username: str,
    password: str,
    timeout: float,
    nonce_counts: dict[str, int],
    wsse_created: str | None,
) -> tuple[int, str, str | None]:
    # Try HTTP Digest without WSSE first (some cameras reject WSSE with 400).
    if wsse_created is None:
        status, text = await _post_soap(
            session,
            url,
            body,
            username=username,
            password=password,
            timeout=timeout,
            nonce_counts=nonce_counts,
        )
        if status == 200 or not username or status not in (400, 401, 403, 500):
            return status, text, None
        # Fall back to WSSE PasswordDigest using camera UTC when valid, else host UTC.
        cam_utc: str | None = None
        try:
            dt_status, dt_xml = await _post_soap(
                session,
                device_url,
                f'<GetSystemDateAndTime xmlns="{_TDS_NS}"/>',
                username="",
                password="",
                timeout=min(timeout, 2.0),
                nonce_counts=nonce_counts,
            )
            if dt_status == 200:
                cam_utc = _parse_system_utc(dt_xml)
        except (OSError, aiohttp.ClientError, TimeoutError):
            cam_utc = None
        wsse_created = cam_utc or datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

    status, text = await _post_soap(
        session,
        url,
        body,
        username=username,
        password=password,
        timeout=timeout,
        nonce_counts=nonce_counts,
        wsse_created=wsse_created,
    )
    return status, text, wsse_created


def _get_stream_uri_body(media_ns: str, profile_token: str) -> str:
    tok = _xml_escape(profile_token)
    if media_ns == _TRT_NS:
        return (
            f'<GetStreamUri xmlns="{_TRT_NS}">'
            f'<StreamSetup><Stream xmlns="{_TT_NS}">RTP-Unicast</Stream>'
            f'<Transport xmlns="{_TT_NS}"><Protocol>RTSP</Protocol></Transport>'
            f"</StreamSetup>"
            f"<ProfileToken>{tok}</ProfileToken>"
            f"</GetStreamUri>"
        )
    return (
        f'<GetStreamUri xmlns="{_TR2_NS}">'
        "<Protocol>RTSP</Protocol>"
        f"<ProfileToken>{tok}</ProfileToken>"
        "</GetStreamUri>"
    )


async def _discover_on_port(
    session: aiohttp.ClientSession,
    *,
    scheme: str,
    host: str,
    host_fmt: str,
    port: int,
    stream_url: str,
    main_parsed: urllib.parse.ParseResult,
    main_width: int,
    allow_h265: bool,
    username: str,
    password: str,
    timeout: float,
    nonce_counts: dict[str, int],
) -> tuple[bool, OnvifSubstream | None]:
    """Probe one ONVIF port. Returns ``(found_onvif_profiles, substream)``."""
    require_https = scheme == "https"
    device_url = f"{scheme}://{host_fmt}:{port}/onvif/device_service"

    media_v1_url: str | None = None
    media_v2_url: str | None = None

    # Query GetServices first (advertises both Media v1 and Media2 endpoints).
    try:
        status, svc_xml = await _post_soap(
            session,
            device_url,
            f'<GetServices xmlns="{_TDS_NS}"><IncludeCapability>false</IncludeCapability></GetServices>',
            username=username,
            password=password,
            timeout=min(timeout, 2.0),
            nonce_counts=nonce_counts,
        )
    except (OSError, aiohttp.ClientError, TimeoutError):
        return False, None

    if status == 200:
        services = _parse_service_xaddrs(svc_xml)
        if _TRT_NS in services:
            media_v1_url = _normalize_endpoint_url(
                services[_TRT_NS], host, port, require_https=require_https
            )
        if _TR2_NS in services:
            media_v2_url = _normalize_endpoint_url(
                services[_TR2_NS], host, port, require_https=require_https
            )

    # Fallback to GetCapabilities for devices that don't implement GetServices.
    if media_v1_url is None and media_v2_url is None:
        try:
            cap_status, cap_xml = await _post_soap(
                session,
                device_url,
                f'<GetCapabilities xmlns="{_TDS_NS}"><Category>Media</Category></GetCapabilities>',
                username=username,
                password=password,
                timeout=min(timeout, 2.0),
                nonce_counts=nonce_counts,
            )
        except (OSError, aiohttp.ClientError, TimeoutError):
            return False, None
        if cap_status == 200:
            xaddr = _parse_media_xaddr(cap_xml)
            if xaddr:
                media_v1_url = _normalize_endpoint_url(
                    xaddr, host, port, require_https=require_https
                )
        elif status not in (200, 400, 401) and cap_status not in (200, 400, 401):
            # Neither GetServices nor GetCapabilities spoke ONVIF on this port.
            return False, None

    media_attempts: list[tuple[str, str, str]] = []
    if media_v1_url is not None:
        media_attempts.append((media_v1_url, _TRT_NS, f'<GetProfiles xmlns="{_TRT_NS}"/>'))
    elif media_v2_url is None:
        media_attempts.append(
            (f"{scheme}://{host_fmt}:{port}/onvif/media", _TRT_NS, f'<GetProfiles xmlns="{_TRT_NS}"/>')
        )
    if media_v2_url is not None:
        media_attempts.append(
            (
                media_v2_url,
                _TR2_NS,
                f'<GetProfiles xmlns="{_TR2_NS}">'
                "<Type>VideoSource</Type><Type>VideoEncoder</Type>"
                "</GetProfiles>",
            )
        )

    media_urls = {media_ns: media_url for media_url, media_ns, _ in media_attempts}
    # Services can accept different authentication, so each keeps its own WSSE state.
    wsse_created: dict[str, str | None] = {}
    uri_cache: dict[tuple[str, str], str | None] = {}

    async def profile_url(profile: OnvifProfile) -> str | None:
        media_ns = profile.media_ns
        key = (media_ns, profile.token)
        if key not in uri_cache:
            uri_cache[key] = None
            try:
                status, uri_xml, wsse_created[media_ns] = await _authenticated_soap(
                    session,
                    media_urls[media_ns],
                    _get_stream_uri_body(media_ns, profile.token),
                    device_url=device_url,
                    username=username,
                    password=password,
                    timeout=timeout,
                    nonce_counts=nonce_counts,
                    wsse_created=wsse_created.get(media_ns),
                )
            except (OSError, aiohttp.ClientError, TimeoutError):
                return None
            raw_uri = _parse_stream_uri(uri_xml) if status == 200 else None
            if raw_uri:
                uri_cache[key] = _build_rtsp_url(raw_uri, main_parsed)
        return uri_cache[key]

    async def match_sources(sources: list[tuple[str, OnvifProfile]]) -> tuple[set[str], set[str]]:
        """Return the sources that serve the paired stream, and those with a stream that can't be read.

        Stops once the paired stream's source is ambiguous.
        """
        matched: set[str] = set()
        unread: set[str] = set()
        for source, profile in sources:
            url = await profile_url(profile)
            if url is None:
                unread.add(source)
            elif _same_stream_target(url, stream_url):
                matched.add(source)
                if "" in matched or len(matched) > 1:
                    break
        return matched, unread

    async def first_substream(
        candidates: list[OnvifProfile], excluded: Iterable[str] = ()
    ) -> OnvifSubstream | None:
        for profile in candidates:
            url = await profile_url(profile)
            if url and not any(_same_stream_target(url, other) for other in (stream_url, *excluded)):
                return OnvifSubstream(
                    url=url,
                    profile_token=profile.token,
                    width=profile.width,
                    height=profile.height,
                    fps=profile.fps,
                    bitrate_kbps=profile.bitrate_kbps,
                )
        return None

    # The first service that lists profiles is trusted as before: the paired stream is matched to
    # a source only when that service names several, and an H.264 sub-stream found there is
    # returned at once. Any other sub-stream (H.265, or one that takes both services, since each
    # can list a different camera) must come from the one source that serves the paired stream
    # across every profile listed, by SourceToken: another camera's configuration can have the same
    # token as this camera's source. So another camera's stream is never attached.
    profiles: list[OnvifProfile] = []
    for media_url, media_ns, req_body in media_attempts:
        try:
            p_status, p_xml, wsse_created[media_ns] = await _authenticated_soap(
                session,
                media_url,
                req_body,
                device_url=device_url,
                username=username,
                password=password,
                timeout=timeout,
                nonce_counts=nonce_counts,
                wsse_created=wsse_created.get(media_ns),
            )
        except (OSError, aiohttp.ClientError, TimeoutError):
            continue
        found = _parse_profiles(p_xml, media_ns) if p_status == 200 else []
        if not found:
            # As before, a service that lists nothing hands its WSSE state to the next one.
            for later_ns in media_urls:
                wsse_created.setdefault(later_ns, wsse_created[media_ns])
            continue
        first_service = not profiles
        profiles += found
        if not first_service:
            break

        eligible = found
        if len({p.source_token for p in found}) > 1:
            paired_sources, _ = await match_sources([(p.source_token, p) for p in found])
            if "" in paired_sources or len(paired_sources) > 1:
                return True, None
            eligible = [p for p in found if p.source_token in paired_sources]
        if substream := await first_substream(select_substream_profiles(eligible, main_width=main_width)):
            return True, substream

    # Skip the stream lookups when no listed profile could be a sub-stream.
    if not select_substream_profiles(profiles, main_width=main_width, allow_h265=allow_h265):
        return bool(profiles), None
    # A stream that can't be read might be the paired one, so it has to be the matched source's.
    paired_sources, unread = await match_sources([(p.named_source, p) for p in profiles])
    if "" in paired_sources or len(paired_sources) != 1 or not unread <= paired_sources:
        return True, None
    # A stream that another source also lists can't be told apart from that camera's.
    shared = [
        url for p in profiles
        if p.named_source and p.named_source not in paired_sources and (url := await profile_url(p))
    ]
    eligible = [p for p in profiles if p.named_source in paired_sources]
    candidates = select_substream_profiles(eligible, main_width=main_width, allow_h265=allow_h265)
    return True, await first_substream(candidates, excluded=shared)


async def discover_onvif_substream(
    stream_url: str,
    *,
    main_width: int = 0,
    allow_h265: bool = False,
    timeout: float = 3.0,
    ports: tuple[int, ...] | None = None,
    session: aiohttp.ClientSession | None = None,
) -> OnvifSubstream | None:
    """Discover a lower-resolution H.264 (or, with ``allow_h265``, H.265) RTSP sub-stream from an ONVIF camera.

    Returns ``None`` on any network, auth, or profile-selection miss so callers can fall
    back cleanly to fanning out the main stream.
    """
    parsed = urllib.parse.urlparse(stream_url)
    rtsp_scheme = parsed.scheme.lower()
    ok_port, _ = _parse_port(parsed)
    if rtsp_scheme not in ("rtsp", "rtsps") or not parsed.hostname or not ok_port:
        return None

    host = parsed.hostname
    host_fmt = f"[{host}]" if ":" in host else host
    username = urllib.parse.unquote(parsed.username or "")
    password = urllib.parse.unquote(parsed.password or "")

    # Preserve TLS when paired over rtsps:// so credentials/endpoints never downgrade to plaintext.
    onvif_scheme = "https" if rtsp_scheme == "rtsps" else "http"
    probe_ports = (
        ports
        if ports is not None
        else (_DEFAULT_ONVIF_HTTPS_PORTS if onvif_scheme == "https" else _DEFAULT_ONVIF_HTTP_PORTS)
    )

    owns_session = session is None
    if session is None:
        session = aiohttp.ClientSession()

    try:
        nonce_counts: dict[str, int] = {}
        for port in probe_ports:
            found_onvif, substream = await _discover_on_port(
                session,
                scheme=onvif_scheme,
                host=host,
                host_fmt=host_fmt,
                port=port,
                stream_url=stream_url,
                main_parsed=parsed,
                main_width=main_width,
                allow_h265=allow_h265,
                username=username,
                password=password,
                timeout=timeout,
                nonce_counts=nonce_counts,
            )
            if found_onvif:
                return substream
        return None
    finally:
        if owns_session:
            await session.close()
