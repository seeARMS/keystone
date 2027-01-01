"""Loopback ONVIF bridge regressions for opt-in substream discovery."""

import base64
import hashlib
import logging
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from urllib.request import parse_http_list, parse_keqv_list
from xml.sax.saxutils import escape

import pytest
import yaml
from aiohttp import web

from keystone.aiport import AiPortService, FlvStreamRelay
from keystone.config import OnvifMotionSource, load_config
from keystone.onvif_substream import discover_onvif_substream

_USER = "bridge-test-user"
_PASSWORD = "bridge-test-password"
_MAIN = "rtsp://paired:paired-test-password@127.0.0.1:554/main?channel=1"
_SUB = "rtsp://127.0.0.1:554/sub?channel=1"
_OTHER = "rtsp://127.0.0.1:554/other?channel=2"
_MEDIA = "http://www.onvif.org/ver10/media/wsdl"
_MEDIA2 = "http://www.onvif.org/ver20/media/wsdl"
_SCHEMA = "http://www.onvif.org/ver10/schema"
_SOAP = "http://www.w3.org/2003/05/soap-envelope"
_MAC = "020000000001"


def _valid_wsse(body):
    fields = {el.tag.rsplit("}", 1)[-1]: el.text for el in ET.fromstring(body).iter()}
    if fields.get("Username") != _USER or not all(
        fields.get(k) for k in ("Nonce", "Created", "Password")
    ):
        return False
    digest = hashlib.sha1(
        base64.b64decode(fields["Nonce"]) + fields["Created"].encode() + _PASSWORD.encode()
    ).digest()
    return fields["Password"] == base64.b64encode(digest).decode()


def _valid_digest(header, target):
    if not header.startswith("Digest "):
        return False
    values = parse_keqv_list(parse_http_list(header[7:]))
    if values.get("username") != _USER or values.get("uri") != target:
        return False

    def md5(value):
        return hashlib.md5(value.encode()).hexdigest()

    ha1 = md5(f"{_USER}:bridge:{_PASSWORD}")
    ha2 = md5(f"POST:{target}")
    expected = md5(f"{ha1}:nonce:{values.get('nc')}:{values.get('cnonce')}:auth:{ha2}")
    return values.get("response") == expected


def _envelope(ns, payload, *, header="", extra_body=False):
    body = f"<s:Body>{payload}</s:Body>"
    return (
        f'<s:Envelope xmlns:s="{_SOAP}" xmlns:m="{ns}" xmlns:tt="{_SCHEMA}">'
        f"{header}{body}{body if extra_body else ''}</s:Envelope>"
    )


def _stream_response(ns, uri, variant):
    tag = "tt:Uri" if ns == _MEDIA else "m:Uri"
    value = f"<{tag}>{escape(uri)}</{tag}>"
    if variant == "duplicate":
        value += value
    elif variant == "conflicting":
        value += f"<{tag}>{_OTHER}</{tag}>"
    elif variant == "blank":
        value = f"<{tag}> </{tag}>"
    elif variant == "missing":
        value = ""
    elif variant == "nested":
        value = value.replace("</", "<tt:Extra/></")
    elif variant == "wrong_uri_namespace":
        value = f"<Uri>{escape(uri)}</Uri>"
    if ns == _MEDIA:
        value = f"<m:MediaUri>{value}<tt:Timeout>PT60S</tt:Timeout></m:MediaUri>"
    if variant == "wrong_wrapper":
        value = f"<tt:Extension>{value}</tt:Extension>"
    response = f"<m:GetStreamUriResponse>{value}</m:GetStreamUriResponse>"
    if variant == "wrong_operation":
        response = response.replace("GetStreamUriResponse", "GetSnapshotUriResponse")
    if variant == "two_responses":
        response += response
    header = ""
    if variant == "header":
        unrelated = _OTHER if uri == _MAIN else _MAIN
        header = f"<s:Header><tt:Unrelated><tt:Uri>{unrelated}</tt:Uri></tt:Unrelated></s:Header>"
    return _envelope(
        "urn:unexpected" if variant == "wrong_namespace" else ns,
        response,
        header=header,
        extra_body=variant == "extra_body",
    )


@asynccontextmanager
async def _bridge(
    *,
    profiles=None,
    auth="wsse",
    media_auth=None,
    version=1,
    variant=None,
    fetched=None,
    unexpected_wsse=None,
    try_media1_first=False,
    capabilities=False,
    xaddr="media_service",
    redirect=None,
    redirect_target="http://127.0.0.1:1/receive",
    config_tokens=None,
):
    """Serve synthetic ONVIF profiles on an ephemeral loopback port."""
    if profiles is None:
        profiles = [("main", "input-1", _MAIN), ("sub", "input-1", _SUB)]
    ns = _MEDIA if version == 1 else _MEDIA2
    requests = []

    async def handler(request):
        body = await request.text()
        operation = next(
            (
                op
                for op in (
                    "GetSystemDateAndTime",
                    "GetServices",
                    "GetCapabilities",
                    "GetProfiles",
                    "GetStreamUri",
                )
                if op in body
            ),
            "unknown",
        )
        requests.append((request.path, operation))
        if redirect == operation:
            raise web.HTTPTemporaryRedirect(redirect_target)
        if operation == "GetSystemDateAndTime":
            return web.Response(
                text="<UTCDateTime><Date><Year>2026</Year><Month>6</Month>"
                "<Day>15</Day></Date><Time><Hour>12</Hour><Minute>30</Minute>"
                "<Second>0</Second></Time></UTCDateTime>"
            )
        mode = auth if operation in ("GetServices", "GetCapabilities") else media_auth or auth
        if request.path == "/onvif/first":
            if not _valid_wsse(body):
                return web.Response(status=401)
            return web.Response(text=_envelope(_MEDIA, "<m:GetProfilesResponse/>"))
        if mode == "digest" and "UsernameToken" in body:
            if unexpected_wsse is not None:
                unexpected_wsse.append(operation)
            return web.Response(status=400)
        if mode == "wsse" and not _valid_wsse(body):
            return web.Response(status=401)
        if mode == "digest" and not _valid_digest(
            request.headers.get("Authorization", ""), request.path_qs
        ):
            return web.Response(
                status=401,
                headers={
                    "WWW-Authenticate": 'Digest realm="bridge", nonce="nonce", qop="auth", algorithm=MD5'
                },
            )
        media = f"http://{request.host}/onvif/media_service" if xaddr == "absolute" else xaddr
        if operation == "GetServices":
            if capabilities:
                return web.Response(status=400)
            first = (
                f"<Service><Namespace>{_MEDIA}</Namespace><XAddr>first</XAddr></Service>"
                if try_media1_first
                else ""
            )
            return web.Response(
                text=f"<Services>{first}<Service><Namespace>{ns}</Namespace>"
                f"<XAddr>{media}</XAddr></Service></Services>"
            )
        if operation == "GetCapabilities":
            return web.Response(
                text=f"<Capabilities><Media><XAddr>{media}</XAddr></Media></Capabilities>"
            )
        if operation == "GetProfiles":
            entries = []
            for token, source, _ in profiles:
                config_token = (config_tokens or {}).get(token)
                config_attr = f' token="{config_token}"' if config_token else ""
                modern = version == 2 and variant != "legacy"
                source_tag = "m:VideoSource" if modern else "tt:VideoSourceConfiguration"
                encoder_tag = "m:VideoEncoder" if modern else "tt:VideoEncoderConfiguration"
                source_xml = ""
                if source is not None:
                    tokens = "".join(
                        f"<tt:SourceToken>{part}</tt:SourceToken>" for part in source.split(",")
                    )
                    source_xml = f"<{source_tag}{config_attr}>{tokens}</{source_tag}>"
                if variant == "mixed_source":
                    source_xml += "<tt:VideoSourceConfiguration><tt:SourceToken>B</tt:SourceToken></tt:VideoSourceConfiguration>"
                if variant == "double_source":
                    source_xml += source_xml
                width, height = (2560, 1440) if token.startswith("main") else (640, 480)
                configs = (
                    f"{source_xml}<{encoder_tag}>"
                    f"<tt:Encoding>H264</tt:Encoding><tt:Resolution><tt:Width>{width}</tt:Width>"
                    f"<tt:Height>{height}</tt:Height></tt:Resolution><tt:RateControl>"
                    f"<tt:FrameRateLimit>25</tt:FrameRateLimit></tt:RateControl>"
                    f"</{encoder_tag}>"
                )
                if modern:
                    configs = f"<m:Configurations>{configs}</m:Configurations>"
                entries.append(f'<m:Profiles token="{token}">{configs}</m:Profiles>')
            payload = "<m:GetProfilesResponse>" + "".join(entries) + "</m:GetProfilesResponse>"
            return web.Response(text=_envelope(ns, payload))
        if operation == "GetStreamUri":
            token = ET.fromstring(body).find(".//{*}ProfileToken")
            uri = next(
                (uri for name, _, uri in profiles if token is not None and name == token.text), None
            )
            if uri is None:
                return web.Response(status=404)
            if fetched is not None:
                fetched.append(token.text)
            fault = variant if token.text == "main" else None
            if variant == "secondary_duplicate" and token.text == "sub":
                fault = "duplicate"
            return web.Response(text=_stream_response(ns, uri, fault))
        return web.Response(status=400)

    app = web.Application()
    app.router.add_post("/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/onvif/events_service", port, requests
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("auth", ["wsse", "digest"])
@pytest.mark.parametrize("capabilities", [False, True])
async def test_configured_bridge_auth_and_origins(auth, capabilities, caplog):
    async with _bridge(auth=auth, capabilities=capabilities, xaddr="absolute") as (
        origin,
        _,
        requests,
    ):
        result = await discover_onvif_substream(
            _MAIN,
            main_width=2560,
            source_url=origin,
            onvif_username=_USER,
            onvif_password=_PASSWORD,
        )
    assert result is not None
    assert result.url == _MAIN.replace("/main?", "/sub?")
    assert (result.width, result.height, result.fps) == (640, 480, 25)
    assert ("/onvif/device_service", "GetServices") in requests
    assert ("/onvif/media_service", "GetProfiles") in requests
    assert any(op == "GetCapabilities" for _, op in requests) == capabilities
    assert _PASSWORD not in caplog.text and "paired-test-password" not in caplog.text


@pytest.mark.parametrize(
    "operation", ["GetServices", "GetCapabilities", "GetProfiles", "GetStreamUri"]
)
async def test_redirects_never_followed(operation):
    async with _bridge(capabilities=operation == "GetCapabilities", redirect=operation) as (
        origin,
        _,
        _,
    ):
        assert (
            await discover_onvif_substream(
                _MAIN,
                main_width=2560,
                source_url=origin,
                onvif_username=_USER,
                onvif_password=_PASSWORD,
            )
            is None
        )


@pytest.mark.parametrize(
    "xaddr",
    [
        "http://127.0.0.2/onvif/media_service",
        "http://127.0.0.1:1/onvif/media_service",
        "https://127.0.0.1/onvif/media_service",
        "//other.invalid/onvif/media_service",
    ],
)
async def test_media_address_must_remain_on_origin(xaddr):
    async with _bridge(xaddr=xaddr) as (origin, _, requests):
        assert (
            await discover_onvif_substream(
                _MAIN,
                main_width=2560,
                source_url=origin,
                onvif_username=_USER,
                onvif_password=_PASSWORD,
            )
            is None
        )
    assert not any(op == "GetProfiles" for _, op in requests)


@pytest.mark.parametrize(
    "main_uri",
    [
        "rtsp://127.0.0.2:554/main?channel=1",
        "rtsp://127.0.0.1:555/main?channel=1",
        "rtsps://127.0.0.1:554/main?channel=1",
        "rtsp://127.0.0.1:554/other?channel=1",
        "rtsp://127.0.0.1:554/main;other?channel=1",
        "rtsp://127.0.0.1:554/main?channel=2",
    ],
)
async def test_primary_must_match_before_host_rewrite(main_uri):
    async with _bridge(profiles=[("main", "input-1", main_uri), ("sub", "input-1", _SUB)]) as (
        origin,
        _,
        _,
    ):
        assert (
            await discover_onvif_substream(
                _MAIN,
                main_width=2560,
                source_url=origin,
                onvif_username=_USER,
                onvif_password=_PASSWORD,
            )
            is None
        )


@pytest.mark.parametrize(
    "profiles",
    [
        [("main", None, _MAIN), ("sub", "input-1", _SUB)],
        [("main", "input-1", _MAIN), ("sub", None, _SUB)],
        [("main", "input-1,input-2", _MAIN), ("sub", "input-1", _SUB)],
        [("main", "input-1", _MAIN), ("sub", "input-2", _SUB)],
        [("main", "input-1", _MAIN), ("sub", "input-1", _SUB), ("alias", "input-2", _SUB)],
        [("main", "input-1", _MAIN), ("alias", "input-2", _MAIN), ("sub", "input-1", _SUB)],
        [("main", "input-1", _MAIN), ("sub", "input-1", "rtsp://127.0.0.2:554/sub?channel=1")],
        [("main", "input-1", _MAIN), ("sub", "input-1", "rtsp://127.0.0.1:555/sub?channel=1")],
        [("main", "input-1", _MAIN), ("sub", "input-1", "rtsps://127.0.0.1:554/sub?channel=1")],
        [("main", "input-1", _MAIN), ("sub", "input-1", _SUB), ("sub", "input-2", _OTHER)],
    ],
)
async def test_missing_conflicting_and_foreign_inputs_fail_closed(profiles):
    async with _bridge(profiles=profiles) as (origin, _, _):
        assert (
            await discover_onvif_substream(
                _MAIN,
                main_width=2560,
                source_url=origin,
                onvif_username=_USER,
                onvif_password=_PASSWORD,
            )
            is None
        )


async def test_shared_host_selects_only_paired_input():
    profiles = [
        ("main", "input-1", _MAIN),
        ("sub", "input-1", _SUB),
        ("other-main", "input-2", _OTHER),
        ("other-sub", "input-2", "rtsp://127.0.0.1:554/other-sub"),
    ]
    async with _bridge(profiles=profiles) as (origin, _, _):
        result = await discover_onvif_substream(
            _MAIN,
            main_width=2560,
            source_url=origin,
            onvif_username=_USER,
            onvif_password=_PASSWORD,
        )
    assert result is not None and result.url == _MAIN.replace("/main?", "/sub?")


def _config(tmp_path, origin, *, opt_in=None, global_enabled=True, override=None, mapping=True):
    source = {"events_url": origin, "username": _USER, "password_env": "TEST_BRIDGE_PASSWORD"}
    if opt_in is not None:
        source["use_for_substream_discovery"] = opt_in
    aiport = {"enabled": True, "camera_motion_events": "off", "substream_discovery": global_enabled}
    if mapping:
        aiport["onvif_motion_sources"] = {_MAC: source}
    cfg = {"state_dir": str(tmp_path / "state"), "device": {"enabled": False}, "aiport": aiport}
    if override is not None:
        cfg["cameras"] = {_MAC: {"substream_discovery": override}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return load_config(path, use_env=False)


@pytest.mark.parametrize(("mapping", "opt_in"), [(False, None), (True, None), (True, False)])
async def test_existing_discovery_ignores_events_mapping_by_default(
    tmp_path, monkeypatch, mapping, opt_in
):
    # Device and Media require Digest with the paired login for conventional discovery.
    async with _bridge(auth="digest", xaddr="absolute") as (origin, port, requests):
        monkeypatch.setattr("keystone.onvif_substream._DEFAULT_ONVIF_HTTP_PORTS", (port,))
        cfg = _config(
            tmp_path, "http://192.0.2.1:12345/onvif/events_service", mapping=mapping, opt_in=opt_in
        )
        # Substitute synthetic paired credentials accepted by the simulator.
        main = _MAIN.replace("paired:paired-test-password", f"{_USER}:{_PASSWORD}")
        svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=object())
        monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda *_: None)
        monkeypatch.setattr(AiPortService, "_relay_vaapi_transcode", lambda *_: None)
        monkeypatch.setattr(FlvStreamRelay, "start", lambda *_: None)

        async def ready(*args, **kwargs):
            return True

        monkeypatch.setattr(FlvStreamRelay, "wait_until_ready", ready)
        try:
            await svc._handle_onvif_stream_control(
                {"deviceID": _MAC, "streamUrl": main, "width": 2560}
            )
            cam = svc._cameras[_MAC]
            if cam.substream_task:
                await cam.substream_task
            assert cam.substream_ready
            assert cam.motion_listener is None
            assert any(op == "GetProfiles" for _, op in requests)
        finally:
            await svc.stop()


@pytest.mark.parametrize(
    ("global_enabled", "override", "expected"),
    [
        (True, None, True),
        (False, None, False),
        (True, False, False),
        (False, True, True),
    ],
)
async def test_opt_in_respects_effective_discovery_setting(
    tmp_path, monkeypatch, global_enabled, override, expected
):
    monkeypatch.setenv("TEST_BRIDGE_PASSWORD", _PASSWORD)
    async with _bridge(xaddr="absolute") as (origin, _, requests):
        cfg = _config(
            tmp_path, origin, opt_in=True, global_enabled=global_enabled, override=override
        )
        svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=object())
        monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda *_: None)
        monkeypatch.setattr(AiPortService, "_relay_vaapi_transcode", lambda *_: None)
        monkeypatch.setattr(FlvStreamRelay, "start", lambda *_: None)

        async def ready(*args, **kwargs):
            return True

        monkeypatch.setattr(FlvStreamRelay, "wait_until_ready", ready)
        try:
            await svc._handle_onvif_stream_control(
                {"deviceID": _MAC, "streamUrl": _MAIN, "width": 2560}
            )
            cam = svc._cameras[_MAC]
            if cam.substream_task:
                await cam.substream_task
            assert bool(cam.substream_ready) == expected
            assert bool(requests) == expected
            assert cam.motion_listener is None
        finally:
            await svc.stop()


@pytest.mark.parametrize("value", ["true", 1, None])
def test_opt_in_requires_boolean(value):
    with pytest.raises(ValueError, match="use_for_substream_discovery"):
        OnvifMotionSource(
            events_url="http://192.0.2.1/onvif/events_service", use_for_substream_discovery=value
        )


@asynccontextmanager
async def _relay(tmp_path, monkeypatch, origin):
    monkeypatch.setenv("TEST_BRIDGE_PASSWORD", _PASSWORD)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda *_: None)
    monkeypatch.setattr(AiPortService, "_relay_vaapi_transcode", lambda *_: None)
    monkeypatch.setattr(AiPortService, "_schedule_substream_recovery", lambda *args, **kwargs: None)
    monkeypatch.setattr(FlvStreamRelay, "start", lambda *_: None)
    monkeypatch.setattr(FlvStreamRelay, "stream_established", property(lambda _: True))
    monkeypatch.setattr("keystone.aiport._SUBSTREAM_RECOVERY_BACKOFF_S", (0,))

    async def ready(*args, **kwargs):
        return True

    monkeypatch.setattr(FlvStreamRelay, "wait_until_ready", ready)
    monkeypatch.setattr(FlvStreamRelay, "wait_until_established", ready)
    cfg = _config(tmp_path, origin, opt_in=True)
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=object())
    try:
        await svc._handle_onvif_stream_control(
            {"deviceID": _MAC, "streamUrl": _MAIN, "width": 2560}
        )
        cam = svc._cameras[_MAC]
        if cam.substream_task:
            await cam.substream_task
        await svc._handle_change_video_settings(
            {
                "deviceID": _MAC,
                "video": {
                    channel: {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": channel},
                        }
                    }
                    for channel in ("video1", "video2", "video3")
                },
            }
        )
        yield svc, cam
    finally:
        await svc.stop()


async def test_bridge_handoff_fallback_and_recovery(tmp_path, monkeypatch):
    fetched = []
    async with _bridge(xaddr="absolute", fetched=fetched) as (origin, _, requests):
        async with _relay(tmp_path, monkeypatch, origin) as (svc, cam):
            main = cam.relay
            sub = cam.substream_relay
            assert main is not None and sub is not None
            assert main.rtsp_url == _MAIN
            # The analyzer subscribes to _local_flv_relay, which remains the main relay.
            assert svc._local_flv_relay(cam) is main
            assert cam.stream_url == _MAIN
            assert set(main.active_channels) == {"video1"}
            assert set(sub.active_channels) == {"video2", "video3"}
            assert sub._on_unavailable is not None
            sub._on_unavailable()
            assert cam.substream_fallback_task is not None
            await cam.substream_fallback_task
            assert cam.relay is main and cam.substream_relay is None
            assert svc._local_flv_relay(cam) is main and cam.stream_url == _MAIN
            assert set(main.active_channels) == {"video1", "video2", "video3"}
            cam.substream_recovery_failures = 1
            await svc._recover_substream_after_fallback(cam, _MAIN, coincident_outage=False)
            assert cam.relay is main and cam.substream_relay is not None
            assert svc._local_flv_relay(cam) is main and cam.stream_url == _MAIN
            assert set(main.active_channels) == {"video1"}
            assert set(cam.substream_relay.active_channels) == {"video2", "video3"}
            # Initial discovery and recovery each negotiate Media independently.
            assert sum(op == "GetProfiles" for _, op in requests) == 4
            assert fetched == ["main", "sub", "main", "sub"]


async def _discover(origin, *, invalid=False):
    return await discover_onvif_substream(
        _MAIN,
        main_width=2560,
        source_url=origin,
        onvif_username=_USER,
        onvif_password="invalid" if invalid else _PASSWORD,
    )


async def test_source_configuration_token_cannot_identify_different_inputs():
    profiles = [("main", "input-1", _MAIN), ("sub", "input-1", _SUB), ("other", "input-2", _OTHER)]
    async with _bridge(profiles=profiles, config_tokens={"main": "shared", "other": "shared"}) as (
        origin,
        _,
        _,
    ):
        assert (
            await discover_onvif_substream(
                _MAIN,
                main_width=2560,
                source_url=origin,
                onvif_username=_USER,
                onvif_password=_PASSWORD,
            )
            is None
        )


async def test_same_primary_uri_cannot_be_a_secondary():
    async with _bridge(profiles=[("main", "input-1", _MAIN), ("sub", "input-1", _MAIN)]) as (
        origin,
        _,
        _,
    ):
        assert (
            await discover_onvif_substream(
                _MAIN,
                main_width=2560,
                source_url=origin,
                onvif_username=_USER,
                onvif_password=_PASSWORD,
            )
            is None
        )


async def test_foreign_events_host_is_never_contacted():
    async with _bridge() as (origin, _, requests):
        assert (
            await discover_onvif_substream(
                _MAIN,
                main_width=2560,
                source_url=origin.replace("127.0.0.1", "127.0.0.2"),
                onvif_username=_USER,
                onvif_password=_PASSWORD,
            )
            is None
        )
        assert requests == []


async def test_clock_redirect_is_not_followed():
    received = []

    async def sink(request):
        received.append(request.path)
        return web.Response()

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", sink)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        async with _bridge(
            redirect="GetSystemDateAndTime", redirect_target=f"http://127.0.0.1:{port}/sink"
        ) as (origin, _, requests):
            result = await discover_onvif_substream(
                _MAIN,
                main_width=2560,
                source_url=origin,
                onvif_username=_USER,
                onvif_password=_PASSWORD,
            )
            assert result is not None
            assert any(op == "GetSystemDateAndTime" for _, op in requests)
            assert received == []
    finally:
        await runner.cleanup()


def test_rtsps_default_port_matches_project_convention():
    from urllib.parse import urlparse

    from keystone.onvif_substream import _build_rtsp_url

    main = urlparse("rtsps://192.0.2.10/main")
    assert _build_rtsp_url("rtsps://192.0.2.10:322/sub", main, strict_origin=True) == (
        "rtsps://192.0.2.10:322/sub"
    )
    assert _build_rtsp_url("rtsps://192.0.2.10:554/sub", main, strict_origin=True) is None


@pytest.mark.parametrize(
    ("profiles", "expected"),
    [
        ([("main", None, _MAIN), ("sub", "input-1", _SUB)], "no usable Media profiles"),
        ([("main", "input-1", _OTHER), ("sub", "input-1", _SUB)], "paired primary source"),
        (
            [("main", "input-1", _MAIN), ("sub", "input-1", _SUB), ("alias", "input-2", _SUB)],
            "stream URI is shared",
        ),
        (
            [("main", "input-1", _MAIN), ("sub", "input-1", "rtsp://127.0.0.2:554/sub")],
            "outside paired origin",
        ),
    ],
)
async def test_rejection_diagnostics_do_not_expose_credentials(profiles, expected, caplog):
    with caplog.at_level(logging.DEBUG, logger="keystone.onvif_substream"):
        async with _bridge(profiles=profiles) as (origin, _, _):
            assert (
                await discover_onvif_substream(
                    _MAIN,
                    main_width=2560,
                    source_url=origin,
                    onvif_username=_USER,
                    onvif_password=_PASSWORD,
                )
                is None
            )
    assert expected in caplog.text
    for sensitive in (_USER, _PASSWORD, "paired-test-password", _MAIN, origin):
        assert sensitive not in caplog.text


async def test_discovery_exception_does_not_log_credentials(tmp_path, monkeypatch, caplog):
    async def fail(*args, **kwargs):
        raise ValueError(f"failed to connect to {_MAIN}")

    monkeypatch.setattr("keystone.aiport.discover_onvif_substream", fail)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda *_: None)
    monkeypatch.setattr(AiPortService, "_relay_vaapi_transcode", lambda *_: None)
    cfg = _config(tmp_path, "http://192.0.2.1/onvif/events_service")
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=object())
    try:
        with caplog.at_level(logging.DEBUG, logger="keystone.aiport"):
            await svc._handle_onvif_stream_control(
                {"deviceID": _MAC, "streamUrl": _MAIN, "width": 2560}
            )
            task = svc._cameras[_MAC].substream_task
            assert task is not None
            await task
        assert "ValueError" in caplog.text
        assert _MAIN not in caplog.text and "paired-test-password" not in caplog.text
    finally:
        await svc.stop()


async def test_readiness_failure_does_not_log_remote_details(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("TEST_BRIDGE_PASSWORD", _PASSWORD)
    monkeypatch.setattr(AiPortService, "_ensure_analyzer", lambda *_: None)
    monkeypatch.setattr(AiPortService, "_relay_vaapi_transcode", lambda *_: None)
    monkeypatch.setattr(FlvStreamRelay, "start", lambda *_: None)

    async def fail_ready(relay, **kwargs):
        relay.last_error = f"remote error {_MAIN}"
        return False

    monkeypatch.setattr(FlvStreamRelay, "wait_until_ready", fail_ready)
    profiles = [("main", "input-1", _MAIN), ("sensitive-profile", "input-1", _SUB)]
    async with _bridge(profiles=profiles) as (origin, _, _):
        cfg = _config(tmp_path, origin, opt_in=True)
        svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=object())
        try:
            await svc._handle_onvif_stream_control(
                {"deviceID": _MAC, "streamUrl": _MAIN, "width": 2560}
            )
            task = svc._cameras[_MAC].substream_task
            assert task is not None
            await task
            assert not svc._cameras[_MAC].substream_ready
            assert "failed readiness probe" in caplog.text
            for sensitive in (_MAIN, "paired-test-password", "sensitive-profile", _PASSWORD):
                assert sensitive not in caplog.text
        finally:
            await svc.stop()


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("mismatch", [True, False])
async def test_header_cannot_select_relay(version, mismatch, tmp_path, monkeypatch):
    # The unrelated header names A while both response bodies describe B.
    profiles = [("main", "B", _OTHER), ("sub", "B", _OTHER + "-sub")] if mismatch else None
    fetched = []
    async with _bridge(profiles=profiles, version=version, variant="header", fetched=fetched) as (
        origin,
        _,
        _,
    ):
        async with _relay(tmp_path, monkeypatch, origin) as (_, cam):
            assert fetched == ["main", "sub"]
            assert cam.relay.rtsp_url == _MAIN
            sub = cam.substream_relay
            if mismatch:
                assert sub is None, (sub.rtsp_url, set(sub.active_channels))
                assert set(cam.relay.active_channels) == {"video1", "video2", "video3"}
            else:
                assert sub is not None and sub.rtsp_url == _MAIN.replace("/main?", "/sub?")
                assert set(sub.active_channels) == {"video2", "video3"}


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "variant",
    [
        "missing",
        "duplicate",
        "conflicting",
        "wrong_namespace",
        "wrong_uri_namespace",
        "wrong_wrapper",
        "extra_body",
        "secondary_duplicate",
        "two_responses",
        "wrong_operation",
        "blank",
        "nested",
        "double_source",
        "mixed_source",
    ],
)
async def test_malformed_response_keeps_main(version, variant, tmp_path, monkeypatch):
    async with _bridge(version=version, variant=variant) as (origin, _, _):
        async with _relay(tmp_path, monkeypatch, origin) as (_, cam):
            assert cam.substream_relay is None
            assert set(cam.relay.active_channels) == {"video1", "video2", "video3"}


@pytest.mark.parametrize(("version", "variant"), [(1, None), (2, None), (2, "legacy")])
@pytest.mark.parametrize("auth", ["wsse", "digest"])
@pytest.mark.parametrize("media_auth", ["wsse", "digest"])
async def test_service_auth_and_both_uris(version, variant, auth, media_auth):
    fetched, unexpected = [], []
    async with _bridge(
        version=version,
        variant=variant,
        auth=auth,
        media_auth=media_auth,
        fetched=fetched,
        unexpected_wsse=unexpected,
    ) as (origin, _, requests):
        result = await _discover(origin)
    assert not unexpected
    assert result is not None and result.url == _MAIN.replace("/main?", "/sub?")
    assert fetched == ["main", "sub"]
    assert sum(op == "GetProfiles" for _, op in requests) == 2


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(("mode", "limit"), [("wsse", 2), ("digest", 3)])
async def test_invalid_media_credentials_are_bounded(version, mode, limit):
    async with _bridge(version=version, auth="open", media_auth=mode) as (origin, _, requests):
        assert await _discover(origin, invalid=True) is None
    assert sum(op == "GetProfiles" for _, op in requests) == limit
    assert all(op != "GetStreamUri" for _, op in requests)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    ("token", "source", "uri"),
    [
        ("sub", None, _SUB),
        ("sub", "", _SUB),
        ("sub", "A,A", _SUB),
        ("sub", "A,B", _SUB),
        ("sub", "B", _SUB),
        ("main", "A", _SUB),
        ("", "A", _SUB),
        ("sub", "A", "rtsp://192.0.2.1/sub"),
        ("sub", "A", _MAIN),
    ],
)
async def test_strict_profile_identity(version, token, source, uri):
    profiles = [("main", "A", _MAIN), (token, source, uri)]
    async with _bridge(version=version, profiles=profiles) as (origin, _, _):
        assert await _discover(origin) is None


async def test_media2_does_not_inherit_media1_wsse():
    unexpected, fetched = [], []
    async with _bridge(
        auth="digest",
        version=2,
        try_media1_first=True,
        unexpected_wsse=unexpected,
        fetched=fetched,
    ) as (origin, _, requests):
        result = await _discover(origin)
    assert requests.count(("/onvif/first", "GetProfiles")) == 2
    assert not unexpected
    assert result is not None and result.url == _MAIN.replace("/main?", "/sub?")
    assert fetched == ["main", "sub"]
