"""Loopback ONVIF bridge regressions for opt-in substream discovery."""

import base64
import hashlib
import logging
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from urllib.request import parse_http_list, parse_keqv_list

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


@asynccontextmanager
async def _bridge(
    *,
    profiles=None,
    auth="wsse",
    capabilities=False,
    xaddr="media_service",
    redirect=None,
    redirect_target="http://127.0.0.1:1/receive",
    config_tokens=None,
):
    """Serve synthetic ONVIF profiles on an ephemeral loopback port."""
    if profiles is None:
        profiles = [("main", "input-1", _MAIN), ("sub", "input-1", _SUB)]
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
        if auth == "wsse" and not _valid_wsse(body):
            return web.Response(status=401)
        if auth == "digest" and not _valid_digest(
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
            return web.Response(
                text=f"<Services><Service><Namespace>{_MEDIA}</Namespace>"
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
                source_xml = (
                    ""
                    if source is None
                    else (
                        f"<VideoSourceConfiguration{config_attr}>"
                        + "".join(
                            f"<SourceToken>{part}</SourceToken>" for part in source.split(",")
                        )
                        + "</VideoSourceConfiguration>"
                    )
                )
                width, height = (2560, 1440) if token.startswith("main") else (640, 480)
                entries.append(
                    f'<Profiles token="{token}">{source_xml}<VideoEncoderConfiguration>'
                    f"<Encoding>H264</Encoding><Resolution><Width>{width}</Width>"
                    f"<Height>{height}</Height></Resolution><RateControl>"
                    f"<FrameRateLimit>25</FrameRateLimit></RateControl>"
                    "</VideoEncoderConfiguration></Profiles>"
                )
            return web.Response(text="<Response>" + "".join(entries) + "</Response>")
        if operation == "GetStreamUri":
            token = ET.fromstring(body).find(".//{*}ProfileToken")
            uri = next(
                (uri for name, _, uri in profiles if token is not None and name == token.text), None
            )
            if uri is None:
                return web.Response(status=404)
            return web.Response(text="<Uri>" + uri.replace("&", "&amp;") + "</Uri>")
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


async def test_bridge_handoff_fallback_and_recovery(tmp_path, monkeypatch):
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
    async with _bridge(xaddr="absolute") as (origin, _, requests):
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
            assert sum(op == "GetProfiles" for _, op in requests) == 2
        finally:
            await svc.stop()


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
