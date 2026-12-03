from __future__ import annotations

import asyncio
import socket
import ssl
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from cryptography import x509
from cryptography.hazmat.primitives import serialization

from keystone.config import Config
from keystone.control import ControlService, DeviceStateStore
from keystone.discovery import DISCOVERY_MCAST_GROUP, DiscoveryService, DiscoveryTarget
from keystone.tls import (
    build_client_ssl_context,
    build_server_ssl_context,
    cert_fingerprint_sha256,
    ensure_device_certificate,
)
from keystone.ucp4 import decode_message, make_request, make_response


async def _wait_until(predicate, *, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("Condition was not met before timeout")
        await asyncio.sleep(0.01)


@asynccontextmanager
async def _control_fixture(
    tmp_path: Path,
    ws_handler,
    *,
    profile: str = "device-service",
    adopted: bool = False,
    pending_token: str | None = None,
):
    ctrl_dir = tmp_path / "controller"
    ctrl_cert, ctrl_key = ensure_device_certificate(ctrl_dir, "021122334455", "127.0.0.1")
    ctrl_ssl = build_server_ssl_context(ctrl_cert, ctrl_key)
    ctrl_der = x509.load_pem_x509_certificate(ctrl_cert.read_bytes()).public_bytes(
        serialization.Encoding.DER
    )
    ctrl_fp = cert_fingerprint_sha256(ctrl_der)

    ctrl_app = web.Application()
    ctrl_app.router.add_get("/", ws_handler)
    ctrl_runner = web.AppRunner(ctrl_app, access_log=None)
    await ctrl_runner.setup()
    await web.TCPSite(ctrl_runner, "127.0.0.1", 0, ssl_context=ctrl_ssl).start()
    control_port = ctrl_runner.addresses[0][1]

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = control_port
    cfg.controller.control_profile = profile
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.device.bind_host = "127.0.0.1"
    cfg.resolve_defaults()

    store = DeviceStateStore(cfg.state_dir)
    if adopted:
        store.state["adopted"] = True
    if pending_token:
        store.state["management"] = {
            "hosts": [f"127.0.0.1:{control_port}"],
            "protocol": "wss",
            "mode": 0,
            "token": pending_token,
        }
    store.save()

    dev_cert, dev_key = ensure_device_certificate(cfg.state_dir, store.mac, "127.0.0.1")
    client_ssl = build_client_ssl_context(dev_cert, dev_key)
    server_ssl = build_server_ssl_context(dev_cert, dev_key)

    async def noop_job(_job):
        return {"ok": True}

    ctrl = ControlService(
        cfg,
        store,
        client_ssl_context=client_ssl,
        expected_fingerprint=ctrl_fp,
        job_handler=noop_job,
        queue_status=lambda: {"queued": 0, "active": 0},
    )

    mgmt_runner = web.AppRunner(ctrl.create_mgmt_app(), access_log=None)
    await mgmt_runner.setup()
    await web.TCPSite(mgmt_runner, "127.0.0.1", 0, ssl_context=server_ssl).start()
    cfg.device.mgmt_port = mgmt_runner.addresses[0][1]

    try:
        yield ctrl, cfg
    finally:
        await ctrl.stop()
        await mgmt_runner.cleanup()
        await ctrl_runner.cleanup()


async def _answer_timesync(ws: web.WebSocketResponse) -> None:
    frame = await ws.receive()
    assert frame.type == aiohttp.WSMsgType.BINARY
    msg = decode_message(frame.data)
    assert msg.header.get("action") == "timeSync"
    t0 = msg.body["t0"]
    await ws.send_bytes(
        make_response(msg.header["id"], {"t0": t0, "t1": t0 + 1, "t2": t0 + 2})
    )


async def _post_adopt(
    cfg: Config,
    *,
    token: str,
    path: str = "/api/adopt",
    protocol: str = "wss",
) -> int:
    insecure = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    insecure.check_hostname = False
    insecure.verify_mode = ssl.CERT_NONE
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=insecure)) as sess:
        async with sess.post(
            f"https://127.0.0.1:{cfg.device.mgmt_port}{path}",
            json={
                "username": "ubnt",
                "password": "ubnt",
                "protocol": protocol,
                "mode": 0,
                "token": token,
                "hosts": [f"127.0.0.1:{cfg.controller.control_port}"],
            },
        ) as resp:
            return resp.status


@pytest.mark.parametrize(
    ("enabled", "backend", "expected"),
    [
        (True, "clip", True),
        (False, "clip", False),
        (True, "ollama", False),
    ],
)
def test_person_reid_feature_flag(enabled, backend, expected):
    config = Config()
    config.embeddings.enabled = enabled
    config.embeddings.backend = backend
    service = ControlService(
        config,
        SimpleNamespace(mac="", adopted=False),
        client_ssl_context=None,
        expected_fingerprint="",
        job_handler=None,
        queue_status=None,
    )
    assert service.get_info()["featureFlags"]["supportPersonReId"] == {
        "enabled": expected,
        "version": "v1",
    }


def test_control_profile_validation_and_normalization():
    cfg = Config()
    cfg.controller.control_profile = " Device-Service "
    cfg.validate_controller()
    assert cfg.controller.control_profile == "device-service"

    cfg.controller.control_profile = "UCP4"
    cfg.validate_controller()
    assert cfg.controller.control_profile == "ucp4"

    cfg.controller.control_profile = "invalid"
    with pytest.raises(ValueError, match="control_profile"):
        cfg.validate_controller()


async def test_unadopted_control_announces_without_subprotocol_errors_then_adopts(tmp_path: Path):
    announced = asyncio.Event()
    synced = asyncio.Event()
    seen_headers: list[dict[str, str]] = []

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        seen_headers.append(dict(request.headers))
        # Simulate Protect 7.3+ device-service (no Sec-WebSocket-Protocol echoed)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if not request.headers.get("x-token") and request.headers.get("x-adopted") != "true":
            announced.set()
            await ws.close(code=1008, message=b"Not adopted yet")
            return ws
        await _answer_timesync(ws)
        synced.set()
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(tmp_path, ws_handler) as (ctrl, cfg):
        await ctrl.start()
        # Before /api/adopt, Keystone announces once to :7442 (so UNVRs without UDP 10001 still
        # see the AI Key) without raising UCP4Error: Unexpected WebSocket subprotocol: None.
        await asyncio.wait_for(announced.wait(), timeout=3)
        await asyncio.sleep(0.15)
        assert len(seen_headers) == 1
        assert seen_headers[0]["x-adopted"] == "false"
        assert "x-token" not in seen_headers[0]
        assert ctrl.connected is False
        assert ctrl.connections == 0
        assert ctrl.last_error is None

        assert await _post_adopt(cfg, token="fresh-adopt-token", protocol="WSS") == 200

        await asyncio.wait_for(synced.wait(), timeout=3)
        await _wait_until(lambda: ctrl.store.adopted and ctrl.connected)
        assert len(seen_headers) == 2
        assert seen_headers[1]["x-token"] == "fresh-adopt-token"
        assert seen_headers[1]["x-adopted"] == "false"
        assert ctrl.last_error is None
        assert "token" not in (ctrl.store.state.get("management") or {})


async def test_unadopted_announce_holds_open_socket_readonly_until_adopt(tmp_path: Path):
    announced = asyncio.Event()
    unadopted_closed = asyncio.Event()
    synced = asyncio.Event()
    unadopted_replies: list[bytes] = []

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if not request.headers.get("x-token") and request.headers.get("x-adopted") != "true":
            announced.set()
            # Sending a command on an unadopted socket must be ignored (no replies or mutations).
            _, wire = make_request("getInfo", {})
            await ws.send_bytes(wire)
            async for frame in ws:
                if frame.type == aiohttp.WSMsgType.BINARY:
                    unadopted_replies.append(frame.data)
            unadopted_closed.set()
            return ws
        await _answer_timesync(ws)
        synced.set()
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(tmp_path, ws_handler) as (ctrl, cfg):
        await ctrl.start()
        await asyncio.wait_for(announced.wait(), timeout=3)
        await asyncio.sleep(0.1)
        assert unadopted_replies == []
        assert ctrl.connected is False
        assert ctrl.last_error is None

        assert await _post_adopt(cfg, token="held-adopt-token") == 200

        await asyncio.wait_for(unadopted_closed.wait(), timeout=3)
        await asyncio.wait_for(synced.wait(), timeout=3)
        await _wait_until(lambda: ctrl.store.adopted and ctrl.connected)
        assert unadopted_replies == []
        assert ctrl.last_error is None


async def test_unadopted_announce_http_401_is_quiet_and_adopts_on_request(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    announced = asyncio.Event()
    synced = asyncio.Event()

    async def ws_handler(request: web.Request) -> web.StreamResponse:
        if not request.headers.get("x-token") and request.headers.get("x-adopted") != "true":
            announced.set()
            return web.Response(status=401, text="Unauthorized")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await _answer_timesync(ws)
        synced.set()
        async for _ in ws:
            pass
        return ws

    caplog.set_level("WARNING", logger="keystone.control")
    async with _control_fixture(tmp_path, ws_handler) as (ctrl, cfg):
        await ctrl.start()
        await asyncio.wait_for(announced.wait(), timeout=3)
        await asyncio.sleep(0.1)
        assert ctrl.connected is False
        assert ctrl.last_error is None
        assert caplog.records == []

        insecure = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        insecure.check_hostname = False
        insecure.verify_mode = ssl.CERT_NONE
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=insecure)) as sess:
            async with sess.post(
                f"https://127.0.0.1:{cfg.device.mgmt_port}/api/adopt_layer3", json={}
            ) as resp_404:
                assert resp_404.status == 404
            assert "Unexpected management request POST '/api/adopt_layer3'" in caplog.text

            caplog.clear()
            async with sess.get(
                f"https://127.0.0.1:{cfg.device.mgmt_port}/bad%0Ainjected"
            ) as resp_injected:
                assert resp_injected.status == 404
            assert len(caplog.records) == 1
            assert "\n" not in caplog.records[0].getMessage()
            assert "'/bad\\ninjected'" in caplog.records[0].getMessage()

        assert await _post_adopt(cfg, token="after-401-token") == 200

        await asyncio.wait_for(synced.wait(), timeout=3)
        await _wait_until(lambda: ctrl.store.adopted and ctrl.connected)


async def test_adopt_interrupts_stalled_unadopted_announce_immediately(tmp_path: Path):
    announce_started = asyncio.Event()
    release_stalled_announce = asyncio.Event()
    synced = asyncio.Event()
    seen_tokens: list[str | None] = []

    async def ws_handler(request: web.Request) -> web.StreamResponse:
        token = request.headers.get("x-token")
        seen_tokens.append(token)
        if not token and request.headers.get("x-adopted") != "true":
            announce_started.set()
            await release_stalled_announce.wait()
            return web.Response(status=401)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await _answer_timesync(ws)
        synced.set()
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(tmp_path, ws_handler) as (ctrl, cfg):
        try:
            await ctrl.start()
            await asyncio.wait_for(announce_started.wait(), timeout=3)

            # Controller never answers the unadopted upgrade; /api/adopt must interrupt it
            # immediately rather than waiting behind the stalled handshake.
            assert await _post_adopt(cfg, token="interrupt-adopt-token") == 200

            await asyncio.wait_for(synced.wait(), timeout=3)
            await _wait_until(lambda: ctrl.store.adopted and ctrl.connected)
            assert seen_tokens == [None, "interrupt-adopt-token"]
            assert ctrl.last_error is None
            assert "token" not in (ctrl.store.state.get("management") or {})
        finally:
            release_stalled_announce.set()


async def test_stalled_unadopted_announce_times_out_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import keystone.control as control_mod

    monkeypatch.setattr(control_mod, "_WS_HANDSHAKE_TIMEOUT_S", 0.05)
    release_first = asyncio.Event()
    retried = asyncio.Event()
    attempts = 0

    async def ws_handler(request: web.Request) -> web.StreamResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await release_first.wait()
            return web.Response(status=401)
        retried.set()
        return web.Response(status=401)

    async with _control_fixture(tmp_path, ws_handler) as (ctrl, _cfg):
        try:
            await ctrl.start()
            await asyncio.wait_for(retried.wait(), timeout=3)
            assert attempts >= 2
            await _wait_until(lambda: ctrl.last_error is None)
        finally:
            release_first.set()


async def test_discovery_multicast_joins_advertise_ip_and_default_interface(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    joined_mreqs: list[tuple[str, str]] = []
    fail_specific = False
    fail_default = False

    class _FakeSocket:
        def setsockopt(self, level: int, optname: int, value) -> None:
            if level == socket.IPPROTO_IP and optname == socket.IP_ADD_MEMBERSHIP:
                group = socket.inet_ntoa(value[:4])
                iface = socket.inet_ntoa(value[4:8])
                joined_mreqs.append((group, iface))
                if fail_specific and iface != "0.0.0.0":
                    raise OSError("Cannot assign requested address")
                if fail_default and iface == "0.0.0.0":
                    raise OSError("Address already in use")

        def bind(self, addr) -> None:
            pass

        def setblocking(self, flag: bool) -> None:
            pass

    class _FakeTransport:
        def close(self) -> None:
            pass

    async def _fake_create_endpoint(factory, sock=None):
        return _FakeTransport(), factory()

    monkeypatch.setattr(socket, "socket", lambda *a, **kw: _FakeSocket())
    monkeypatch.setattr(asyncio.get_running_loop(), "create_datagram_endpoint", _fake_create_endpoint)

    target = DiscoveryTarget(
        mac="021122334455",
        advertise_ip="192.0.2.50",
        hostname="keystone",
        info_provider=lambda: {},
        adopted_provider=lambda: False,
    )
    svc = DiscoveryService(port=10001, targets=[target])
    caplog.set_level("WARNING", logger="keystone.discovery")

    # Joins both the advertised LAN IP and the default multicast interface (0.0.0.0).
    await svc.start()
    await svc.stop()
    assert joined_mreqs == [(DISCOVERY_MCAST_GROUP, "192.0.2.50"), (DISCOVERY_MCAST_GROUP, "0.0.0.0")]
    assert caplog.records == []

    # Duplicate-interface error on 0.0.0.0 is ignored when the explicit interface join succeeded.
    joined_mreqs.clear()
    fail_default = True
    await svc.start()
    await svc.stop()
    assert joined_mreqs == [(DISCOVERY_MCAST_GROUP, "192.0.2.50"), (DISCOVERY_MCAST_GROUP, "0.0.0.0")]
    assert caplog.records == []

    # Falls back to 0.0.0.0 if the advertised IP is not bound locally (e.g., NAT/override).
    joined_mreqs.clear()
    fail_default = False
    fail_specific = True
    await svc.start()
    await svc.stop()
    assert joined_mreqs == [(DISCOVERY_MCAST_GROUP, "192.0.2.50"), (DISCOVERY_MCAST_GROUP, "0.0.0.0")]
    assert caplog.records == []


async def test_previously_adopted_control_connects_immediately_without_token(tmp_path: Path):
    seen_headers: list[dict[str, str]] = []
    synced = asyncio.Event()

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        seen_headers.append(dict(request.headers))
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await _answer_timesync(ws)
        synced.set()
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(tmp_path, ws_handler, adopted=True) as (ctrl, _cfg):
        await ctrl.start()
        await asyncio.wait_for(synced.wait(), timeout=3)
        await _wait_until(lambda: ctrl.connected)
        assert seen_headers[0]["x-adopted"] == "true"
        assert "x-token" not in seen_headers[0]
        assert ctrl.last_error is None


async def test_subprotocol_negotiation_ucp4_and_mismatched_header(tmp_path: Path):
    # 1. Explicit ucp4 profile rejects an absent subprotocol with a helpful hint.
    async def no_proto(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(
        tmp_path / "ucp4_strict", no_proto, profile="ucp4", pending_token="tok"
    ) as (ctrl, _cfg):
        await ctrl.start()
        await _wait_until(lambda: ctrl.last_error is not None)
        assert "Unexpected WebSocket subprotocol: None" in ctrl.last_error
        assert "device-service" in ctrl.last_error
        assert ctrl.connections == 0

    # 2. device-service still rejects an explicitly mismatched Sec-WebSocket-Protocol header.
    async def wrong_proto(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        ws.headers["Sec-WebSocket-Protocol"] = "unexpected"
        await ws.prepare(request)
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(
        tmp_path / "wrong_header", wrong_proto, profile="device-service", pending_token="tok"
    ) as (ctrl, _cfg):
        await ctrl.start()
        await _wait_until(lambda: ctrl.last_error is not None)
        assert "Unexpected WebSocket subprotocol: 'unexpected'" in ctrl.last_error
        assert ctrl.connections == 0

    # 3. Negotiated ucp4 subprotocol succeeds under device-service too.
    synced = asyncio.Event()

    async def ucp4_proto(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("ucp4",))
        await ws.prepare(request)
        await _answer_timesync(ws)
        synced.set()
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(
        tmp_path / "ucp4_ok", ucp4_proto, profile="device-service", pending_token="tok"
    ) as (ctrl, _cfg):
        await ctrl.start()
        await asyncio.wait_for(synced.wait(), timeout=3)
        await _wait_until(lambda: ctrl.store.adopted and ctrl.connected)
        assert ctrl.last_error is None


async def test_abnormal_controller_close_records_error(tmp_path: Path):
    async def reject_close(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.close(code=1008, message=b"Token rejected")
        return ws

    async with _control_fixture(tmp_path, reject_close, pending_token="bad-token") as (ctrl, _cfg):
        await ctrl.start()
        await _wait_until(lambda: ctrl.last_error is not None)
        assert "close_code=1008" in ctrl.last_error


async def test_stale_timesync_does_not_consume_newer_readopt_token(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    store = DeviceStateStore(cfg.state_dir)
    store.state["management"] = {"token": "newer-token"}
    store.save()
    ctrl = ControlService(
        cfg,
        store,
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=lambda _: None,  # type: ignore[arg-type]
        queue_status=lambda: {},
    )
    ctrl._time_sync_id = "ts-1"
    ctrl._pending_token = "older-token"
    await ctrl._handle_response({"id": "ts-1", "errorCode": 0}, {"t0": 1, "t1": 2, "t2": 3})
    assert store.adopted is False
    assert store.state["management"]["token"] == "newer-token"


async def test_readopt_during_inflight_upgrade_replaces_socket_immediately(tmp_path: Path):
    first_upgrade_started = asyncio.Event()
    allow_first_upgrade = asyncio.Event()
    second_synced = asyncio.Event()
    seen_tokens: list[str | None] = []

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        token = request.headers.get("x-token")
        seen_tokens.append(token)
        if token == "initial-token":
            first_upgrade_started.set()
            await allow_first_upgrade.wait()
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if token == "replacement-token":
            await _answer_timesync(ws)
            second_synced.set()
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(tmp_path, ws_handler, pending_token="initial-token") as (ctrl, cfg):
        await ctrl.start()
        await asyncio.wait_for(first_upgrade_started.wait(), timeout=3)

        assert await _post_adopt(cfg, token="replacement-token", path="/api/readopt") == 200

        allow_first_upgrade.set()
        await asyncio.wait_for(second_synced.wait(), timeout=3)
        await _wait_until(lambda: ctrl.store.adopted and ctrl.connected)
        assert seen_tokens == ["initial-token", "replacement-token"]
        assert "token" not in (ctrl.store.state.get("management") or {})


async def test_adopt_accepts_hostname_resolved_peer_and_logs_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "unvr.example.invalid"
    cfg.controller.control_port = 7442
    cfg.device.advertise_ip = "192.0.2.50"
    cfg.resolve_defaults()

    store = DeviceStateStore(cfg.state_dir)
    ctrl = ControlService(
        cfg,
        store,
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=lambda _: None,  # type: ignore[arg-type]
        queue_status=lambda: {},
    )

    import keystone.auth as auth_mod

    monkeypatch.setattr(
        auth_mod.socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.10", 0))],
    )

    class _FakeTransport:
        def __init__(self, peer_ip: str) -> None:
            self._peer_ip = peer_ip

        def get_extra_info(self, key: str, default=None):
            return (self._peer_ip, 54321) if key == "peername" else default

    def _req(path: str, payload: dict, remote: str = "192.0.2.10"):
        req = make_mocked_request(
            "POST",
            path,
            headers={"Content-Type": "application/json"},
            transport=_FakeTransport(remote),  # type: ignore[arg-type]
        )
        req.json = lambda: asyncio.sleep(0, result=payload)  # type: ignore[method-assign]
        return req

    caplog.set_level("WARNING", logger="keystone.control")

    # Malformed port in hosts must return 400 (not 500) and log a warning.
    resp_bad_port = await ctrl._http_adopt(
        _req(
            "/api/adopt",
            {
                "username": "ubnt",
                "password": "ubnt",
                "protocol": "wss",
                "token": "tok",
                "hosts": ["192.0.2.10:notaport"],
            },
        )
    )
    assert resp_bad_port.status == 400
    assert "controller host mismatch" in caplog.text

    # Resolved controller IP in Protect's hosts list succeeds when controller.host is a hostname.
    resp_ok = await ctrl._http_adopt(
        _req(
            "/api/adopt",
            {
                "username": "ubnt",
                "password": "ubnt",
                "protocol": "wss",
                "token": "tok-hostname",
                "hosts": ["192.0.2.10:7442"],
            },
        )
    )
    assert resp_ok.status == 200
    assert store.state["management"]["token"] == "tok-hostname"

    # Rejecting an already-adopted device with valid rotated credentials logs a clear 409 warning.
    ctrl._set_password("ui", "Rotated#123")
    store.state["adopted"] = True
    store.save()
    caplog.clear()
    resp_409 = await ctrl._http_adopt(
        _req(
            "/api/adopt",
            {
                "username": "ui",
                "password": "Rotated#123",
                "protocol": "wss",
                "token": "tok-2",
                "hosts": ["192.0.2.10:7442"],
            },
        )
    )
    assert resp_409.status == 409
    assert "already adopted" in caplog.text

    # Invalid protocol logs a warning without leaking the token.
    caplog.clear()
    resp_bad_proto = await ctrl._http_adopt(
        _req(
            "/api/readopt",
            {
                "username": "ui",
                "password": "Rotated#123",
                "protocol": "http",
                "token": "secret-token-should-not-log",
                "hosts": ["192.0.2.10:7442"],
            },
        )
    )
    assert resp_bad_proto.status == 400
    assert "invalid adoption payload" in caplog.text
    assert "secret-token-should-not-log" not in caplog.text
