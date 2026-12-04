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
from keystone.control import CommandError, ControlService, DeviceStateStore
from keystone.discovery import DISCOVERY_MCAST_GROUP, DiscoveryService, DiscoveryTarget
from keystone.tls import (
    build_client_ssl_context,
    build_server_ssl_context,
    cert_fingerprint_sha256,
    ensure_device_certificate,
)
from keystone.ucp4 import decode_message, make_response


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


async def test_unadopted_control_waits_for_adopt_and_logs_unexpected_mgmt_requests(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    synced = asyncio.Event()
    seen_headers: list[dict[str, str]] = []

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        seen_headers.append(dict(request.headers))
        # Simulate Protect 7.3+ device-service (no Sec-WebSocket-Protocol echoed)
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
        # Before /api/adopt, Keystone must not open :7442 (unadopted :7442 connections are
        # rejected by Protect with 403 before host is recorded, creating an un-adoptable @ null card).
        await asyncio.sleep(0.15)
        assert seen_headers == []
        assert ctrl.connected is False
        assert ctrl.connections == 0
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

        assert await _post_adopt(cfg, token="fresh-adopt-token", protocol="WSS") == 200

        await asyncio.wait_for(synced.wait(), timeout=3)
        await _wait_until(lambda: ctrl.store.adopted and ctrl.connected)
        assert len(seen_headers) == 1
        assert seen_headers[0]["x-token"] == "fresh-adopt-token"
        assert seen_headers[0]["x-adopted"] == "false"
        assert ctrl.last_error is None
        assert "token" not in (ctrl.store.state.get("management") or {})


async def test_stalled_control_handshake_times_out_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import keystone.control as control_mod

    monkeypatch.setattr(control_mod, "_WS_HANDSHAKE_TIMEOUT_S", 0.05)
    release_first = asyncio.Event()
    synced = asyncio.Event()
    attempts = 0

    async def ws_handler(request: web.Request) -> web.StreamResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await release_first.wait()
            return web.Response(status=500)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await _answer_timesync(ws)
        synced.set()
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(tmp_path, ws_handler, pending_token="retry-token") as (ctrl, _cfg):
        try:
            await ctrl.start()
            await asyncio.wait_for(synced.wait(), timeout=4)
            await _wait_until(lambda: ctrl.store.adopted and ctrl.connected)
            assert attempts >= 2
            assert ctrl.last_error is None
        finally:
            release_first.set()


async def test_discovery_unicast_announce_loop_sends_0x2f_and_stops_when_adopted():
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.setblocking(False)
    recv_port = receiver.getsockname()[1]

    adopted_flag = False
    bad_target = DiscoveryTarget(
        mac="020000000001",
        advertise_ip="2001:db8::1",  # IPv6 is invalid for v1 IPv4 discovery; must not block siblings
        hostname="keystone-ipv6",
        info_provider=lambda: {
            "mac": "020000000001",
            "type": "UP-AI-KEY",
            "sysid": "0xa5f0",
            "version": "2.2.8",
            "uptime": 5,
        },
        adopted_provider=lambda: adopted_flag,
    )
    target = DiscoveryTarget(
        mac="021122334455",
        advertise_ip="192.0.2.50",
        hostname="keystone-vlan",
        info_provider=lambda: {
            "mac": "021122334455",
            "type": "UP-AI-KEY",
            "sysid": "0xa5f0",
            "version": "2.2.8",
            "uptime": 5,
        },
        adopted_provider=lambda: adopted_flag,
    )
    svc = DiscoveryService(
        port=0,
        targets=[bad_target, target],
        unicast_controller_host="127.0.0.1",
        unicast_controller_port=recv_port,
        unicast_interval_s=0.05,
    )
    loop = asyncio.get_running_loop()
    try:
        await svc.start()
        pkt = await asyncio.wait_for(loop.sock_recv(receiver, 4096), timeout=3)
        expected_primary = b"\x2f\x00\x0a" + bytes.fromhex("021122334455") + bytes([192, 0, 2, 50])
        assert expected_primary in pkt
        assert svc.status()["unicastAnnounces"] >= 1
        assert svc.status()["replyAttempts"] == 0

        adopted_flag = True
        await _wait_until(lambda: svc._unicast_task is not None and svc._unicast_task.done())
    finally:
        await svc.stop()
        receiver.close()


async def test_cli_announce_sends_unicast_v1_packet_and_validates_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    from keystone.cli import main as cli_main

    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(2.0)
    recv_port = receiver.getsockname()[1]

    state_dir = tmp_path / "state"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"state_dir: {state_dir}\n"
        "controller:\n"
        "  host: 127.0.0.1\n"
        "device:\n"
        "  hostname: keystone-cli\n"
        "  advertise_ip: 192.0.2.77\n",
        encoding="utf-8",
    )

    try:
        # Fails cleanly when no port is given.
        assert cli_main(["announce", "-c", str(cfg_path)]) == 1
        assert "ss -ulpn | grep unifi-protect" in capsys.readouterr().err

        # Fails cleanly before Keystone has persisted a device MAC (and does not create state).
        assert cli_main(["announce", "-c", str(cfg_path), "--port", str(recv_port)]) == 1
        assert "Start Keystone first" in capsys.readouterr().err
        assert not (state_dir / "device-state.json").exists()

        # Persisted MAC is announced without mutating device-state.json.
        store = DeviceStateStore(state_dir, "0266778899AA")
        before_bytes = store.path.read_bytes()
        assert cli_main(["announce", "-c", str(cfg_path), "--port", str(recv_port)]) == 0
        out = capsys.readouterr().out
        assert "0266778899AA" in out
        assert f"127.0.0.1:{recv_port}" in out
        assert store.path.read_bytes() == before_bytes

        pkt, _addr = receiver.recvfrom(4096)
        expected_primary = b"\x2f\x00\x0a" + bytes.fromhex("0266778899AA") + bytes([192, 0, 2, 77])
        assert expected_primary in pkt
        assert b"UP-AI-KEY" in pkt

        # Persisted daemon MAC wins over an un-restarted config MAC edit, and a broken AI Key
        # target (e.g. IPv6 advertise_ip) does not prevent announcing a valid AI Port sibling.
        DeviceStateStore(state_dir / "aiport", "02123456789A")
        cfg_path.write_text(
            f"state_dir: {state_dir}\n"
            "controller:\n"
            "  host: 127.0.0.1\n"
            "device:\n"
            "  hostname: keystone-cli\n"
            "  mac: 02FFFFFF0001\n"
            "  advertise_ip: 2001:db8::1\n"
            "aiport:\n"
            "  enabled: true\n"
            "  hostname: keystone-aiport\n"
            "  advertise_ip: 192.0.2.88\n",
            encoding="utf-8",
        )
        assert cli_main(["announce", "-c", str(cfg_path), "--port", str(recv_port)]) == 1
        io = capsys.readouterr()
        assert "0266778899AA" in io.err
        assert "02FFFFFF0001" not in io.err
        assert "02123456789A" in io.out
        pkt_ap, _addr = receiver.recvfrom(4096)
        expected_ap = b"\x2f\x00\x0a" + bytes.fromhex("02123456789A") + bytes([192, 0, 2, 88])
        assert expected_ap in pkt_ap
    finally:
        receiver.close()

    # Invalid discovery_controller_port is rejected by config validation.
    bad_cfg = Config(state_dir=tmp_path / "bad_state")
    bad_cfg.device.discovery_controller_port = 70000
    with pytest.raises(ValueError, match="discovery_controller_port"):
        bad_cfg.resolve_defaults()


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


async def test_protect_ai_settings_merge_warnings_and_basic_mode_guard(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    from keystone.app import KeystoneRuntime

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.stt.enabled = True
    cfg.vision.provider = "ollama"
    cfg.vision.model = "qwen3.5:9b"
    cfg.resolve_defaults()

    store = DeviceStateStore(cfg.state_dir)
    dispatched: list[dict] = []

    async def fake_job(job: dict) -> dict:
        dispatched.append(job)
        return {"status": "queued"}

    ctrl = ControlService(
        cfg,
        store,
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=fake_job,
        queue_status=lambda: {},
    )

    # Unadopted device never surfaces stale Protect-side settings.
    assert ctrl.protect_ai_settings == {}

    store.state["adopted"] = True
    store.save()

    caplog.set_level("INFO", logger="keystone.control")

    # Protect 7.4 pushes enableSTT=false on fresh adoption behind Basic Understanding (On/All).
    push = {
        "deepModeSupported": True,
        "enableFaceEnhance": True,
        "enableFaceRecognize": False,
        "enableLprRecognize": False,
        "enableRAM": True,
        "enableSTT": False,
        "region": "US",
    }
    assert await ctrl._dispatch_command("changeAiInferAgentSettings", push) == push
    assert ctrl.protect_ai_settings == {
        "ram": True,
        "stt": False,
        "faceRecognition": False,
        "lpr": False,
        "faceEnhance": True,
    }
    stt_warnings = [r for r in caplog.records if r.levelname == "WARNING" and "enableSTT=false" in r.message]
    assert len(stt_warnings) == 1
    assert "Basic Understanding" in stt_warnings[0].message

    # Repeated enableSTT=false pushes do not spam the warning log.
    assert await ctrl._dispatch_command("changeAiInferAgentSettings", push) == push
    assert len([r for r in caplog.records if r.levelname == "WARNING" and "enableSTT=false" in r.message]) == 1

    # Syncing modelMode="basic" is acknowledged and must not clobber enable* settings.
    assert await ctrl._dispatch_command("changeAiInferAgentSettings", {"modelMode": "basic"}) == {
        "modelMode": "basic"
    }
    assert ctrl.protect_ai_settings["stt"] is False
    assert ctrl.protect_ai_settings["ram"] is True

    # Deep mode is rejected cleanly because Keystone stays in Basic Understanding.
    with pytest.raises(CommandError) as exc_info:
        await ctrl._dispatch_command("changeAiInferAgentSettings", {"modelMode": "deep"})
    assert exc_info.value.code == 95
    ff = ctrl.get_info()["featureFlags"]
    assert ff["aiMode"] == "basic"
    assert ff["supportDeepMode"] is False
    assert ff["supportVlm"] is False

    # recognizeKeyFrames with postVLM=false records aiSummary=False and still dispatches the job.
    caplog.clear()
    await ctrl._dispatch_command(
        "recognizeKeyFrames",
        {"camera": "cam1", "event": "ev1", "ramType": "video", "postVLM": False},
    )
    assert len(dispatched) == 1
    assert ctrl.protect_ai_settings["aiSummary"] is False
    assert any("postVLM=false" in r.message for r in caplog.records)

    # /api/status surfaces protectAiSettings, stt.protectEnabled, and vision.protectAiSummary.
    fake_stt = SimpleNamespace(status=lambda: {"ready": True, "model": "whisper-base"})
    runtime = KeystoneRuntime(cfg, stt=fake_stt)  # type: ignore[arg-type]
    runtime.store = store
    runtime.control = ctrl
    status = runtime.get_status()
    assert status["control"]["protectAiSettings"]["stt"] is False
    assert status["control"]["protectAiSettings"]["aiSummary"] is False
    assert status["stt"]["protectEnabled"] is False
    assert status["vision"]["protectAiSummary"] is False

    # Turning both on in Protect clears the disabled flags.
    caplog.clear()
    await ctrl._dispatch_command("changeAiInferAgentSettings", {**push, "enableSTT": True})
    await ctrl._dispatch_command(
        "recognizeKeyFrames",
        {"camera": "cam1", "event": "ev2", "ramType": "video", "postVLM": True},
    )
    assert ctrl.protect_ai_settings["stt"] is True
    assert ctrl.protect_ai_settings["aiSummary"] is True
    assert any("enableSTT=true" in r.message for r in caplog.records)
    assert any("postVLM=true" in r.message for r in caplog.records)
    status_on = runtime.get_status()
    assert status_on["stt"]["protectEnabled"] is True
    assert status_on["vision"]["protectAiSummary"] is True

    # In Selected Only mode, an event from another camera with postVLM=false must not flip
    # console-wide aiSummary back to False or log a misleading transition while cam1 has it on.
    caplog.clear()
    await ctrl._dispatch_command(
        "recognizeKeyFrames",
        {"camera": "cam2", "event": "ev3", "ramType": "video", "postVLM": False},
    )
    assert ctrl.protect_ai_settings["aiSummary"] is True
    assert not caplog.records

    # If the enabled camera itself switches to postVLM=false, aiSummary transitions to False once.
    await ctrl._dispatch_command(
        "recognizeKeyFrames",
        {"camera": "cam1", "event": "ev4", "ramType": "video", "postVLM": False},
    )
    assert ctrl.protect_ai_settings["aiSummary"] is False
    assert any("postVLM=false" in r.message for r in caplog.records)

    # Re-adoption clears prior Protect settings so timeSync and a mode-only update do not
    # republish stale flags from the previous adoption.
    await ctrl._dispatch_command("changeAiInferAgentSettings", {**push, "enableSTT": False})
    assert ctrl.protect_ai_settings["stt"] is False
    ctrl._set_password(cfg.device.username, "rotated-pw")

    class _Transport:
        def get_extra_info(self, key: str, default=None):
            return ("127.0.0.1", 54321) if key == "peername" else default

    readopt_req = make_mocked_request(
        "POST",
        "/api/readopt",
        headers={"Content-Type": "application/json"},
        transport=_Transport(),  # type: ignore[arg-type]
    )
    readopt_req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0,
        result={
            "username": cfg.device.username,
            "password": "rotated-pw",
            "protocol": "wss",
            "token": "new-tok",
            "hosts": ["127.0.0.1:7442"],
        },
    )

    resp = await ctrl._http_adopt(readopt_req)
    assert resp.status == 200
    assert ctrl.protect_ai_settings == {}

    ctrl._time_sync_id = "ts-readopt"
    ctrl._pending_token = "new-tok"
    await ctrl._handle_response({"id": "ts-readopt", "errorCode": 0}, {})
    assert store.adopted is True
    assert ctrl.protect_ai_settings == {}
    await ctrl._dispatch_command("changeAiInferAgentSettings", {"modelMode": "basic"})
    assert ctrl.protect_ai_settings == {}
