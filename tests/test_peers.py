"""Dashboard peers: other Keystone instances listed in each instance's /api/status."""

from __future__ import annotations

import asyncio
import socket

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from zeroconf import ServiceInfo, ServiceStateChange

from keystone import peers as peers_mod
from keystone.brand import APP_VERSION
from keystone.config import load_config
from keystone.peers import (
    MAX_MDNS_PEERS,
    MAX_STATUS_BYTES,
    SERVICE_TYPE,
    PeerService,
    announce_address,
    summarize_peer_status,
)


def test_web_peers_and_mdns_from_yaml_and_env(tmp_path, monkeypatch) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "web:\n"
        "  peers: ['http://192.0.2.31:8088/', 'https://Peer.example:8443', 'http://192.0.2.31:8088']\n"
    )
    cfg = load_config(path)
    assert cfg.web.peers == ["http://192.0.2.31:8088", "https://peer.example:8443"]
    assert cfg.web.mdns is True

    monkeypatch.setenv("KEYSTONE_WEB_PEERS", " http://192.0.2.32:8088 , http://[2001:db8::5]:8088,")
    monkeypatch.setenv("KEYSTONE_WEB_MDNS", "false")
    cfg = load_config(path)
    assert cfg.web.peers == ["http://192.0.2.32:8088", "http://[2001:db8::5]:8088"]
    assert cfg.web.mdns is False


@pytest.mark.parametrize(
    "entry",
    ["192.0.2.31:8088", "ftp://192.0.2.31", "http://", "http://user:pw@192.0.2.31", "http://192.0.2.31/?x=1"],
)
def test_web_peers_rejects_invalid_urls(tmp_path, monkeypatch, entry) -> None:
    monkeypatch.delenv("KEYSTONE_CONFIG", raising=False)
    monkeypatch.setenv("KEYSTONE_WEB_PEERS", entry)
    with pytest.raises(ValueError, match=r"web\.peers: invalid entry"):
        load_config()


def _peer_status(mac: str = "02:00:00:00:00:31", **aiport) -> dict:
    return {
        "app": "Keystone",
        "version": "0.1.8",
        "mac": mac,
        "control": {"enabled": False},
        "aiport": {
            "enabled": True,
            "hostname": "keystone-aiport-2",
            "connected": True,
            "pairedCameras": [
                {"deviceId": "cam-a", "name": "Front Door", "framesAnalyzed": 120, "fps": 15},
                {"deviceId": "cam-b", "name": "", "framesAnalyzed": 30, "bytesSent": 9},
            ],
            **aiport,
        },
    }


def test_summarize_peer_status_keeps_only_the_dashboard_fields() -> None:
    assert summarize_peer_status(_peer_status()) == {
        "name": "keystone-aiport-2",
        "mac": "02:00:00:00:00:31",
        "role": "aiport",
        "connected": True,
        "pairedCameras": 2,
        "framesAnalyzed": 150,
        "cameras": [
            {"deviceId": "cam-a", "name": "Front Door", "framesAnalyzed": 120},
            {"deviceId": "cam-b", "name": "", "framesAnalyzed": 30},
        ],
    }


@pytest.mark.parametrize("connected", [True, False])
def test_summarize_peer_status_of_an_ai_key_without_an_aiport(connected) -> None:
    summary = summarize_peer_status(
        {"mac": "02:00:00:00:00:30", "control": {"enabled": True, "connected": connected}, "aiport": {"enabled": False}}
    )
    assert summary == {
        "name": "",
        "mac": "02:00:00:00:00:30",
        "role": "aikey",
        "connected": connected,
        "pairedCameras": 0,
        "framesAnalyzed": 0,
        "cameras": [],
    }


def test_summarize_peer_status_of_an_ai_key_reports_its_aiport_connection() -> None:
    status = _peer_status(connected=False) | {"control": {"enabled": True, "connected": True}}
    assert summarize_peer_status(status)["connected"] is False


def _unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def test_refresh_summarizes_reachable_forbidden_slow_and_refused_peers() -> None:
    async def ok(_request):
        return web.json_response(_peer_status())

    async def forbidden(_request):
        return web.Response(status=403)

    async def slow(_request):
        await asyncio.sleep(5)
        return web.json_response({})

    app = web.Application()
    app.router.add_get("/ok/api/status", ok)
    app.router.add_get("/forbidden/api/status", forbidden)
    app.router.add_get("/slow/api/status", slow)
    async with TestServer(app, host="127.0.0.1") as server:
        base = f"http://127.0.0.1:{server.port}"
        refused = f"http://127.0.0.1:{_unused_port()}"
        service = PeerService(
            role="aikey",
            name="keystone",
            mac="02:00:00:00:00:01",
            port=8088,
            address=None,
            manual_peers=[f"{base}/ok", f"{base}/forbidden", f"{base}/slow", refused],
            mdns=False,
            fetch_timeout=0.3,
        )
        await service.refresh()
        try:
            peers = {peer["url"]: peer for peer in service.status()}
        finally:
            await service.stop()

    assert list(peers) == [f"{base}/ok", f"{base}/forbidden", f"{base}/slow", refused]
    ok_peer = peers[f"{base}/ok"]
    assert ok_peer["updatedAt"] > 0
    assert {k: v for k, v in ok_peer.items() if k != "updatedAt"} == {
        "url": f"{base}/ok",
        "source": "config",
        "reachable": True,
        "error": None,
        **summarize_peer_status(_peer_status()),
    }
    forbidden_peer = peers[f"{base}/forbidden"]
    assert forbidden_peer["reachable"] is False
    assert "web.allowed_clients" in forbidden_peer["error"]
    assert forbidden_peer["name"] == "127.0.0.1"
    assert forbidden_peer["pairedCameras"] == 0
    assert peers[f"{base}/slow"]["error"] == "Timed out"
    assert peers[refused]["reachable"] is False
    assert peers[refused]["error"].startswith("Unreachable")


async def _settle(service: PeerService) -> None:
    """Wait for the resolve tasks the browser callbacks started."""
    await asyncio.gather(*list(service._resolving))


class _FakeZeroconf:
    def __init__(self, services: dict[str, ServiceInfo] | None = None) -> None:
        self.zeroconf = object()
        self.services = services or {}
        self.registered: list[ServiceInfo] = []
        self.unregistered: list[ServiceInfo] = []
        self.closed = False

    async def async_register_service(self, info, allow_name_change=False):
        self.registered.append(info)

    async def async_unregister_service(self, info):
        self.unregistered.append(info)

    async def async_close(self):
        self.closed = True

    async def async_get_service_info(self, type_, name, timeout=3000):
        return self.services.get(name)


class _FakeBrowser:
    created: list[_FakeBrowser] = []

    def __init__(self, zc, types, handlers):
        self.types = types
        self.handler = handlers[0]
        self.cancelled = False
        _FakeBrowser.created.append(self)

    async def async_cancel(self):
        self.cancelled = True

    def fire(self, name: str, change: ServiceStateChange) -> None:
        self.handler(zeroconf=None, service_type=SERVICE_TYPE, name=name, state_change=change)


def _announced(name: str, port: int, mac: str, address: str) -> ServiceInfo:
    return ServiceInfo(
        SERVICE_TYPE,
        f"{name}.{SERVICE_TYPE}",
        port=port,
        properties={"role": "aiport", "name": name, "mac": mac, "version": "0.1.8"},
        parsed_addresses=[address],
    )


async def test_aiport_announces_its_dashboard_and_browses_for_the_others() -> None:
    zc = _FakeZeroconf()
    _FakeBrowser.created.clear()
    service = PeerService(
        role="aiport",
        name="keystone-aiport-2",
        mac="02:00:00:00:00:31",
        port=8088,
        address="192.0.2.31",
        manual_peers=[],
        mdns=True,
        zeroconf_factory=lambda: zc,
        browser_factory=_FakeBrowser,
    )
    await service.start()
    [info] = zc.registered
    assert info.type == SERVICE_TYPE
    assert info.port == 8088
    assert info.parsed_addresses() == ["192.0.2.31"]
    assert info.properties == {
        b"role": b"aiport",
        b"name": b"keystone-aiport-2",
        b"mac": b"02:00:00:00:00:31",
        b"version": APP_VERSION.encode(),
    }
    assert len(_FakeBrowser.created) == 1
    assert service.status() == []

    await service.stop()
    assert zc.unregistered == [info]
    assert zc.closed


async def test_collects_mdns_peers_without_itself_and_counts_each_instance_once() -> None:
    async def status(_request):
        return web.json_response(_peer_status())

    app = web.Application()
    app.router.add_get("/api/status", status)
    async with TestServer(app, host="127.0.0.1") as first:
        zc = _FakeZeroconf(
            {
                f"self.{SERVICE_TYPE}": _announced("self", 8088, "02:00:00:00:00:01", "192.0.2.10"),
                # The web.peers entry below, found again at its LAN IP
                f"first.{SERVICE_TYPE}": _announced("first", 8088, "02:00:00:00:00:31", "192.0.2.31"),
                f"second.{SERVICE_TYPE}": _announced("second", 8088, "02:00:00:00:00:32", "192.0.2.32"),
            }
        )
        _FakeBrowser.created.clear()
        service = PeerService(
            role="aikey",
            name="keystone",
            mac="02:00:00:00:00:01",
            port=8088,
            address=None,  # Loopback-only dashboard: browse, but don't announce
            manual_peers=[f"http://127.0.0.1:{first.port}"],
            mdns=True,
            poll_interval=3600,
            fetch_timeout=0.3,
            zeroconf_factory=lambda: zc,
            browser_factory=_FakeBrowser,
        )
        await service.start()
        try:
            assert zc.registered == []
            [browser] = _FakeBrowser.created
            assert browser.types == [SERVICE_TYPE]
            for name in ("self", "first", "second"):
                browser.fire(f"{name}.{SERVICE_TYPE}", ServiceStateChange.Added)
            await _settle(service)
            await service.refresh()
            assert [(p["url"], p["source"], p["reachable"], p["mac"]) for p in service.status()] == [
                (f"http://127.0.0.1:{first.port}", "config", True, "02:00:00:00:00:31"),
                ("http://192.0.2.32:8088", "mdns", False, "02:00:00:00:00:32"),
            ]

            browser.fire(f"second.{SERVICE_TYPE}", ServiceStateChange.Removed)
            assert [p["source"] for p in service.status()] == ["config"]
        finally:
            await service.stop()
        assert browser.cancelled and zc.closed


async def test_web_peers_entry_pointing_at_this_instance_is_dropped() -> None:
    async def status(_request):
        return web.json_response(_peer_status())

    app = web.Application()
    app.router.add_get("/api/status", status)
    async with TestServer(app, host="127.0.0.1") as server:
        service = PeerService(
            role="aiport",
            name="keystone-aiport-2",
            mac="02-00-00-00-00-31".upper(),
            port=8088,
            address=None,
            manual_peers=[f"http://127.0.0.1:{server.port}"],
            mdns=False,
        )
        try:
            await service.refresh()
            assert service.status() == []
        finally:
            await service.stop()


@pytest.fixture
def loopback_mdns_peers(monkeypatch):
    """Let the fake mDNS announce test servers on loopback, which real announcements can't use."""
    monkeypatch.setattr(peers_mod, "_usable_address", lambda address: True)


def _status_server(app: web.Application, path: str, status: dict) -> dict:
    """Serve ``status`` at ``path``; set ``state["up"] = False`` to answer 503 instead."""
    state = {"up": True}

    async def handler(_request):
        return web.json_response(status) if state["up"] else web.Response(status=503)

    app.router.add_get(f"{path}/api/status", handler)
    return state


async def test_reachable_copy_wins_over_a_manual_entry_that_stopped_answering(loopback_mdns_peers) -> None:
    app = web.Application()
    manual = _status_server(app, "/manual", _peer_status())
    _status_server(app, "", _peer_status())
    async with TestServer(app, host="127.0.0.1") as server:
        zc = _FakeZeroconf({f"lan.{SERVICE_TYPE}": _announced("lan", server.port, "02:00:00:00:00:31", "127.0.0.1")})
        _FakeBrowser.created.clear()
        service = PeerService(
            role="aikey",
            name="keystone",
            mac="02:00:00:00:00:01",
            port=8088,
            address=None,
            manual_peers=[f"http://127.0.0.1:{server.port}/manual"],
            mdns=True,
            poll_interval=3600,
            zeroconf_factory=lambda: zc,
            browser_factory=_FakeBrowser,
        )
        await service.start()
        try:
            _FakeBrowser.created[0].fire(f"lan.{SERVICE_TYPE}", ServiceStateChange.Added)
            await _settle(service)
            await service.refresh()
            # Both answer: the web.peers entry stands for the instance
            assert [p["source"] for p in service.status()] == ["config"]

            manual["up"] = False
            await service.refresh()
            [peer] = service.status()
            assert (peer["source"], peer["reachable"], peer["pairedCameras"]) == ("mdns", True, 2)
        finally:
            await service.stop()


async def test_announcement_reusing_a_mac_at_a_dead_address_hides_nothing(loopback_mdns_peers) -> None:
    app = web.Application()
    _status_server(app, "", _peer_status())
    async with TestServer(app, host="127.0.0.1") as server:
        zc = _FakeZeroconf(
            {
                # Sorts before the real one and claims its MAC
                f"aaa.{SERVICE_TYPE}": _announced("aaa", 8088, "02:00:00:00:00:31", "192.0.2.99"),
                f"real.{SERVICE_TYPE}": _announced("real", server.port, "02:00:00:00:00:31", "127.0.0.1"),
            }
        )
        _FakeBrowser.created.clear()
        service = PeerService(
            role="aikey",
            name="keystone",
            mac="02:00:00:00:00:01",
            port=8088,
            address=None,
            manual_peers=[],
            mdns=True,
            poll_interval=3600,
            fetch_timeout=0.3,
            zeroconf_factory=lambda: zc,
            browser_factory=_FakeBrowser,
        )
        await service.start()
        try:
            for name in zc.services:
                _FakeBrowser.created[0].fire(name, ServiceStateChange.Added)
            await _settle(service)
            await service.refresh()
            [peer] = service.status()
            assert (peer["url"], peer["reachable"], peer["pairedCameras"]) == (
                f"http://127.0.0.1:{server.port}",
                True,
                2,
            )
        finally:
            await service.stop()


async def _discover(addresses: list[str]) -> list[dict]:
    """Announce one peer per address over the fake mDNS and return what the service lists."""
    zc = _FakeZeroconf(
        {
            f"p{i}.{SERVICE_TYPE}": _announced(f"p{i}", 8088, f"02:00:00:00:01:{i:02x}", address)
            for i, address in enumerate(addresses)
        }
    )
    _FakeBrowser.created.clear()
    service = PeerService(
        role="aikey",
        name="keystone",
        mac="02:00:00:00:00:01",
        port=8088,
        address=None,
        manual_peers=[],
        mdns=True,
        poll_interval=3600,
        fetch_timeout=0.05,
        zeroconf_factory=lambda: zc,
        browser_factory=_FakeBrowser,
    )
    await service.start()
    try:
        [browser] = _FakeBrowser.created
        for name in zc.services:
            browser.fire(name, ServiceStateChange.Added)
        await _settle(service)
        await service.refresh()
        return service.status()
    finally:
        await service.stop()


@pytest.mark.parametrize(
    ("address", "url"),
    [
        ("192.0.2.40", "http://192.0.2.40:8088"),
        ("2001:db8::40", "http://[2001:db8::40]:8088"),
        ("127.0.0.1", None),
        ("::1", None),
        ("0.0.0.0", None),
        ("169.254.10.20", None),
        ("fe80::1", None),
        ("224.0.0.251", None),
        ("ff02::fb", None),
    ],
)
async def test_mdns_peer_is_listed_only_at_a_routable_address(address, url) -> None:
    assert [p["url"] for p in await _discover([address])] == ([url] if url else [])


async def test_mdns_discovery_is_capped() -> None:
    addresses = [f"192.0.2.{i + 1}" for i in range(MAX_MDNS_PEERS + 1)]
    assert len(await _discover(addresses)) == MAX_MDNS_PEERS


async def test_oversized_or_broken_status_marks_only_that_peer(monkeypatch) -> None:
    real_summary = summarize_peer_status

    def summary(status):
        if status["aiport"]["hostname"] == "broken":
            raise RuntimeError("unexpected")
        return real_summary(status)

    monkeypatch.setattr(peers_mod, "summarize_peer_status", summary)

    async def ok(_request):
        return web.json_response(_peer_status())

    async def huge(_request):
        return web.Response(body=b'{"pad": "' + b"x" * MAX_STATUS_BYTES + b'"}', content_type="application/json")

    async def broken(_request):
        return web.json_response(_peer_status(mac="02:00:00:00:00:33", hostname="broken"))

    app = web.Application()
    app.router.add_get("/ok/api/status", ok)
    app.router.add_get("/huge/api/status", huge)
    app.router.add_get("/broken/api/status", broken)
    async with TestServer(app, host="127.0.0.1") as server:
        base = f"http://127.0.0.1:{server.port}"
        service = PeerService(
            role="aikey",
            name="keystone",
            mac="02:00:00:00:00:01",
            port=8088,
            address=None,
            manual_peers=[f"{base}/ok", f"{base}/huge", f"{base}/broken"],
            mdns=False,
        )
        try:
            await service.refresh()
            peers = {p["url"]: p for p in service.status()}
        finally:
            await service.stop()

    assert peers[f"{base}/ok"]["reachable"] is True
    assert peers[f"{base}/huge"]["reachable"] is False
    assert peers[f"{base}/huge"]["error"] == "Status response too large"
    assert peers[f"{base}/broken"]["reachable"] is False
    assert peers[f"{base}/broken"]["error"] == "Status check failed"


async def test_announce_failure_keeps_browsing(caplog) -> None:
    class _NoAnnounce(_FakeZeroconf):
        async def async_register_service(self, info, allow_name_change=False):
            raise OSError(99, "Cannot assign requested address")

    zc = _NoAnnounce()
    _FakeBrowser.created.clear()
    service = PeerService(
        role="aiport",
        name="keystone-aiport-2",
        mac="02:00:00:00:00:31",
        port=8088,
        address="192.0.2.31",
        manual_peers=[],
        mdns=True,
        poll_interval=3600,
        zeroconf_factory=lambda: zc,
        browser_factory=_FakeBrowser,
    )
    await service.start()
    try:
        assert len(_FakeBrowser.created) == 1
        assert "Could not announce" in caplog.text
    finally:
        await service.stop()
    assert _FakeBrowser.created[0].cancelled and zc.closed


async def test_mdns_failure_leaves_the_manual_peers_working(caplog) -> None:
    def broken_zeroconf():
        raise OSError(98, "Address already in use")

    service = PeerService(
        role="aikey",
        name="keystone",
        mac="02:00:00:00:00:01",
        port=8088,
        address="192.0.2.10",
        manual_peers=[f"http://127.0.0.1:{_unused_port()}"],
        mdns=True,
        poll_interval=3600,
        fetch_timeout=0.3,
        zeroconf_factory=broken_zeroconf,
    )
    await service.start()
    try:
        await service.refresh()
        [peer] = service.status()
        assert peer["source"] == "config" and peer["reachable"] is False
    finally:
        await service.stop()
    assert "mDNS unavailable" in caplog.text


async def test_mdns_off_skips_zeroconf() -> None:
    def no_zeroconf():
        raise AssertionError("zeroconf must not start with web.mdns: false")

    service = PeerService(
        role="aiport",
        name="keystone-aiport",
        mac="02:00:00:00:00:31",
        port=8088,
        address="192.0.2.31",
        manual_peers=[],
        mdns=False,
        zeroconf_factory=no_zeroconf,
    )
    await service.start()
    await service.stop()


@pytest.mark.parametrize(
    ("bind_host", "advertise_ip", "expected"),
    [
        ("0.0.0.0", "192.0.2.10", "192.0.2.10"),
        ("::", "192.0.2.10", "192.0.2.10"),
        ("192.0.2.10", "192.0.2.10", "192.0.2.10"),
        # Bound to one address the LAN doesn't use, like the Home Assistant app's Ingress gateway
        ("172.30.32.1", "192.0.2.10", None),
        ("192.0.2.20", "192.0.2.10", None),
        ("127.0.0.1", "192.0.2.10", None),
        ("localhost", "192.0.2.10", None),
        ("0.0.0.0", "0.0.0.0", None),
        ("0.0.0.0", "127.0.0.1", None),
    ],
)
def test_announce_address(bind_host, advertise_ip, expected) -> None:
    assert announce_address(bind_host, advertise_ip) == expected
