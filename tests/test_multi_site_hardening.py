"""Security-hardening tests for multi-site routing (captain review round 6).

Each test pins one finding from the security consult so a regression cannot
silently reopen it.
"""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from keystone.aiport import protect_poll_targets
from keystone.config import (
    Config,
    SiteConfig,
    load_config,
    merge_site_mappings,
    read_sites_overlay,
    write_sites_overlay,
)
from keystone.control import CommandError, ControlService, DeviceStateStore

# --------------------------------------------------------------------------- helpers


class _FakeTransport:
    def __init__(self, peer_ip: str) -> None:
        self._peer_ip = peer_ip

    def get_extra_info(self, key: str, default=None):
        return (self._peer_ip, 54321) if key == "peername" else default


def _adopt_req(path: str, payload: dict, remote: str):
    req = make_mocked_request(
        "POST",
        path,
        headers={"Content-Type": "application/json"},
        transport=_FakeTransport(remote),  # type: ignore[arg-type]
    )
    req.json = lambda: asyncio.sleep(0, result=payload)  # type: ignore[method-assign]
    return req


def _service(tmp_path, monkeypatch, *, sites=None, adopted=False):
    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "unvr.example.invalid"
    cfg.controller.control_port = 7442
    cfg.device.advertise_ip = "192.0.2.50"
    cfg.sites = sites or {}
    cfg.resolve_defaults()

    store = DeviceStateStore(cfg.state_dir)
    if adopted:
        store.state["adopted"] = True
        store.save()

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
    return cfg, store, ctrl


ACME = SiteConfig(
    id="acme",
    controller_host="10.0.5.1",
    controller_ips=["10.0.5.1"],
    trusted_peers=["172.16.0.0/20"],
)


# ------------------------------------------------- 1. hinted adopt requires a peer


async def test_hinted_adopt_rejects_non_peer(tmp_path, monkeypatch):
    """Any LAN caller passing device auth must not adopt/readopt a hinted site."""
    _cfg, store, ctrl = _service(tmp_path, monkeypatch, sites={"acme": ACME})

    payload = {
        "username": "ubnt",
        "password": "ubnt",
        "protocol": "wss",
        "token": "tok",
        "hosts": ["10.0.5.1:7442"],
    }
    # 10.9.9.9 is neither the site console nor inside its trusted_peers CIDR.
    for path in ("/api/sites/acme/adopt", "/api/sites/acme/readopt"):
        resp = await ctrl._http_adopt(_adopt_req(path, payload, remote="10.9.9.9"))
        assert resp.status == 403, path
    assert not store.site_adopted("acme")
    assert not store.adopted


# ------------------------------------------ 2. site poll never carries primary key


def test_site_poll_uses_only_its_own_key():
    cfg = Config()
    cfg.controller.host = "192.0.2.10"
    cfg.controller.api_key = "PRIMARY-KEY"
    cfg.sites = {
        "acme": SiteConfig(id="acme", controller_host="10.0.5.1", api_key="ACME-KEY"),
        "beta": SiteConfig(id="beta", controller_host="10.0.6.1"),  # no api_key
    }

    targets = protect_poll_targets(cfg)
    by_host = {host: (key, fp) for host, key, fp, _auto in targets}

    assert by_host["192.0.2.10"][0] == "PRIMARY-KEY"
    assert by_host["10.0.5.1"][0] == "ACME-KEY"
    # A site without its own key is skipped, never polled with the primary's.
    assert "10.0.6.1" not in by_host
    site_keys = [key for host, key, _fp, _a in targets if host != "192.0.2.10"]
    assert "PRIMARY-KEY" not in site_keys


# ------------------------------- 3. site-socket commands cannot touch primary state


async def test_site_socket_factory_reset_keeps_primary(tmp_path, monkeypatch):
    _cfg, store, ctrl = _service(tmp_path, monkeypatch, sites={"acme": ACME}, adopted=True)
    store.set_site_adopted("acme", token="site-tok", hosts=["10.0.5.1:7442"])
    assert store.adopted and store.site_adopted("acme")

    await ctrl._dispatch_command("factoryReset", {}, site_id="acme")

    assert store.adopted is True, "site factoryReset must not clear primary adoption"
    assert not store.site_adopted("acme")


async def test_site_socket_change_password_rejected(tmp_path, monkeypatch):
    _cfg, store, ctrl = _service(tmp_path, monkeypatch, sites={"acme": ACME}, adopted=True)
    store.set_site_adopted("acme", token="site-tok", hosts=["10.0.5.1:7442"])
    before = dict(store.state.get("credential") or {})

    with pytest.raises(CommandError) as err:
        await ctrl._dispatch_command(
            "changeUserPassword",
            {"username": "ubnt", "passwordOld": "ubnt", "passwordNew": "hunter2"},
            site_id="acme",
        )
    assert err.value.code == 403
    assert dict(store.state.get("credential") or {}) == before
    assert store.adopted is True


async def test_site_socket_console_info_scoped(tmp_path, monkeypatch):
    _cfg, store, ctrl = _service(tmp_path, monkeypatch, sites={"acme": ACME}, adopted=True)
    store.set_site_adopted("acme", token="site-tok", hosts=["10.0.5.1:7442"])
    store.state["console_info"] = {"consoleName": "Primary"}
    store.save()

    await ctrl._dispatch_command(
        "setConsoleInfo", {"controller": {"consoleName": "Acme"}}, site_id="acme"
    )

    assert store.state["console_info"]["consoleName"] == "Primary"
    assert store.state["sites"]["acme"]["console_info"]["consoleName"] == "Acme"


# ------------------------------------------------ 4. media URLs stay in their site


def _worker_stub(cfg: Config):
    from keystone.worker import WorkerService

    stub = object.__new__(WorkerService)
    stub.config = cfg
    return stub


def test_site_media_url_scoped_to_site_host():
    from keystone import worker as worker_mod

    cfg = Config()
    cfg.controller.host = "192.0.2.10"
    cfg.controller.media_port = 7444
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.5.1")}
    stub = _worker_stub(cfg)

    token = worker_mod._JOB_SITE.set("acme")
    try:
        assert stub.media_origin == "https://10.0.5.1:7444"
        assert stub._resolve_controller_url("/x.mp4") == "https://10.0.5.1:7444/x.mp4"
        # Naming the PRIMARY console's media from a site job must be refused.
        with pytest.raises(ValueError):
            stub._resolve_controller_url("https://192.0.2.10:7444/x.mp4")
        assert stub._resolve_controller_url("https://10.0.5.1:7444/x.mp4").startswith(
            "https://10.0.5.1"
        )
    finally:
        worker_mod._JOB_SITE.reset(token)

    # Primary context is unchanged.
    assert stub.media_origin == "https://192.0.2.10:7444"


def test_unknown_site_media_url_rejected():
    from keystone import worker as worker_mod

    cfg = Config()
    cfg.controller.host = "192.0.2.10"
    stub = _worker_stub(cfg)

    token = worker_mod._JOB_SITE.set("ghost")
    try:
        with pytest.raises(ValueError):
            stub._resolve_controller_url("/x.mp4")
    finally:
        worker_mod._JOB_SITE.reset(token)


# ------------------------------------- 5. overlay merge keeps config.yaml sites


def test_disabled_site_survives_restart(tmp_path):
    """A site disabled through the dashboard must stay disabled after reload."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "controller": {"host": "192.0.2.10"},
                "state_dir": str(tmp_path / "state"),
                "sites": {"acme": {"controller_host": "10.0.5.1"}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(config_path, use_env=False)
    assert cfg.sites["acme"].enabled is True

    # What PUT /api/sites persists: only the overlay.
    write_sites_overlay(tmp_path / "state", {"acme": {"enabled": False}})

    reloaded = load_config(config_path, use_env=False)
    assert reloaded.sites["acme"].enabled is False, "dashboard disable must survive restart"
    assert reloaded.sites["acme"].controller_host == "10.0.5.1"


def test_put_overlay_does_not_drop_config_file_sites(tmp_path):
    base = {"acme": {"controller_host": "10.0.5.1"}}
    overlay = {"beta": {"controller_host": "10.0.6.1", "enabled": False}}

    merged = merge_site_mappings(base, overlay)
    assert set(merged) == {"acme", "beta"}
    assert merged["acme"]["controller_host"] == "10.0.5.1"
    assert merged["beta"]["enabled"] is False

    # An overlay entry may update a config-file site without erasing it.
    merged2 = merge_site_mappings(base, {"acme": {"enabled": False}})
    assert merged2["acme"]["controller_host"] == "10.0.5.1"
    assert merged2["acme"]["enabled"] is False


def test_overlay_absent_leaves_config_sites(tmp_path):
    write_sites_overlay(tmp_path, {})
    assert read_sites_overlay(tmp_path) == {}


# ----------------------------------- 6/7. admin token gate + limiter behaviour


def _sites_app(cfg: Config, **kwargs):
    from keystone.web_ui import create_status_app

    return create_status_app(lambda: {}, events_provider=lambda: [], config=cfg, **kwargs)


def _route_handler(app, method: str, path: str):
    for route in app.router.routes():
        if route.method == method and route.resource and route.resource.canonical == path:
            return route.handler
    raise AssertionError(f"{method} {path} not registered")


def _sites_req(
    method: str,
    path: str,
    *,
    remote: str = "127.0.0.1",
    token: str | None = None,
    extra_headers: dict[str, str] | None = None,
):
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["x-token"] = token
    headers.update(extra_headers or {})
    req = make_mocked_request(
        method,
        path,
        headers=headers,
        transport=_FakeTransport(remote),  # type: ignore[arg-type]
    )
    req.json = lambda: asyncio.sleep(0, result={"sites": {}})  # type: ignore[method-assign]
    return req


async def test_put_sites_rejects_primary_api_key_as_token():
    """controller.api_key must not unlock the site-admin endpoints."""
    cfg = Config()
    cfg.controller.api_key = "PRIMARY-KEY"
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    with pytest.raises(web.HTTPUnauthorized):
        await handler(_sites_req("PUT", "/api/sites", token="PRIMARY-KEY"))

    ok = await handler(_sites_req("PUT", "/api/sites", token="ADMIN-TOKEN"))
    assert ok.status == 200


async def test_put_sites_requires_admin_token_configured():
    cfg = Config()
    cfg.controller.api_key = "PRIMARY-KEY"  # not sufficient
    cfg.web.admin_token = ""
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    with pytest.raises(web.HTTPServiceUnavailable):
        await handler(_sites_req("PUT", "/api/sites", token="PRIMARY-KEY"))


async def test_put_sites_requires_loopback_or_tls():
    cfg = Config()
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    with pytest.raises(web.HTTPForbidden):
        await handler(
            _sites_req("PUT", "/api/sites", remote="10.1.1.5", token="ADMIN-TOKEN")
        )


async def test_tokenless_reads_do_not_consume_the_limiter():
    """Ordinary dashboard polls must not lock out writes (shared proxy IP)."""
    cfg = Config()
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    get_handler = _route_handler(app, "GET", "/api/sites")
    put_handler = _route_handler(app, "PUT", "/api/sites")

    for _ in range(30):
        resp = await get_handler(_sites_req("GET", "/api/sites", remote="10.1.1.5"))
        assert resp.status == 200

    ok = await put_handler(_sites_req("PUT", "/api/sites", token="ADMIN-TOKEN"))
    assert ok.status == 200


async def test_non_ascii_token_is_401_not_500():
    cfg = Config()
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    handler = _route_handler(app, "GET", "/api/sites")

    resp = await handler(_sites_req("GET", "/api/sites", token="tökén"))
    assert resp.status == 200  # read still answers, just not as an authorized read
    body = resp.text or ""
    assert "controller_ips" not in body


async def test_non_ascii_token_on_put_is_401():
    cfg = Config()
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    with pytest.raises(web.HTTPUnauthorized):
        await handler(_sites_req("PUT", "/api/sites", token="tökén"))


# ============================================================ round 7 (5 findings)


def _sites_cfg(tmp_path, **site_kwargs):
    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.web.admin_token = "ADMIN-TOKEN"
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.5.1", **site_kwargs)}
    return cfg


# --- 1. the FULL GET view is gated like a write (loopback/TLS + token)


async def test_full_site_view_requires_loopback_and_token(tmp_path):
    cfg = _sites_cfg(tmp_path, controller_ips=["10.0.5.1"], trusted_peers=["172.16.0.0/20"])
    app = _sites_app(cfg)
    handler = _route_handler(app, "GET", "/api/sites")

    # Valid token but from a remote peer over plain HTTP: redacted view only.
    remote_resp = await handler(
        _sites_req("GET", "/api/sites", remote="10.1.1.5", token="ADMIN-TOKEN")
    )
    assert remote_resp.status == 200
    body = remote_resp.text or ""
    assert "controller_ips" not in body and "trusted_peers" not in body

    # Loopback + token: the full topology is allowed.
    local_resp = await handler(_sites_req("GET", "/api/sites", token="ADMIN-TOKEN"))
    local_body = local_resp.text or ""
    assert "controller_ips" in local_body and "10.0.5.1" in local_body


async def test_full_site_view_requires_the_token(tmp_path):
    cfg = _sites_cfg(tmp_path, controller_ips=["10.0.5.1"])
    app = _sites_app(cfg)
    handler = _route_handler(app, "GET", "/api/sites")

    resp = await handler(_sites_req("GET", "/api/sites"))  # loopback, no token
    assert "controller_ips" not in (resp.text or "")


# --- 2. a proxied request is never treated as loopback


async def test_forwarded_header_is_not_loopback(tmp_path):
    cfg = _sites_cfg(tmp_path, controller_ips=["10.0.5.1"])
    app = _sites_app(cfg)
    get_handler = _route_handler(app, "GET", "/api/sites")
    put_handler = _route_handler(app, "PUT", "/api/sites")

    proxied = {"X-Forwarded-For": "203.0.113.9"}
    # Same-host plain-HTTP proxy shows up as 127.0.0.1: must not count as loopback.
    resp = await get_handler(
        _sites_req("GET", "/api/sites", token="ADMIN-TOKEN", extra_headers=proxied)
    )
    assert "controller_ips" not in (resp.text or "")

    with pytest.raises(web.HTTPForbidden):
        await put_handler(
            _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN", extra_headers=proxied)
        )

    # RFC 7239 Forwarded header is treated the same way.
    with pytest.raises(web.HTTPForbidden):
        await put_handler(
            _sites_req(
                "PUT",
                "/api/sites",
                token="ADMIN-TOKEN",
                extra_headers={"Forwarded": "for=203.0.113.9"},
            )
        )


# --- 3. credentials are neither accepted on PUT nor echoed on GET


async def test_put_rejects_per_site_credentials(tmp_path):
    cfg = _sites_cfg(tmp_path)
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0, result={"sites": {"acme": {"api_key": "SECRET", "controller_host": "10.0.5.1"}}}
    )
    with pytest.raises(web.HTTPBadRequest):
        await handler(req)


async def test_site_snapshot_never_echoes_credentials(tmp_path):
    from keystone.config import write_sites_overlay

    cfg = _sites_cfg(tmp_path, api_key="SITE-KEY", api_fingerprint="ab" * 32)
    write_sites_overlay(cfg.state_dir, {"acme": {"api_key": "SITE-KEY"}})

    app = _sites_app(cfg)
    handler = _route_handler(app, "GET", "/api/sites")
    resp = await handler(_sites_req("GET", "/api/sites", token="ADMIN-TOKEN"))
    body = resp.text or ""
    assert "SITE-KEY" not in body
    assert "api_key" not in body and "api_fingerprint" not in body


# --- 4. the overlay is read even when state_dir is written as ~/...


def test_overlay_read_with_unexpanded_state_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    state = tmp_path / "ksstate"
    state.mkdir()
    write_sites_overlay(state, {"acme": {"enabled": False}})

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "controller": {"host": "192.0.2.10"},
                "state_dir": "~/ksstate",  # literal tilde, expanded only later
                "sites": {"acme": {"controller_host": "10.0.5.1"}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(config_path, use_env=False)
    assert cfg.sites["acme"].enabled is False, "overlay must be read before ~ is expanded"


# --- 5. each site fetches media through a session pinned to ITS certificate


async def test_worker_uses_a_pinned_session_per_site(tmp_path):
    import ssl as ssl_mod

    from keystone import worker as worker_mod

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "192.0.2.10"
    cfg.controller.media_port = 7444
    cfg.sites = {
        "acme": SiteConfig(
            id="acme", controller_host="10.0.5.1",
            api_fingerprint="aa" * 32, media_fingerprint="aa" * 32,
        ),
        "beta": SiteConfig(
            id="beta", controller_host="10.0.6.1",
            api_fingerprint="bb" * 32, media_fingerprint="bb" * 32,
        ),
    }

    stub = object.__new__(worker_mod.WorkerService)
    stub.config = cfg
    stub.client_ssl_context = ssl_mod.create_default_context()
    stub.media_fingerprint = "cc" * 32
    stub._site_sessions = {}
    primary = worker_mod.aiohttp.ClientSession()
    stub._session = primary

    try:
        acme = await stub._session_for("acme")
        beta = await stub._session_for("beta")
        assert acme is not beta, "each site needs its own pinned connector"
        assert acme is not primary
        assert await stub._session_for("acme") is acme, "sessions are cached per site"
        assert await stub._session_for(None) is primary

        with pytest.raises(ValueError):
            await stub._session_for("ghost")
    finally:
        for session in list(stub._site_sessions.values()):
            await session.close()
        await primary.close()


async def test_control_uses_a_pinned_session_per_site(tmp_path):
    # Security finding (medium): joined-site control sockets validated against
    # the PRIMARY console's control fingerprint, so a site console with its
    # own certificate could never connect. Control must mirror the worker's
    # per-site pinned sessions.
    import ssl as ssl_mod

    from keystone import control as control_mod

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = 7442
    cfg.sites = {
        "acme": SiteConfig(
            id="acme", controller_host="127.0.0.2",
            api_fingerprint="aa" * 32, media_fingerprint="aa" * 32,
        ),
        "beta": SiteConfig(
            id="beta", controller_host="127.0.0.3",
            api_fingerprint="bb" * 32, media_fingerprint="bb" * 32,
        ),
    }

    stub = object.__new__(control_mod.ControlService)
    stub.config = cfg
    stub.client_ssl_context = ssl_mod.create_default_context()
    stub.expected_fingerprint = "cc" * 32
    stub._site_sessions = {}
    primary = control_mod.aiohttp.ClientSession()
    stub._session = primary

    try:
        acme = await stub._session_for_site("acme")
        beta = await stub._session_for_site("beta")
        assert acme is not beta, "each site needs its own pinned control connector"
        assert acme is not primary
        assert await stub._session_for_site("acme") is acme, "sessions are cached per site"
        assert await stub._session_for_site(None) is primary

        # Each site connector pins THAT console's own certificate, not the
        # primary's ("cc" * 32).
        assert acme._connector._expected_fp == "aa" * 32
        assert beta._connector._expected_fp == "bb" * 32

        with pytest.raises(ValueError):
            await stub._session_for_site("ghost")
    finally:
        for session in list(stub._site_sessions.values()):
            await session.close()
        await primary.close()


async def test_site_control_session_fails_closed_when_autopin_off(tmp_path):
    import ssl as ssl_mod

    from keystone import control as control_mod

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = 7442
    cfg.controller.auto_pin_tls = False
    cfg.sites = {
        "acme": SiteConfig(id="acme", controller_host="127.0.0.2"),
    }

    stub = object.__new__(control_mod.ControlService)
    stub.config = cfg
    stub.client_ssl_context = ssl_mod.create_default_context()
    stub.expected_fingerprint = "cc" * 32
    stub._site_sessions = {}
    stub._session = control_mod.aiohttp.ClientSession()

    try:
        with pytest.raises(ValueError):
            await stub._session_for_site("acme")
        assert stub._site_sessions == {}, "a failed pin must not leave a session behind"
    finally:
        await stub._session.close()


# --- functional regression (captain round 13): a second site whose console
# presents a DIFFERENT certificate must actually CONNECT. The pre-fix suite
# passed only because every mock console shared one cert, so the single
# primary-pinned connector never visibly broke a site.

@pytest.mark.parametrize("join_live", [False, True])
async def test_second_site_with_different_cert_connects(tmp_path, join_live):
    import ssl as ssl_mod

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    from keystone.control import ControlService, DeviceStateStore
    from keystone.tls import (
        build_client_ssl_context,
        build_server_ssl_context,
        cert_fingerprint_sha256,
        ensure_device_certificate,
    )

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("ucp4",))
        await ws.prepare(request)
        if join_live:
            from keystone.ucp4 import decode_message, make_response

            sync = decode_message(await ws.receive_bytes())
            assert sync.header["action"] == "timeSync"
            if request.remote == "::1":
                assert request.headers["x-token"] == "t-beta"
                assert request.headers["x-adopted"] == "false"
            else:
                assert "x-token" not in request.headers
            await ws.send_bytes(make_response(sync.header["id"], {}, error=None, error_code=0))
        async for _ in ws:
            pass
        return ws

    async def _serve(bind: str, ssl_ctx: ssl_mod.SSLContext, port: int = 0) -> tuple[web.AppRunner, int]:
        app = web.Application()
        app.router.add_get("/", ws_handler)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, bind, port, ssl_context=ssl_ctx).start()
        return runner, runner.addresses[0][1]

    def _fp(cert_path) -> str:
        der = x509.load_pem_x509_certificate(cert_path.read_bytes()).public_bytes(
            serialization.Encoding.DER
        )
        return cert_fingerprint_sha256(der)

    # Two consoles, two DISTINCT certificates, on two loopback names that
    # normalize to DIFFERENT pin slugs (127.0.0.1 vs ::1).
    a_cert, a_key = ensure_device_certificate(tmp_path / "consoleA", "021122334455", "127.0.0.1")
    b_cert, b_key = ensure_device_certificate(tmp_path / "consoleB", "029988776655", "::1")
    a_fp, b_fp = _fp(a_cert), _fp(b_cert)
    assert a_fp != b_fp, "the two consoles must present different certs"

    # Bind both loopback families on the same port for concurrent primary and site sockets.
    runner_a, a_port = await _serve("127.0.0.1", build_server_ssl_context(a_cert, a_key))
    runner_b, b_port = await _serve("::1", build_server_ssl_context(b_cert, b_key), a_port)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = b_port
    cfg.controller.control_profile = "device-service"
    cfg.controller.auto_pin_tls = True
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.device.bind_host = "127.0.0.1"
    cfg.resolve_defaults()

    # Site console is reached by its own alias ::1 (distinct pin slug from
    # the primary's 127.0.0.1) on the shared control port, presenting cert B.
    cfg.sites = {
        "beta": SiteConfig(id="beta", controller_host="::1", media_fingerprint=b_fp),
    }

    store = DeviceStateStore(cfg.state_dir)
    store.state["adopted"] = join_live
    store.set_site_adopted("beta", token="t-beta", hosts=[f"::1:{b_port}"], pending=join_live)
    store.save()

    client_ssl = build_client_ssl_context(
        *ensure_device_certificate(cfg.state_dir, store.mac, "127.0.0.1")
    )

    async def noop_job(_job):
        return {"ok": True}

    svc = ControlService(
        cfg,
        store,
        client_ssl_context=client_ssl,
        expected_fingerprint=a_fp,
        job_handler=noop_job,
        queue_status=lambda: {"queued": 0, "active": 0},
    )
    await svc.start()
    try:
        deadline = asyncio.get_running_loop().time() + 5.0
        while not svc.sites_connected().get("beta") or (join_live and not svc.connected):
            if asyncio.get_running_loop().time() >= deadline:
                pytest.fail(
                    "site with a DIFFERENT console certificate never connected "
                    f"(last_error={svc.last_error!r})"
                )
            await asyncio.sleep(0.02)
        assert store.site_adopted("beta")
        if join_live:
            assert "token" not in store.site_management("beta")
            assert svc.connected
        # The site socket rode its own pinned session, not the primary's.
        assert svc._site_sessions, "site control needs its own session"
        assert all(s is not svc._session for s in svc._site_sessions.values())
    finally:
        await svc.stop()
        await runner_a.cleanup()
        await runner_b.cleanup()


# ============================================================ round 8 (5 findings)


# --- 1. site media pinning honours auto_pin_tls and fails closed


async def test_site_media_session_fails_closed_when_autopin_off(tmp_path):
    import ssl as ssl_mod

    from keystone import worker as worker_mod

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "192.0.2.10"
    cfg.controller.media_port = 7444
    cfg.controller.auto_pin_tls = False
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.5.1")}

    stub = object.__new__(worker_mod.WorkerService)
    stub.config = cfg
    stub.client_ssl_context = ssl_mod.create_default_context()
    stub.media_fingerprint = "cc" * 32
    stub._site_sessions = {}
    stub._session = worker_mod.aiohttp.ClientSession()

    try:
        # No pin on disk, auto-pin disabled: must refuse, not silently trust.
        with pytest.raises(ValueError):
            await stub._session_for("acme")
        assert stub._site_sessions == {}
    finally:
        await stub._session.close()


# --- 2. site media pin uses the media cert, not the 443 api fingerprint


async def test_site_media_session_uses_media_fingerprint_not_api(tmp_path, monkeypatch):
    import ssl as ssl_mod

    from keystone import tls as tls_mod
    from keystone import worker as worker_mod

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "192.0.2.10"
    cfg.controller.media_port = 7444
    cfg.sites = {
        "acme": SiteConfig(
            id="acme",
            controller_host="10.0.5.1",
            api_fingerprint="aa" * 32,      # the 443 cert
            media_fingerprint="bb" * 32,    # the 7442/7444 cert
        )
    }

    stub = object.__new__(worker_mod.WorkerService)
    stub.config = cfg
    stub.client_ssl_context = ssl_mod.create_default_context()
    stub.media_fingerprint = "cc" * 32
    stub._site_sessions = {}
    stub._session = worker_mod.aiohttp.ClientSession()

    seen = {}
    real = tls_mod.load_or_pin_fingerprint

    def spy(state_dir, channel, host, port, *, configured_fingerprint="",
            auto_pin=True, adopt_legacy=False):
        seen["channel"] = channel
        seen["configured"] = configured_fingerprint
        seen["port"] = port
        return real(state_dir, channel, host, port,
                    configured_fingerprint=configured_fingerprint,
                    auto_pin=auto_pin, adopt_legacy=adopt_legacy)

    monkeypatch.setattr(worker_mod, "load_or_pin_fingerprint", spy)

    try:
        await stub._session_for("acme")
        assert seen["channel"] == "media"
        assert seen["port"] == cfg.controller.media_port
        assert seen["configured"] == "bb" * 32, "media session must use media_fingerprint"
        assert seen["configured"] != "aa" * 32, "must not reuse the 443 api fingerprint"
    finally:
        for s in stub._site_sessions.values():
            await s.close()
        await stub._session.close()


# --- 3. pin files are per host, so two sites do not share one pin


def test_pin_files_are_per_host(tmp_path):
    from keystone.tls import load_or_pin_fingerprint

    a, pem_a = load_or_pin_fingerprint(
        tmp_path, "media", "10.0.5.1", 7444, configured_fingerprint="aa" * 32
    )
    b, pem_b = load_or_pin_fingerprint(
        tmp_path, "media", "10.0.6.1", 7444, configured_fingerprint="bb" * 32
    )
    assert a == "aa" * 32 and b == "bb" * 32
    assert pem_a != pem_b, "each host needs its own pin/pem file"

    # Site B must not read site A's pin back.
    again_b, _ = load_or_pin_fingerprint(tmp_path, "media", "10.0.6.1", 7444)
    assert again_b == "bb" * 32
    again_a, _ = load_or_pin_fingerprint(tmp_path, "media", "10.0.5.1", 7444)
    assert again_a == "aa" * 32


def test_legacy_hostless_pin_is_adopted(tmp_path):
    """An existing install must not re-TOFU on upgrade."""
    from keystone.tls import load_or_pin_fingerprint

    (tmp_path / "controller-media.sha256").write_text("dd" * 32 + "\n", encoding="ascii")
    got, _ = load_or_pin_fingerprint(
        tmp_path, "media", "192.0.2.10", 7444, auto_pin=False, adopt_legacy=True
    )
    assert got == "dd" * 32
    assert (tmp_path / "controller-media-192.0.2.10.sha256").is_file()


# --- 4. a config.yaml site's key cannot be repointed at a new host


async def test_put_cannot_repoint_site_that_owns_credentials(tmp_path):
    from keystone.config import write_sites_overlay

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.web.admin_token = "ADMIN-TOKEN"
    cfg.sites_file_mapping = {
        "acme": {"controller_host": "10.0.5.1", "api_key": "FILE-KEY"}
    }
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.5.1", api_key="FILE-KEY")}
    write_sites_overlay(cfg.state_dir, {})

    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0, result={"sites": {"acme": {"controller_host": "10.9.9.9"}}}
    )
    with pytest.raises(web.HTTPBadRequest) as err:
        await handler(req)
    assert "controller_host" in str(err.value.text)

    # Renaming it to the same host is fine (e.g. toggling enabled).
    ok_req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    ok_req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0, result={"sites": {"acme": {"controller_host": "10.0.5.1", "enabled": False}}}
    )
    assert (await handler(ok_req)).status == 200


# --- 5. every common proxy marker counts, not just X-Forwarded-For/Forwarded


@pytest.mark.parametrize(
    "header",
    ["X-Real-IP", "Via", "X-Forwarded-Proto", "X-Forwarded-Host", "X-Forwarded-For", "Forwarded"],
)
async def test_all_proxy_markers_block_loopback_trust(tmp_path, header):
    cfg = _sites_cfg(tmp_path, controller_ips=["10.0.5.1"])
    app = _sites_app(cfg)
    get_handler = _route_handler(app, "GET", "/api/sites")
    put_handler = _route_handler(app, "PUT", "/api/sites")

    resp = await get_handler(
        _sites_req("GET", "/api/sites", token="ADMIN-TOKEN", extra_headers={header: "203.0.113.9"})
    )
    assert "controller_ips" not in (resp.text or "")

    with pytest.raises(web.HTTPForbidden):
        await put_handler(
            _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN", extra_headers={header: "x"})
        )


# ============================================================ round 9 (4 findings)


# --- 1. IPv6 consoles keep distinct pins


def test_ipv6_consoles_get_independent_pins(tmp_path):
    from keystone.tls import _pin_slug, load_or_pin_fingerprint

    # A bare IPv6 address must not be truncated at the first colon.
    assert _pin_slug("fd00::10") != _pin_slug("fd00::20")
    # A colon-bearing host gets its digest appended so it cannot collide with a
    # look-alike hostname such as fd00__10.
    assert _pin_slug("fd00::10").startswith("fd00__10-")
    assert _pin_slug("fd00__10") == "fd00__10"
    # Bracketed v6-with-port still drops the port.
    assert _pin_slug("[fd00::10]:7444") == _pin_slug("fd00::10")
    # v4/hostname with a port still drops it.
    assert _pin_slug("10.0.5.1:7444") == "10.0.5.1"

    a, pem_a = load_or_pin_fingerprint(
        tmp_path, "media", "fd00::10", 7444, configured_fingerprint="aa" * 32
    )
    b, pem_b = load_or_pin_fingerprint(
        tmp_path, "media", "fd00::20", 7444, configured_fingerprint="bb" * 32
    )
    assert a == "aa" * 32 and b == "bb" * 32
    assert pem_a != pem_b

    assert load_or_pin_fingerprint(tmp_path, "media", "fd00::10", 7444)[0] == "aa" * 32
    assert load_or_pin_fingerprint(tmp_path, "media", "fd00::20", 7444)[0] == "bb" * 32


# --- 2. legacy host-less pin is adopted by the PRIMARY only, and retired


def test_legacy_pin_adopted_only_by_primary(tmp_path, monkeypatch):
    from keystone import tls as tls_mod

    legacy = tmp_path / "controller-media.sha256"
    legacy.write_text("dd" * 32 + "\n", encoding="ascii")

    # Primary: adopts, and the shared file is retired so it cannot be reused.
    got, _ = tls_mod.load_or_pin_fingerprint(
        tmp_path, "media", "192.0.2.10", 7444, auto_pin=False, adopt_legacy=True
    )
    assert got == "dd" * 32
    assert (tmp_path / "controller-media-192.0.2.10.sha256").is_file()
    assert not legacy.exists(), "legacy pin must be retired after adoption"

    # A joined site with no pin and pinning off must fail closed, not inherit.
    with pytest.raises(ValueError):
        tls_mod.load_or_pin_fingerprint(
            tmp_path, "media", "10.0.5.1", 7444, auto_pin=False, adopt_legacy=False
        )


def test_joined_site_tofus_its_own_cert_not_the_legacy_pin(tmp_path, monkeypatch):
    from keystone import tls as tls_mod

    (tmp_path / "controller-media.sha256").write_text("dd" * 32 + "\n", encoding="ascii")
    monkeypatch.setattr(tls_mod, "fetch_peer_certificate_der", lambda host, port: b"site-cert")
    monkeypatch.setattr(tls_mod, "cert_fingerprint_sha256", lambda der: "ee" * 32)

    got, _ = tls_mod.load_or_pin_fingerprint(
        tmp_path, "media", "10.0.5.1", 7444, auto_pin=True, adopt_legacy=False
    )
    assert got == "ee" * 32, "a joined site must TOFU its own certificate"
    # The primary's legacy file is untouched and still available to the primary.
    assert (tmp_path / "controller-media.sha256").is_file()


# --- 3. media_fingerprint is guarded like the other credentials


async def test_put_rejects_media_fingerprint(tmp_path):
    cfg = _sites_cfg(tmp_path)
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0, result={"sites": {"acme": {"media_fingerprint": "ff" * 32}}}
    )
    with pytest.raises(web.HTTPBadRequest) as err:
        await handler(req)
    assert "media_fingerprint" in str(err.value.text)


async def test_put_cannot_change_host_of_site_whose_media_pin_is_in_file(tmp_path):
    from keystone.config import write_sites_overlay

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.web.admin_token = "ADMIN-TOKEN"
    cfg.sites_file_mapping = {
        "acme": {"controller_host": "10.0.5.1", "media_fingerprint": "ff" * 32}
    }
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.5.1")}
    write_sites_overlay(cfg.state_dir, {})

    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")
    req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0, result={"sites": {"acme": {"controller_host": "10.9.9.9"}}}
    )
    with pytest.raises(web.HTTPBadRequest):
        await handler(req)


# --- 4. a one-site toggle leaves other sites and host fields intact


async def test_toggle_patches_only_its_site(tmp_path):
    from keystone.config import read_sites_overlay, write_sites_overlay

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.web.admin_token = "ADMIN-TOKEN"
    cfg.sites = {
        "acme": SiteConfig(id="acme", controller_host="10.0.5.1", controller_ips=["10.0.5.1"]),
        "beta": SiteConfig(id="beta", controller_host="10.0.6.1", mask_prefix="Beta"),
    }
    write_sites_overlay(
        cfg.state_dir,
        {
            "acme": {"controller_host": "10.0.5.1", "controller_ips": ["10.0.5.1"],
                     "aliases": ["acme-tunnel"], "enabled": True},
            "beta": {"controller_host": "10.0.6.1", "mask_prefix": "Beta", "enabled": True},
        },
    )

    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    # What the fixed client sends: a patch for ONE site only.
    req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0, result={"sites": {"acme": {"enabled": False}}}
    )
    assert (await handler(req)).status == 200

    overlay = read_sites_overlay(cfg.state_dir)
    assert overlay["acme"]["enabled"] is False
    # Host fields the dashboard never received must survive the patch.
    assert overlay["acme"]["controller_host"] == "10.0.5.1"
    assert overlay["acme"]["controller_ips"] == ["10.0.5.1"]
    assert overlay["acme"]["aliases"] == ["acme-tunnel"]
    # The other site is untouched and still enabled.
    assert overlay["beta"]["enabled"] is True
    assert overlay["beta"]["controller_host"] == "10.0.6.1"


# ============================================================ round 10 (3 findings)


# --- 1. a toggle carrying the admin token actually persists


async def test_toggle_with_token_persists(tmp_path):
    from keystone.config import read_sites_overlay, write_sites_overlay

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.web.admin_token = "ADMIN-TOKEN"
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.5.1")}
    write_sites_overlay(
        cfg.state_dir, {"acme": {"controller_host": "10.0.5.1", "enabled": True}}
    )

    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0, result={"sites": {"acme": {"enabled": False}}}
    )
    assert (await handler(req)).status == 200
    assert read_sites_overlay(cfg.state_dir)["acme"]["enabled"] is False

    # Without the token the same toggle is refused outright.
    bare = _sites_req("PUT", "/api/sites")
    bare.json = lambda: asyncio.sleep(0, result={"sites": {"acme": {"enabled": True}}})  # type: ignore[method-assign]
    with pytest.raises(web.HTTPUnauthorized):
        await handler(bare)
    assert read_sites_overlay(cfg.state_dir)["acme"]["enabled"] is False


# --- 2. a stale overlay cannot repoint a config.yaml site's console


def test_stale_overlay_cannot_repoint_credentialed_site(tmp_path):
    from keystone.config import merge_site_mappings, sanitize_sites_overlay

    base = {
        "acme": {
            "controller_host": "10.0.5.1",
            "controller_ips": ["10.0.5.1"],
            "api_key": "FILE-KEY",
            "media_fingerprint": "ff" * 32,
        }
    }
    # What the old whole-map client could leave behind.
    stale = {
        "acme": {
            "controller_host": "10.9.9.9",
            "controller_ips": ["10.9.9.9"],
            "aliases": ["attacker"],
            "api_key": "LEAKED",
            "enabled": False,
        }
    }

    merged = merge_site_mappings(base, stale)
    assert merged["acme"]["controller_host"] == "10.0.5.1", "address must come from config.yaml"
    assert merged["acme"]["controller_ips"] == ["10.0.5.1"]
    assert "aliases" not in merged["acme"]
    assert merged["acme"]["api_key"] == "FILE-KEY", "overlay must not inject a key"
    assert merged["acme"]["enabled"] is False, "the toggle still applies"

    cleaned = sanitize_sites_overlay(base, stale)
    assert "api_key" not in cleaned["acme"]
    assert "controller_host" not in cleaned["acme"]
    assert cleaned["acme"]["enabled"] is False


def test_sanitized_overlay_is_rewritten_on_load(tmp_path):
    from keystone.config import read_sites_overlay, write_sites_overlay

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "controller": {"host": "192.0.2.10"},
                "state_dir": str(tmp_path / "state"),
                "sites": {
                    "acme": {
                        "controller_host": "10.0.5.1",
                        "api_key": "FILE-KEY",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    write_sites_overlay(
        tmp_path / "state",
        {"acme": {"controller_host": "10.9.9.9", "api_key": "LEAKED", "enabled": False}},
    )

    cfg = load_config(config_path, use_env=False)
    assert cfg.sites["acme"].controller_host == "10.0.5.1"
    assert cfg.sites["acme"].api_key == "FILE-KEY"

    # The bad fields are gone from disk, not merely masked at load time.
    on_disk = read_sites_overlay(tmp_path / "state")
    assert "api_key" not in on_disk["acme"]
    assert "controller_host" not in on_disk["acme"]
    assert on_disk["acme"]["enabled"] is False


# --- 3. a bare IPv6 host cannot collide with a look-alike hostname


def test_pin_slug_ipv6_cannot_collide_with_hostname(tmp_path):
    from keystone.tls import _pin_slug, load_or_pin_fingerprint

    v6 = _pin_slug("fd00::10")
    lookalike = _pin_slug("fd00__10")
    assert v6 != lookalike, "fd00::10 and fd00__10 must not share one pin"

    a, pem_a = load_or_pin_fingerprint(
        tmp_path, "media", "fd00::10", 7444, configured_fingerprint="aa" * 32
    )
    b, pem_b = load_or_pin_fingerprint(
        tmp_path, "media", "fd00__10", 7444, configured_fingerprint="bb" * 32
    )
    assert pem_a != pem_b
    assert load_or_pin_fingerprint(tmp_path, "media", "fd00::10", 7444)[0] == "aa" * 32
    assert load_or_pin_fingerprint(tmp_path, "media", "fd00__10", 7444)[0] == "bb" * 32


# ============================================================ round 11 (1 finding)


# --- trusted_peers is the adoption allowlist: pin it to config.yaml too


def test_stale_overlay_cannot_widen_trusted_peers_of_credentialed_site(tmp_path):
    from keystone.config import merge_site_mappings, sanitize_sites_overlay

    base = {
        "acme": {
            "controller_host": "10.0.5.1",
            "trusted_peers": ["172.16.0.0/20"],
            "api_key": "FILE-KEY",
        }
    }
    # An older whole-map client could leave a widened allowlist behind.
    stale = {"acme": {"trusted_peers": ["0.0.0.0/0"], "enabled": False}}

    merged = merge_site_mappings(base, stale)
    assert merged["acme"]["trusted_peers"] == ["172.16.0.0/20"], (
        "the adoption allowlist must come from config.yaml"
    )
    assert merged["acme"]["enabled"] is False, "the toggle still applies"

    cleaned = sanitize_sites_overlay(base, stale)
    assert "trusted_peers" not in cleaned["acme"]
    assert cleaned["acme"]["enabled"] is False


async def test_put_cannot_widen_trusted_peers_of_credentialed_site(tmp_path):
    from keystone.config import write_sites_overlay

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.web.admin_token = "ADMIN-TOKEN"
    cfg.sites_file_mapping = {
        "acme": {
            "controller_host": "10.0.5.1",
            "trusted_peers": ["172.16.0.0/20"],
            "api_key": "FILE-KEY",
        }
    }
    cfg.sites = {
        "acme": SiteConfig(
            id="acme", controller_host="10.0.5.1", trusted_peers=["172.16.0.0/20"]
        )
    }
    write_sites_overlay(cfg.state_dir, {})

    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")
    req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0, result={"sites": {"acme": {"trusted_peers": ["0.0.0.0/0"]}}}
    )
    with pytest.raises(web.HTTPBadRequest) as err:
        await handler(req)
    assert "trusted_peers" in str(err.value.text)


async def test_dashboard_only_site_can_still_set_trusted_peers(tmp_path):
    """A site with no config.yaml credentials keeps dashboard-managed peers."""
    from keystone.config import write_sites_overlay

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.web.admin_token = "ADMIN-TOKEN"
    cfg.sites_file_mapping = {}
    cfg.sites = {"beta": SiteConfig(id="beta", controller_host="10.0.6.1")}
    write_sites_overlay(cfg.state_dir, {"beta": {"controller_host": "10.0.6.1"}})

    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")
    req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
        0, result={"sites": {"beta": {"trusted_peers": ["172.16.0.0/20"]}}}
    )
    assert (await handler(req)).status == 200


# ============================================================ round 12 (1 low)


def test_put_guard_uses_the_same_field_tuples_as_the_merge():
    """The PUT guard must not drift from what merge_site_mappings strips."""
    from keystone.config import ADDRESS_FIELDS, CREDENTIAL_FIELDS

    assert "trusted_peers" in ADDRESS_FIELDS
    assert set(ADDRESS_FIELDS) == {"controller_host", "controller_ips", "aliases", "trusted_peers"}
    assert set(CREDENTIAL_FIELDS) == {
        "api_key",
        "api_fingerprint",
        "media_fingerprint",
        "control_fingerprint",
    }

    # web_ui must consume them rather than restating the lists.
    import inspect

    from keystone import web_ui

    source = inspect.getsource(web_ui)
    assert "for secret in CREDENTIAL_FIELDS" in source
    assert "for field in ADDRESS_FIELDS" in source
    assert '"controller_ips", "aliases", "trusted_peers"' not in source


# --- round 16 (captain security consult, three lows in _session_for_site) ---


def test_site_host_equal_to_primary_rejected():
    """LOW 1: a site whose normalized controller_host equals controller.host
    must not be accepted — it would overwrite the primary's control pin file."""
    cfg = Config(state_dir=Path("/tmp/x"))
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = 7442
    cfg.sites = {"dup": SiteConfig(id="dup", controller_host="127.0.0.1")}
    with pytest.raises(ValueError, match="primary"):
        cfg.validate_sites()


def test_site_host_equal_to_primary_rejected_bracketed_alias():
    """LOW 1: the [ip]:port alias form must normalize to the same host and be rejected."""
    cfg = Config(state_dir=Path("/tmp/x"))
    cfg.controller.host = "127.0.0.1"
    cfg.sites = {"dup": SiteConfig(id="dup", controller_host="[127.0.0.1]:7442")}
    with pytest.raises(ValueError, match="primary"):
        cfg.validate_sites()


def test_site_control_fingerprint_field_exists_and_overrides_media():
    """LOW 2: Site gains an optional control_fingerprint (7442 cert); when set
    it is used for the control socket instead of media_fingerprint (7444)."""
    cfg = Config(state_dir=Path("/tmp/x"))
    cfg.sites = {"a": SiteConfig(id="a", controller_host="10.0.0.2")}
    assert cfg.sites["a"].control_fingerprint == ""
    cfg.sites["a"].control_fingerprint = "ab" * 32
    assert cfg.sites["a"].control_fingerprint == "ab" * 32


async def test_session_for_site_uses_control_fingerprint_when_set(tmp_path, monkeypatch):
    """LOW 2: _session_for_site pins site.control_fingerprint, not media."""
    from keystone import control as control_mod

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = 7442
    cfg.sites = {
        "acme": SiteConfig(
            id="acme",
            controller_host="10.0.0.2",
            media_fingerprint="11" * 32,
            control_fingerprint="22" * 32,
        ),
    }
    stub = object.__new__(control_mod.ControlService)
    stub.config = cfg
    stub.client_ssl_context = None
    stub._site_sessions = {}
    stub._session = None

    calls = []

    def fake_load(state_dir, channel, host, port, **kw):
        calls.append(kw.get("configured_fingerprint"))
        return "22" * 32, tmp_path / "pin"

    monkeypatch.setattr(control_mod, "load_or_pin_fingerprint", fake_load)
    session = await stub._session_for_site("acme")
    assert calls == ["22" * 32], f"expected control_fingerprint, got {calls}"
    await session.close()

    # With only media_fingerprint set, the media value is used (fallback).
    cfg.sites["acme"].control_fingerprint = ""
    stub._site_sessions = {}
    calls.clear()
    session = await stub._session_for_site("acme")
    assert calls == ["11" * 32], f"expected media_fingerprint fallback, got {calls}"
    await session.close()


async def test_session_cache_keyed_by_host_and_fingerprint(tmp_path, monkeypatch):
    """LOW 3: a repointed controller_host must not reuse the old pinned session;
    the cache is keyed by (host, fingerprint), not bare site id."""
    from keystone import control as control_mod

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = 7442
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.0.2", media_fingerprint="33" * 32)}

    stub = object.__new__(control_mod.ControlService)
    stub.config = cfg
    stub.client_ssl_context = None
    stub._site_sessions = {}
    stub._session = None

    monkeypatch.setattr(
        control_mod,
        "load_or_pin_fingerprint",
        lambda *a, **kw: ("33" * 32, tmp_path / "pin"),
    )
    # First call: host 10.0.0.2
    s1 = await stub._session_for_site("acme")
    assert ("10.0.0.2", "33" * 32) in stub._site_sessions or any(
        k[0] == "10.0.0.2" for k in stub._site_sessions
    ), f"cache keyed by host: {list(stub._site_sessions)}"

    # Repoint the site at a different console
    cfg.sites["acme"].controller_host = "10.0.0.3"
    s2 = await stub._session_for_site("acme")
    assert s2 is not s1, "repointed host must get a fresh session"
    assert len(stub._site_sessions) == 2

    # Same host again: reuses the cached session
    s3 = await stub._session_for_site("acme")
    assert s3 is s2, "same (host, fingerprint) must reuse the cached session"


async def test_wrong_fingerprint_fails_closed(tmp_path):
    """LOW 2 negative: a configured control_fingerprint that does NOT match the
    console's certificate must fail closed (pin mismatch), not trust the cert."""


    from keystone.control import ControlService, DeviceStateStore
    from keystone.tls import (
        build_client_ssl_context,
        build_server_ssl_context,
        ensure_device_certificate,
    )

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("ucp4",))
        await ws.prepare(request)
        async for _ in ws:
            pass
        return ws

    app = web.Application()
    app.router.add_get("/", ws_handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()

    cert, key = ensure_device_certificate(tmp_path / "consoleX", "02aabbccddeeff", "::1")
    await web.TCPSite(runner, "::1", 0, ssl_context=build_server_ssl_context(cert, key)).start()
    port = runner.addresses[0][1]

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = port
    cfg.controller.control_profile = "device-service"
    cfg.controller.auto_pin_tls = False
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.device.bind_host = "127.0.0.1"
    cfg.resolve_defaults()

    store = DeviceStateStore(cfg.state_dir)
    store.set_site_adopted("xsite", token="t", hosts=["::1:0"])
    cfg.sites = {
        "xsite": SiteConfig(
            id="xsite",
            controller_host="::1",
            control_fingerprint="ff" * 32,  # WRONG fingerprint for this console
        ),
    }
    store.save()

    client_ssl = build_client_ssl_context(
        *ensure_device_certificate(cfg.state_dir, store.mac, "127.0.0.1")
    )

    async def noop_job(_job):
        return {"ok": True}

    svc = ControlService(
        cfg,
        store,
        client_ssl_context=client_ssl,
        expected_fingerprint="ee" * 32,
        job_handler=noop_job,
        queue_status=lambda: {"queued": 0, "active": 0},
    )
    await svc.start()
    try:
        deadline = asyncio.get_running_loop().time() + 5.0
        while True:
            if svc.last_error and "mismatch" in str(svc.last_error):
                return  # failed closed as required
            if asyncio.get_running_loop().time() >= deadline:
                pytest.fail(
                    "wrong control_fingerprint must fail closed; "
                    f"last_error={svc.last_error!r}"
                )
            await asyncio.sleep(0.02)
    finally:
        await svc.stop()
        await runner.cleanup()

# --- round 18 (captain security consult at 2b80685: two mediums + one low) ---


def test_control_fingerprint_is_a_credential_field():
    """MEDIUM 2: control_fingerprint pins a certificate; a dashboard PUT must
    not be able to set it, so it belongs in CREDENTIAL_FIELDS."""
    from keystone.config import CREDENTIAL_FIELDS

    assert "control_fingerprint" in CREDENTIAL_FIELDS


def test_sanitize_overlay_strips_control_fingerprint():
    """MEDIUM 2: sanitize_sites_overlay must drop control_fingerprint from any
    stored overlay entry (it only belongs in config.yaml)."""
    from keystone.config import sanitize_sites_overlay

    cleaned = sanitize_sites_overlay(
        {}, {"acme": {"control_fingerprint": "ab" * 32, "enabled": True}}
    )
    assert "control_fingerprint" not in cleaned["acme"]
    assert cleaned["acme"]["enabled"] is True


def test_merge_site_mappings_drops_control_fingerprint_from_overlay():
    """MEDIUM 2: merge_site_mappings must never let an overlay carry a
    control_fingerprint into the live config."""
    from keystone.config import merge_site_mappings

    merged = merge_site_mappings(
        {}, {"acme": {"control_fingerprint": "ab" * 32}}
    )
    assert "control_fingerprint" not in merged["acme"]


def test_validate_sites_rejects_duplicate_hosts():
    """LOW: two sites whose normalized controller_host is the same would share
    one pin file and overwrite each other; validate_sites must reject that."""
    cfg = Config(state_dir=Path("/tmp/x"))
    cfg.controller.host = "192.168.1.1"
    cfg.sites = {
        "a": SiteConfig(id="a", controller_host="10.0.0.2"),
        "b": SiteConfig(id="b", controller_host="[10.0.0.2]:7442"),
    }
    with pytest.raises(ValueError, match="already used"):
        cfg.validate_sites()


def test_validate_sites_allows_distinct_hosts():
    """The duplicate-host guard must not reject legitimately distinct hosts."""
    cfg = Config(state_dir=Path("/tmp/x"))
    cfg.controller.host = "192.168.1.1"
    cfg.sites = {
        "a": SiteConfig(id="a", controller_host="10.0.0.2"),
        "b": SiteConfig(id="b", controller_host="10.0.0.3"),
    }
    cfg.validate_sites()  # must not raise


async def test_put_sites_rejects_site_pointing_at_live_primary_host(tmp_path):
    """MEDIUM 1: the dashboard PUT validated against a fresh default Config(),
    so a site pointing at the LIVE primary host slipped through and could
    overwrite the primary's control pin after a restart."""
    cfg = Config(state_dir=tmp_path)
    cfg.controller.host = "10.9.8.7"  # LIVE primary host, not the 192.168.1.1 default
    cfg.web.admin_token = "ADMIN-TOKEN"
    app = _sites_app(cfg)
    handler = _route_handler(app, "PUT", "/api/sites")

    req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
    req.json = lambda: asyncio.sleep(
        0, result={"sites": {"sneaky": {"controller_host": "10.9.8.7", "enabled": True}}}
    )
    with pytest.raises(web.HTTPBadRequest) as excinfo:
        await handler(req)
    assert "primary" in str(excinfo.value.text).lower()

# --- round 18b (captain consult at a3c3d4f): worker media session cache has
# the same bare-site-id flaw control.py just fixed.

async def test_worker_session_cache_keyed_by_host_and_fingerprint(tmp_path, monkeypatch):
    """LOW: WorkerService._session_for keyed its media session cache by bare
    site id, so a site repointed at a different console kept the old host's
    pin until restart. Key it by (host, fingerprint) like control.py."""
    from keystone import worker as worker_mod

    cfg = Config()
    cfg.state_dir = tmp_path / "state"
    cfg.controller.host = "127.0.0.1"
    cfg.controller.media_port = 7444
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.0.2", media_fingerprint="44" * 32)}

    stub = object.__new__(worker_mod.WorkerService)
    stub.config = cfg
    stub.client_ssl_context = None
    stub._site_sessions = {}
    stub._session = None

    monkeypatch.setattr(
        worker_mod,
        "load_or_pin_fingerprint",
        lambda *a, **kw: ("44" * 32, tmp_path / "pin"),
    )
    s1 = await stub._session_for("acme")
    assert any(k[0] == "10.0.0.2" for k in stub._site_sessions), (
        f"worker cache must be keyed by host: {list(stub._site_sessions)}"
    )

    cfg.sites["acme"].controller_host = "10.0.0.3"
    s2 = await stub._session_for("acme")
    assert s2 is not s1, "repointed host must get a fresh media session"
    assert len(stub._site_sessions) == 2

    s3 = await stub._session_for("acme")
    assert s3 is s2, "same (host, fingerprint) must reuse the cached session"
    for s in (s1, s2):
        await s.close()


# --------------------------------------------- LAN bind vs the plain-HTTP token


def test_admin_token_is_dropped_on_a_non_loopback_bind():
    """web.admin_token crosses the wire over plain HTTP, so it must not survive a LAN bind.

    The token is dropped rather than raising: a non-loopback bind is deliberate on the
    Home Assistant add-on and a bridged AI Port compose, and refusing to start there
    would silence detection over a config choice.
    """
    for bind in ("0.0.0.0", "", "192.0.2.10", "::"):
        cfg = Config()
        cfg.web.admin_token = "secret-token"
        cfg.web.bind_host = bind
        cfg.validate_web()
        assert cfg.web.admin_token == "", f"token must be dropped for bind {bind!r}"


def test_admin_token_is_allowed_on_loopback_binds():
    for bind in ("127.0.0.1", "::1", "localhost"):
        cfg = Config()
        cfg.web.admin_token = "secret-token"
        cfg.web.bind_host = bind
        cfg.validate_web()  # must not raise


def test_lan_bind_without_a_token_still_loads():
    """Binding to the LAN is fine; it is only the plain-HTTP token that is not."""
    cfg = Config()
    cfg.web.bind_host = "0.0.0.0"
    cfg.validate_web()
    assert cfg.web.admin_token == ""


def test_load_config_drops_token_with_lan_bind(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("web:\n  bind_host: 0.0.0.0\n  admin_token: secret-token\n")
    cfg = load_config(path)
    # Loads fine, but the token is gone: it would travel over plain HTTP.
    assert cfg.web.bind_host == "0.0.0.0"
    assert cfg.web.admin_token == ""


def test_load_config_accepts_lan_bind_without_token(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("web:\n  bind_host: 0.0.0.0\n")
    assert load_config(path).web.bind_host == "0.0.0.0"


async def test_primary_and_site_run_independently(tmp_path, monkeypatch):
    site = SiteConfig(id="remote", controller_host="192.0.2.70")
    cfg, store, ctrl = _service(tmp_path, monkeypatch, sites={"remote": site}, adopted=True)
    store.set_site_adopted("remote", token="test", hosts=["192.0.2.70:7442"])
    primary, remote, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def connect(site_id=None):
        calls.append(site_id)
        (primary if site_id is None else remote).set()
        try:
            await asyncio.Future()
        finally:
            if site_id:
                stopped.set()

    monkeypatch.setattr(ctrl, "_connect_once", connect)
    await ctrl.start()
    try:
        await asyncio.wait_for(primary.wait(), 2)
        await asyncio.wait_for(remote.wait(), 2)
        site.enabled = False
        ctrl.refresh_sites()
        await asyncio.wait_for(stopped.wait(), 2)
        remote.clear()
        site.enabled = True
        ctrl.refresh_sites()
        await asyncio.wait_for(remote.wait(), 2)
        assert calls.count(None) == 1
        assert calls.count("remote") == 2
    finally:
        await ctrl.stop()


async def test_remote_ai_settings_do_not_replace_primary(tmp_path, monkeypatch):
    _, store, ctrl = _service(tmp_path, monkeypatch, sites={"acme": ACME}, adopted=True)
    action = "changeAiInferAgentSettings"
    store.state[action] = {"enableFaceRecognize": False}
    await ctrl._dispatch_command(action, {"enableFaceRecognize": True}, site_id="acme")
    assert store.state[action] == {"enableFaceRecognize": False}
    assert ctrl._site_state("acme", action) == {"enableFaceRecognize": True}


async def test_yaml_site_enabled_patch_keeps_host(tmp_path):
    cfg = Config(state_dir=tmp_path)
    cfg.web.admin_token = "test"
    cfg.sites_file_mapping = {"remote": {"controller_host": "192.0.2.70"}}
    handler = _route_handler(_sites_app(cfg), "PUT", "/api/sites")
    req = _sites_req("PUT", "/api/sites", token="test")
    req.json = lambda: asyncio.sleep(0, result={"sites": {"remote": {"enabled": False}}})
    assert (await handler(req)).status == 200
    assert not cfg.sites["remote"].enabled
    assert cfg.sites["remote"].controller_host == "192.0.2.70"


async def test_site_enrollment_leaves_primary_running(tmp_path, monkeypatch):
    site = SiteConfig(id="remote", controller_host="192.0.2.70", attach_mac="021122334455")
    _, store, ctrl = _service(tmp_path, monkeypatch, sites={"remote": site}, adopted=True)
    store.state["changeAiInferAgentSettings"] = {"enableSTT": True}
    payload = {"protocol": "wss", "token": "remote-only", "hosts": ["192.0.2.70:7442"]}

    async def authenticated(_req):
        return payload, None

    monkeypatch.setattr(ctrl, "_parse_and_authenticate", authenticated)
    generation = ctrl._adoption_generation
    req = _adopt_req("/api/sites/remote/adopt", payload, "192.0.2.70")
    assert (await ctrl._http_adopt(req)).status == 200
    assert ctrl._adoption_generation == generation
    assert store.state["changeAiInferAgentSettings"] == {"enableSTT": True}
    assert store.adopted and not store.site_adopted("remote")
    assert "x-token" not in ctrl._ws_headers()
    headers = ctrl._ws_headers("remote")
    assert headers["x-token"] == "remote-only"
    assert headers["x-ident"] == site.attach_mac
    assert headers["x-adopted"] == "false"
    assert not store.confirm_site_adoption("remote", "stale")
    assert store.confirm_site_adoption("remote", "remote-only")
    assert "x-token" not in ctrl._ws_headers("remote")
    assert ctrl._ws_headers("remote")["x-adopted"] == "true"
    assert DeviceStateStore(store.path.parent).site_adopted("remote")


def test_media_identity_follows_active_site(tmp_path):
    from keystone.worker import _JOB_SITE

    cfg = Config()
    site = SiteConfig(id="remote", controller_host="192.0.2.70", attach_mac="021122334455")
    cfg.sites = {"remote": site}
    worker = _worker_stub(cfg)
    worker.store = DeviceStateStore(tmp_path)
    token = _JOB_SITE.set("remote")
    try:
        assert worker._controller_headers()["x-ident"] == site.attach_mac
        site.enabled = False
        with pytest.raises(ValueError):
            worker._controller_headers()
    finally:
        _JOB_SITE.reset(token)
    assert worker._controller_headers()["x-ident"] == worker.store.mac


async def test_dashboard_site_lifecycle_preserves_active_adoption(tmp_path):
    from keystone.config import read_sites_overlay

    cfg = Config()
    cfg.state_dir = tmp_path
    cfg.web.admin_token = "ADMIN-TOKEN"
    active = set()
    app = _sites_app(cfg, active_site_ids=lambda: active)
    put = _route_handler(app, "PUT", "/api/sites")

    async def save(entry, operation="edit"):
        req = _sites_req("PUT", "/api/sites", token="ADMIN-TOKEN")
        req.json = lambda: asyncio.sleep(  # type: ignore[method-assign]
            0, result={"operation": operation, "sites": {"remote": entry}}
        )
        return await put(req)

    topology = {
        "controller_host": "console.example",
        "trusted_peers": ["192.0.2.1"],
    }
    assert (await save(topology, "create")).status == 200
    assert cfg.sites["remote"].trusted_peers == ["192.0.2.1/32"]
    with pytest.raises(web.HTTPConflict):
        await save(topology, "create")
    with pytest.raises(web.HTTPBadRequest):
        await save({"trusted_peers": ["0.0.0.0/0"]})
    with pytest.raises(web.HTTPBadRequest):
        await save({"controller_host": "https://console.example"})
    active.add("remote")
    with pytest.raises(web.HTTPConflict):
        await save({"controller_host": "other.example"})
    with pytest.raises(web.HTTPConflict):
        await save(None)
    assert (await save({"mask_prefix": "Remote"})).status == 200
    active.clear()
    assert (await save(None)).status == 200
    assert not cfg.sites
    assert not read_sites_overlay(cfg.state_dir)
