from __future__ import annotations

import yaml

from keystone.aiport import _site_from_path as _aiport_site_from_path
from keystone.config import Config, SiteConfig, load_config
from keystone.control import ControlService, DeviceStateStore, _site_from_path


def test_sites_yaml_parse_validate(tmp_path):
    raw = {
        "controller": {"host": "192.168.1.1"},
        "sites": {
            "Acme": {
                "controller_host": "10.0.5.1",
                "controller_ips": ["172.16.10.7"],
                "trusted_peers": ["172.16.0.0/20"],
                "aliases": ["acme-tunnel"],
                "mask_prefix": "Acme",
                "attach_mac": "02:11:22:33:44:55",
            },
            "beta": {"controller_host": "10.0.6.1", "enabled": "false"},
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(path, use_env=False)
    acme = cfg.sites["acme"]
    assert acme.id == "acme"
    assert acme.attach_mac == "021122334455"
    assert acme.trusted_peers == ["172.16.0.0/20"]
    assert acme.controller_ips == ["172.16.10.7"]
    assert cfg.sites["beta"].enabled is False
    assert "Acme" not in cfg.sites  # ids normalized lower-case


def test_sites_reject_bad_values(tmp_path):
    base = {"controller": {"host": "192.168.1.1"}}
    bad_cases = [
        ({"sites": {"a": {"bogus": 1}}}, "unknown key"),
        ({"sites": {"a": {}}}, "controller_host is required"),
        ({"sites": {"a": {"controller_host": "192.0.2.5", "controller_ips": ["198.51.100.6"]}}}, "documentation IP"),
        ({"sites": {"a": {"controller_host": "192.0.2.5", "attach_mac": "01:11:22:33:44:55"}}}, "unicast"),
    ]
    for extra, needle in bad_cases:
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({**base, **extra}), encoding="utf-8")
        try:
            load_config(path, use_env=False)
        except ValueError as exc:
            assert needle in str(exc), f"{needle} not in {exc}"
        else:
            raise AssertionError(f"no error for {extra}")


def test_site_helpers_private_ip_rejected():
    from keystone.auth import site_allowed, site_hosts_match

    ok_hosts = ["10.0.5.1:7442"]
    assert site_hosts_match(
        ok_hosts,
        controller_host="10.0.5.1",
        control_port=7442,
        controller_ips={"10.0.5.1"},
        aliases=["acme-tunnel"],
    )
    assert not site_hosts_match(
        ["10.0.5.1:7443"],
        controller_host="10.0.5.1",
        control_port=7442,
        controller_ips={"10.0.5.1"},
    )
    # tunnel alias accepted only on the control port
    assert site_hosts_match(
        ["acme-tunnel:7442"],
        controller_host="10.0.5.1",
        control_port=7442,
        controller_ips=set(),
        aliases=["acme-tunnel"],
    )
    assert site_allowed(
        "172.16.0.9",
        controller_host="10.0.5.1",
        controller_ips={"10.0.5.1"},
        trusted_peers=["172.16.0.0/20"],
    )
    assert not site_allowed(
        "172.17.0.9",
        controller_host="10.0.5.1",
        controller_ips={"10.0.5.1"},
        trusted_peers=["172.16.0.0/20"],
    )


def test_device_state_store_per_site(tmp_path):
    store = DeviceStateStore(tmp_path / "state")
    assert not store.any_site_ready()
    store.set_site_adopted("acme", token="tok", hosts=["10.0.5.1:7442"])
    assert store.site_adopted("acme")
    assert store.any_site_ready()
    assert store.active_site_ids() == ["acme"]
    assert store.site_management("acme")["token"] == "tok"

    # persisted across reload
    reloaded = DeviceStateStore(tmp_path / "state")
    assert reloaded.site_adopted("acme")

    reloaded.clear_site_adoption("acme")
    assert not reloaded.any_site_ready()
    assert reloaded.active_site_ids() == []
    # primary adoption still isolated
    assert reloaded.adopted is False


def test_site_from_path():
    assert _site_from_path("/api/sites/acme/adopt") == "acme"
    assert _site_from_path("/api/readopt") is None
    assert _aiport_site_from_path("/api/sites/acme/manage") == "acme"


def test_control_mgmt_routes_registered():
    cfg = Config()
    cfg.controller.host = "192.168.1.1"
    cfg.sites = {"acme": SiteConfig(id="acme", controller_host="10.0.5.1")}
    store = DeviceStateStore(cfg.state_dir)
    svc = ControlService(
        cfg,
        store,
        client_ssl_context=None,
        expected_fingerprint="",
        job_handler=None,
        queue_status=lambda: {},
    )
    app = svc.create_mgmt_app()
    routes = {r.get_info().get("path", "") for r in app.router.resources()}
    assert "/api/sites/acme/adopt" in routes
    assert "/api/sites/acme/readopt" in routes
    assert "/api/adopt" in routes


def test_write_sites_overlay_roundtrip(tmp_path, monkeypatch) -> None:
    from keystone.config import Config, read_sites_overlay, sites_from_mapping, write_sites_overlay

    write_sites_overlay(tmp_path, {"acme": {"id": "acme", "enabled": True, "controller_host": "10.0.5.1"}})
    assert read_sites_overlay(tmp_path)["acme"]["controller_host"] == "10.0.5.1"

    cfg = Config()
    cfg.sites = sites_from_mapping(read_sites_overlay(tmp_path))
    assert cfg.sites["acme"].enabled
    cfg.validate_sites()
    assert cfg.sites["acme"].controller_host == "10.0.5.1"
