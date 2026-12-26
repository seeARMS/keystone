"""web.use_tls: serve the dashboard over TLS so site admin works off-loopback.

Keystone's site write path requires a loopback peer or TLS, and web.admin_token
is dropped against a non-loopback bind because the browser would send it over
plain HTTP. Together those made site administration impossible from any host
but the Keystone box itself. use_tls lifts both limits by serving the dashboard
over TLS with the device certificate.

Every fixture writes ONE complete `web:` block. Appending a second block to a
shared base produces a duplicate YAML key whose merge does not run config
validation the same way, which silently turned the first drafts of these tests
into no-ops that passed with the fix reverted.
"""

import logging

import pytest

from keystone.config import load_config

DEVICE = """
device:
  bind_host: 192.0.2.10
  advertise_ip: 192.0.2.10
"""


def _load(tmp_path, web_block):
    """Write a config with exactly one `web:` block and load it."""
    path = tmp_path / "config.yaml"
    path.write_text(DEVICE + "web:\n" + web_block)
    return load_config(str(path))


def test_use_tls_defaults_off(tmp_path):
    """Off by default: the dashboard is normally read over the local LAN."""
    cfg = _load(tmp_path, "  bind_host: 192.0.2.10\n  port: 8088\n")
    assert cfg.web.use_tls is False


def test_use_tls_parses_from_config(tmp_path):
    cfg = _load(tmp_path, "  bind_host: 192.0.2.10\n  use_tls: true\n")
    assert cfg.web.use_tls is True


def test_admin_token_survives_a_tls_bind(tmp_path, caplog):
    """Over TLS the token no longer travels in the clear, so the guard stands down.

    The loaded value is redacted to "***" whether or not the guard fired, so the
    observable is the guard's own warning rather than the field.
    """
    with caplog.at_level(logging.WARNING):
        cfg = _load(
            tmp_path,
            '  bind_host: 192.0.2.10\n  use_tls: true\n  admin_token: "***"\n',
        )
    assert cfg.web.use_tls is True
    assert "admin_token ignored" not in caplog.text, (
        "the plain-HTTP drop guard must stand down when the dashboard is TLS"
    )


def test_admin_token_dropped_on_plain_http(tmp_path, caplog):
    """The existing guard must not regress: plain HTTP + non-loopback = drop."""
    with caplog.at_level(logging.WARNING):
        cfg = _load(
            tmp_path,
            '  bind_host: 192.0.2.10\n  admin_token: "***"\n',
        )
    assert cfg.web.use_tls is False
    assert cfg.web.admin_token == "", "token must still be dropped over plain HTTP"
    assert "admin_token ignored" in caplog.text, "the drop must be announced"


def test_loopback_bind_keeps_the_token_without_tls(tmp_path, caplog):
    """A loopback bind never needed TLS for the token."""
    path = tmp_path / "config.yaml"
    path.write_text(
        """
device:
  bind_host: 127.0.0.1
  advertise_ip: 127.0.0.1
web:
  bind_host: 127.0.0.1
  admin_token: "***"
"""
    )
    with caplog.at_level(logging.WARNING):
        cfg = load_config(str(path))
    assert cfg.web.admin_token != "", "a loopback bind keeps the token"
    assert "admin_token ignored" not in caplog.text


def test_env_override_sets_use_tls(tmp_path, monkeypatch):
    # Env names carry the KEYSTONE_ prefix (brand.env_var), like every other.
    monkeypatch.setenv("KEYSTONE_WEB_USE_TLS", "true")
    cfg = _load(tmp_path, "  bind_host: 192.0.2.10\n")
    assert cfg.web.use_tls is True


def test_use_tls_with_neither_device_nor_aiport(tmp_path):
    """Keystone refuses a config with neither enabled; that guard fires first."""
    path = tmp_path / "config.yaml"
    path.write_text(
        """
device:
  enabled: false
aiport:
  enabled: false
web:
  bind_host: 192.0.2.10
  use_tls: true
"""
    )
    with pytest.raises(ValueError):
        load_config(str(path))
