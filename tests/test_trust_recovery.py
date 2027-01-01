"""Single-channel rotation uses an existing pin and an independently verified replacement."""

import hashlib
import os

import pytest
import yaml

from keystone.cli import main
from keystone.tls import load_or_pin_fingerprint

OLD = "1" * 64
NEW = hashlib.sha256(b"new").hexdigest()
APPROVE = ["--previous", OLD, "--verified", NEW]


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("KEYSTONE_"):
            monkeypatch.delenv(name)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "state_dir": str(tmp_path),
                "controller": {"host": "192.0.2.10", "search_port": 8443},
                "device": {"advertise_ip": "192.0.2.11"},
            }
        )
    )
    for channel in ("control", "search", "api"):
        (tmp_path / f"controller-{channel}.sha256").write_text(OLD + "\n")
        (tmp_path / f"controller-{channel}.pem").write_text("original")
    (tmp_path / "device-state.json").write_text("adopted")
    calls = []

    def fetch(host, port):
        calls.append((host, port))
        return b"new"

    monkeypatch.setattr("keystone.cli.fetch_peer_certificate_der", fetch)
    return ["trust-recover", "-c", str(config)], tmp_path / "controller-search.sha256", calls


def snapshot(root):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}


def assert_only_pin_changed(before, pin):
    after = snapshot(pin.parent)
    assert after[pin.name][0] == (NEW + "\n").encode()
    assert after == {**before, pin.name: after[pin.name]}


@pytest.mark.parametrize(("channel", "port"), [("control", 7442), ("search", 8443), ("api", 443)])
def test_replace_only_selected_pin(recovery, channel, port, tmp_path, capsys):
    cmd, _, calls = recovery
    before = snapshot(tmp_path)
    pin = tmp_path / f"controller-{channel}.sha256"
    assert main([*cmd, channel]) == 0
    out = capsys.readouterr().out
    assert all(s in out for s in (channel, str(pin), OLD, NEW))
    assert snapshot(tmp_path) == before
    assert main([*cmd, channel, *APPROVE]) == 0
    assert "restart" in capsys.readouterr().out.lower()
    assert calls == [("192.0.2.10", port)] * 3
    assert_only_pin_changed(before, pin)


@pytest.mark.parametrize(
    "flags",
    [
        ["--verified", NEW],
        ["--previous", OLD],
        ["--previous", OLD, "--verified", NEW[:16]],
        ["--previous", OLD, "--verified", "2" * 64],
        ["--previous", "3" * 64, "--verified", NEW],
    ],
)
def test_invalid_approval(recovery, flags, tmp_path):
    cmd, _, _ = recovery
    before = snapshot(tmp_path)
    assert main([*cmd, "search", *flags]) == 1
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "mode", ["missing", "malformed", "symlink", "yaml", "env", "invalid_yaml_pin"]
)
def test_unwritable_sources(recovery, mode, tmp_path, monkeypatch, capsys):
    cmd, pin, _ = recovery
    if mode in ("missing", "symlink"):
        pin.unlink()
        if mode == "symlink":
            pin.symlink_to(tmp_path / "controller-control.sha256")
    elif mode == "invalid_yaml_pin":
        monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            "controller: {host: 192.0.2.10, search_fingerprint: false}"
        )
    elif mode == "malformed":
        pin.write_text("invalid")
    else:
        config = tmp_path / "config.yaml"
        data = yaml.safe_load(config.read_text())
        data["controller"]["search_fingerprint"] = OLD
        config.write_text(yaml.safe_dump(data))
        if mode == "env":
            monkeypatch.setenv("KEYSTONE_CONTROLLER_SEARCH_FINGERPRINT", "4" * 64)
        assert main([*cmd, "search"]) == 0
        out = capsys.readouterr().out
        assert (
            "KEYSTONE_CONTROLLER_SEARCH_FINGERPRINT"
            if mode == "env"
            else "controller.search_fingerprint"
        ) in out
        assert ("4" * 64 if mode == "env" else OLD) in out
    before = snapshot(tmp_path)
    assert main([*cmd, "search", *APPROVE]) == 1
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("change", ["peer", "pin", "config", "timeout"])
def test_recheck_before_write(recovery, change, tmp_path, monkeypatch):
    cmd, pin, _ = recovery
    before = snapshot(tmp_path)
    count = 0

    def fetch(host, port):
        nonlocal count, before
        count += 1
        if count == 2:
            if change == "peer":
                return b"different"
            if change == "timeout":
                raise TimeoutError()
            if change == "pin":
                pin.write_text("5" * 64)
            else:
                config = tmp_path / "config.yaml"
                data = yaml.safe_load(config.read_text())
                data["controller"]["search_fingerprint"] = OLD
                config.write_text(yaml.safe_dump(data))
            before = snapshot(tmp_path)
        return b"new"

    monkeypatch.setattr("keystone.cli.fetch_peer_certificate_der", fetch)
    assert main([*cmd, "search", *APPROVE]) == 1
    assert count == 2
    assert snapshot(tmp_path) == before


def test_two_approvals_from_same_initial_pin(recovery, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    cmd, pin, _ = recovery
    before = snapshot(tmp_path)
    probes = Barrier(2, timeout=5)

    def fetch(host, port):
        probes.wait()
        return b"new"

    monkeypatch.setattr("keystone.cli.fetch_peer_certificate_der", fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(main, [*cmd, "search", *APPROVE]) for _ in range(2)]
        assert sorted(result.result() for result in results) == [0, 1]
    assert_only_pin_changed(before, pin)


def test_failed_atomic_replace_preserves_original(recovery, tmp_path, monkeypatch):
    cmd, _, _ = recovery
    before = snapshot(tmp_path)

    def fail_replace(src, dst):
        raise PermissionError("read only")

    monkeypatch.setattr(os, "replace", fail_replace)
    assert main([*cmd, "search", *APPROVE]) == 1
    assert snapshot(tmp_path) == before


def test_first_use_still_requires_opt_in_when_auto_pin_disabled(tmp_path, monkeypatch):
    calls = []

    def fetch(host, port):
        calls.append(port)
        return b"new"

    monkeypatch.setattr("keystone.tls.fetch_peer_certificate_der", fetch)
    args = (tmp_path, "search", "192.0.2.10", 7443)
    with pytest.raises(ValueError, match="No pinned TLS fingerprint"):
        load_or_pin_fingerprint(*args, auto_pin=False)
    assert not calls and not list(tmp_path.iterdir())
    digest, pem = load_or_pin_fingerprint(*args)
    assert digest == NEW and pem.is_file()
    assert load_or_pin_fingerprint(*args, auto_pin=False) == (NEW, pem)
    assert calls == [7443]


def test_legacy_probe_cannot_undo_recovery(recovery, monkeypatch, capsys):
    cmd, pin, _ = recovery
    old = hashlib.sha256(b"old").hexdigest()
    pin.write_text(old + "\n")
    legacy_probe = True

    def fetch(host, port):
        nonlocal legacy_probe
        if port == 8443 and legacy_probe:
            legacy_probe = False
            # The old peer's response is still in flight when recovery completes.
            assert main([*cmd, "search", "--previous", old, "--verified", NEW]) == 0
            return b"old"
        return b"new"

    monkeypatch.setattr("keystone.cli.fetch_peer_certificate_der", fetch)
    assert main(["trust", *cmd[1:], "--pin"]) == 1
    assert "search pin changed" in capsys.readouterr().err
    assert pin.read_text() == NEW + "\n"


def test_configured_pin_still_overrides_stored_pin(recovery, tmp_path):
    _, pin, _ = recovery
    load_or_pin_fingerprint(tmp_path, "search", "192.0.2.10", 8443, configured_fingerprint=NEW)
    assert pin.read_text() == NEW + "\n"


@pytest.mark.parametrize("host", [False, 123, [], "   "])
@pytest.mark.parametrize("advertise", [True, False])
def test_invalid_host_fails_before_probe(recovery, tmp_path, capsys, host, advertise):
    cmd, _, calls = recovery
    config = tmp_path / "config.yaml"
    data = yaml.safe_load(config.read_text())
    data["controller"]["host"] = host
    if not advertise:
        del data["device"]
    config.write_text(yaml.safe_dump(data))
    before = snapshot(tmp_path)
    assert main([*cmd, "search", *APPROVE]) == 1
    assert "controller.host" in capsys.readouterr().err
    assert not calls
    assert snapshot(tmp_path) == before
