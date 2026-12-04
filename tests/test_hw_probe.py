"""Hardware diagnostics without host GPU access or installed vendor drivers."""

from __future__ import annotations

import errno
import importlib.util
import json
import os
import signal
import site
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from keystone import doctor, hw_probe, ort_runtime
from keystone.acceleration import acceleration_diagnostics
from keystone.config import AccelerationConfig

CPU = ort_runtime.CPU_EP
OPENVINO = ort_runtime.OPENVINO_EP


@pytest.fixture
def linux_devices(tmp_path, monkeypatch):
    dev = tmp_path / "dev"
    dri = dev / "dri"
    sysfs = tmp_path / "sys/class/drm"
    dev.mkdir()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "_DRI", dri)
    monkeypatch.setattr(hw_probe, "_DRM_SYSFS", sysfs)
    monkeypatch.setattr(hw_probe, "_KFD", dev / "kfd")
    monkeypatch.setattr(hw_probe, "_NVIDIA", dev / "nvidia0")
    monkeypatch.setattr(hw_probe, "DEFAULT_VAAPI_DEVICE", str(dri / "renderD128"))
    hw_probe.probe_render_nodes.cache_clear()
    hw_probe._probe_vaapi_ffmpeg.cache_clear()
    ort_runtime.probe_openvino_devices.cache_clear()
    yield dev, sysfs
    hw_probe.probe_render_nodes.cache_clear()
    hw_probe._probe_vaapi_ffmpeg.cache_clear()
    ort_runtime.probe_openvino_devices.cache_clear()


def _render_node(dev: Path, sysfs: Path, name: str, vendor: str | None) -> Path:
    node = dev / "dri" / name
    node.parent.mkdir(exist_ok=True)
    node.touch()
    if vendor is not None:
        pci = sysfs / name / "device"
        pci.mkdir(parents=True)
        (pci / "vendor").write_text(vendor + "\n")
        (pci / "device").write_text("0x1234\n")
    return node


def test_linux_inventory_sorted_and_missing_sysfs(linux_devices, monkeypatch):
    dev, sysfs = linux_devices
    nvidia = _render_node(dev, sysfs, "renderD131", "0x10DE")
    amd = _render_node(dev, sysfs, "renderD130", "0x1002")
    intel = _render_node(dev, sysfs, "renderD129", "0x8086")
    unknown = _render_node(dev, sysfs, "renderD132", None)
    (dev / "kfd").touch()
    (dev / "nvidia0").touch()

    def access(path, mode):
        assert mode == os.R_OK | os.W_OK
        return Path(path) != intel

    monkeypatch.setattr(os, "access", access)
    nodes = hw_probe.probe_render_nodes()
    assert [node.path for node in nodes] == list(map(str, (intel, amd, nvidia, unknown)))
    assert [node.vendor for node in nodes] == ["Intel", "AMD", "NVIDIA", None]
    assert [node.vendor_id for node in nodes] == ["0x8086", "0x1002", "0x10de", None]
    assert [node.device_id for node in nodes] == ["0x1234", "0x1234", "0x1234", None]
    assert [node.accessible for node in nodes] == [False, True, True, True]
    assert nodes[0].gid == intel.stat().st_gid
    assert hw_probe.probe_gpu_device_files() == (str(dev / "kfd"), str(dev / "nvidia0"))


def test_no_hardware_inventory_without_linux_devices(linux_devices, monkeypatch):
    dev, sysfs = linux_devices
    assert hw_probe.probe_render_nodes() == ()
    assert hw_probe.probe_gpu_device_files() == ()
    _render_node(dev, sysfs, "renderD128", "0x8086")
    hw_probe.probe_render_nodes.cache_clear()
    monkeypatch.setattr(sys, "platform", "darwin")
    assert hw_probe.probe_render_nodes() == ()
    assert hw_probe.probe_gpu_device_files() == ()


@pytest.mark.parametrize("failure", [None, "permission", "driver", "timeout", "executable"])
def test_vaapi_ffmpeg_initializes_and_caches_result(linux_devices, monkeypatch, failure):
    dev, sysfs = linux_devices
    device = _render_node(dev, sysfs, "renderD128", "0x8086")
    monkeypatch.setattr(os, "access", lambda *_: failure != "permission")
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["timeout"] == 5 and kwargs["check"]
        assert argv[0] == "ffmpeg"
        assert argv[argv.index("-init_hw_device") + 1] == f"vaapi=va:{device}"
        if failure == "driver":
            raise subprocess.CalledProcessError(1, argv)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 5)
        if failure == "executable":
            raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(subprocess, "run", run)
    assert not hw_probe.probe_vaapi_ffmpeg("ffmpeg", str(device.with_name("absent")))
    for _ in range(2):
        assert hw_probe.probe_vaapi_ffmpeg("ffmpeg", str(device)) is (failure is None)
    assert len(calls) == (0 if failure == "permission" else 1)


def test_vaapi_ffmpeg_recovers_after_transient_permission_or_timeout(linux_devices, monkeypatch):
    dev, sysfs = linux_devices
    device = _render_node(dev, sysfs, "renderD128", "0x8086")
    accessible = False
    monkeypatch.setattr(os, "access", lambda *_: accessible)
    now = [100.0]
    monkeypatch.setattr(hw_probe.time, "monotonic", lambda: now[0])
    outcomes = [subprocess.TimeoutExpired(["ffmpeg"], 5), None]

    def run(argv, **_kwargs):
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome

    monkeypatch.setattr(subprocess, "run", run)
    # Inaccessible device is not cached: recovers immediately once accessible.
    assert not hw_probe.probe_vaapi_ffmpeg("ffmpeg", str(device))
    accessible = True
    # Transient FFmpeg timeout is cached for the negative TTL, then retries and succeeds.
    assert not hw_probe.probe_vaapi_ffmpeg("ffmpeg", str(device))
    assert not hw_probe.probe_vaapi_ffmpeg("ffmpeg", str(device))
    assert len(outcomes) == 1
    now[0] += hw_probe._VAAPI_FAILURE_TTL_S + 1.0
    assert hw_probe.probe_vaapi_ffmpeg("ffmpeg", str(device))
    assert not outcomes


def test_auto_vaapi_selects_an_alternate_only_for_missing_default(linux_devices, monkeypatch):
    dev, sysfs = linux_devices
    first = _render_node(dev, sysfs, "renderD129", "0x8086")
    second = _render_node(dev, sysfs, "renderD130", "0x1002")
    default = hw_probe.DEFAULT_VAAPI_DEVICE
    calls = []

    def probe(ffmpeg, node):
        calls.append((ffmpeg, node))
        return Path(node) == second

    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", probe)
    assert hw_probe.probe_video_decode("ffmpeg", "auto", default) == ("vaapi", str(second))
    assert calls == [("ffmpeg", str(first)), ("ffmpeg", str(second))]
    calls.clear()
    assert hw_probe.probe_video_decode("ffmpeg", "auto", str(first)) == (None, None)
    assert hw_probe.probe_video_decode("ffmpeg", "vaapi", default) == (None, None)
    assert calls == [("ffmpeg", str(first)), ("ffmpeg", default)]
    Path(default).touch()
    calls.clear()
    assert hw_probe.probe_video_decode("ffmpeg", "auto", default) == (None, None)
    assert calls == [("ffmpeg", default)]


def test_openvino_probe_names_and_optional_runtime(linux_devices, monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        home = Path(kwargs["env"]["HOME"])
        assert (home / "intel" / "openvino_telemetry").read_text(encoding="ascii").strip() == "0"
        assert kwargs["env"]["DO_NOT_TRACK"] == "1"
        assert kwargs["env"]["PYTHONUSERBASE"] == (os.environ.get("PYTHONUSERBASE") or site.getuserbase())
        assert argv[0] == sys.executable and argv[1] == "-c"
        payload = json.dumps([["CPU", "Intel CPU"], ["GPU.0", "Intel UHD Graphics 770"], ["NPU", "NPU"]])
        return subprocess.CompletedProcess(argv, 0, stdout=f"driver notice\n{payload}\n", stderr="")

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "openvino" else None)
    monkeypatch.setattr(subprocess, "run", fake_run)
    for _ in range(2):
        assert ort_runtime.probe_openvino_devices() == (
            ("CPU", "Intel CPU"), ("GPU.0", "Intel UHD Graphics 770"), ("NPU", "NPU"),
        )
    assert len(calls) == 1

    ort_runtime.probe_openvino_devices.cache_clear()
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Should skip subprocess when openvino is absent"))
    assert ort_runtime.probe_openvino_status() == ort_runtime.OpenVinoProbeResult(None)


def test_openvino_probe_isolates_native_crash_and_timeout(linux_devices, monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "openvino" else None)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **_kw: subprocess.CompletedProcess(
            argv, -signal.SIGABRT, stdout="", stderr="free(): invalid next size (fast)\n"
        ),
    )
    crashed = ort_runtime.probe_openvino_status()
    assert crashed.devices is None and crashed.crashed is True
    assert crashed.error and "SIGABRT" in crashed.error and "invalid next size" in crashed.error

    ort_runtime.probe_openvino_status.cache_clear()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(argv, 10)),
    )
    timed_out = ort_runtime.probe_openvino_status()
    assert timed_out.devices is None and timed_out.crashed is True
    assert timed_out.error and "timed out" in timed_out.error

    ort_runtime.probe_openvino_status.cache_clear()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **_kw: subprocess.CompletedProcess(
            argv, 1, stdout="", stderr="ModuleNotFoundError: No module named 'openvino'\n"
        ),
    )
    assert ort_runtime.probe_openvino_status() == ort_runtime.OpenVinoProbeResult(None)

    ort_runtime.probe_openvino_status.cache_clear()
    monkeypatch.setattr(
        tempfile,
        "TemporaryDirectory",
        lambda **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")),
    )
    io_err = ort_runtime.probe_openvino_status()
    assert io_err.devices is None and io_err.crashed is False
    assert io_err.error and "No space left on device" in io_err.error


def test_linux_diagnostics_identify_permissions_and_drivers(linux_devices, monkeypatch):
    dev, sysfs = linux_devices
    blocked = _render_node(dev, sysfs, "renderD128", "0x8086")
    accessible = _render_node(dev, sysfs, "renderD129", "0x8086")
    monkeypatch.setattr(os, "access", lambda node, _: Path(node) != blocked)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("FFmpeg driver probe must be mocked"))
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _node: False)
    monkeypatch.setattr("keystone.acceleration.available_providers", lambda: (OPENVINO, CPU))
    monkeypatch.setattr(
        "keystone.acceleration.probe_openvino_status",
        lambda: ort_runtime.OpenVinoProbeResult((("CPU", "Intel CPU"),)),
    )
    config = AccelerationConfig(provider="openvino", ffmpeg_device=str(accessible))
    report = acceleration_diagnostics(config, "ffmpeg")
    assert report["hardware"]["videoDecode"] == {"ready": False, "backend": "software", "device": None}
    assert report["openvinoDevices"] == [{"id": "CPU", "name": "Intel CPU"}]
    hints = report["diagnostics"]
    assert len(hints) == 3
    assert str(blocked) in hints[0] and f"GID {blocked.stat().st_gid}" in hints[0]
    assert "intel-opencl-icd" in hints[1] and "libze-intel-gpu1" in hints[1]
    assert "intel-media-va-driver" in hints[2] and "mesa-va-drivers" in hints[2]


@pytest.mark.parametrize(
    ("config", "providers"),
    [
        (AccelerationConfig(enabled=False, provider="openvino"), (OPENVINO, CPU)),
        (AccelerationConfig(enabled=True, provider="cpu"), (OPENVINO, CPU)),
        (AccelerationConfig(enabled=True, provider="auto"), (CPU,)),
        (AccelerationConfig(enabled=True, provider="cuda"), (OPENVINO, CPU)),
    ],
)
def test_diagnostics_skips_openvino_probe_when_unused(linux_devices, monkeypatch, config, providers):
    monkeypatch.setattr("keystone.acceleration.available_providers", lambda: providers)
    monkeypatch.setattr("keystone.acceleration.probe_video_decode", lambda *_: (None, None))
    monkeypatch.setattr(
        "keystone.acceleration.probe_openvino_status",
        lambda: pytest.fail("probe_openvino_status must not run when OpenVINO is unused"),
    )
    report = acceleration_diagnostics(config, "ffmpeg")
    assert report["openvinoDevices"] == []


def test_diagnostics_reports_openvino_probe_crash(linux_devices, monkeypatch):
    monkeypatch.setattr("keystone.acceleration.available_providers", lambda: (OPENVINO, CPU))
    monkeypatch.setattr("keystone.acceleration.probe_video_decode", lambda *_: (None, None))
    monkeypatch.setattr(
        "keystone.acceleration.probe_openvino_status",
        lambda: ort_runtime.OpenVinoProbeResult(
            None, error="OpenVINO device probe crashed (SIGABRT)", crashed=True
        ),
    )
    report = acceleration_diagnostics(AccelerationConfig(provider="auto"), "ffmpeg")
    assert report["openvinoDevices"] == []
    assert any("SIGABRT" in hint and "KEYSTONE_ACCEL=cpu" in hint for hint in report["diagnostics"])


@pytest.mark.parametrize("explicit_vaapi", [True, False])
def test_doctor_hardware_is_read_only_and_informational(
    linux_devices, tmp_path, monkeypatch, capsys, explicit_vaapi
):
    config = tmp_path / "config.yaml"
    before = (
        "controller:\n  host: 192.0.2.10\n"
        "device:\n  enabled: false\n  discovery_enabled: false\n"
        "aiport:\n  enabled: true\n"
        "web:\n  enabled: false\n"
        "acceleration:\n  provider: cpu\n"
        f"  ffmpeg_hwaccel: {'vaapi' if explicit_vaapi else 'auto'}\n"
        f"  ffmpeg_device: {hw_probe.DEFAULT_VAAPI_DEVICE}\n"
    )
    config.write_text(before)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: [CPU]))
    monkeypatch.setattr(
        "keystone.acceleration.probe_openvino_status",
        lambda: pytest.fail("doctor must not probe OpenVINO when provider=cpu"),
    )
    monkeypatch.setattr(doctor, "_probe_process", lambda *_args: "ok")
    monkeypatch.setattr(doctor, "_tcp_open", lambda *_args: True)
    monkeypatch.setattr(doctor, "_listener", lambda *_args: None)
    assert doctor.command(str(config)) == 0
    assert config.read_text() == before
    output = capsys.readouterr().out
    assert "INFO  Hardware acceleration" in output
    assert "INFO  Video decode: software" in output
    assert f"INFO  ONNX Runtime providers: {CPU}" in output
    assert "INFO  OpenVINO devices: skipped (provider=cpu)" in output
    assert ("WARN  No /dev/dri render nodes found" in output) is explicit_vaapi
