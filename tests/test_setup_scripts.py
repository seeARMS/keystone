import importlib.util
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from keystone.config import load_config
from keystone.vlm import VisionClient

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
CONTROLLER = "192.0.2.10"
PLACEHOLDER_URL = "http://192.0.2.20:11434"
VISION_URL = 'https://192.0.2.30:8080/v1?a=b&c=d|e # "📷"\\'
VISION_ENV_CASES = [
    pytest.param(
        {"KEYSTONE_VISION_BASE_URL": VISION_URL, "KEYSTONE_OLLAMA_URL": PLACEHOLDER_URL},
        "ollama",
        VISION_URL,
        id="primary",
    ),
    pytest.param({"KEYSTONE_OLLAMA_URL": VISION_URL}, "ollama", VISION_URL, id="legacy"),
    pytest.param(
        {"KEYSTONE_VISION_BASE_URL": "", "KEYSTONE_OLLAMA_URL": VISION_URL},
        "disabled",
        PLACEHOLDER_URL,
        id="primary-empty",
    ),
    pytest.param({"KEYSTONE_OLLAMA_URL": ""}, "disabled", PLACEHOLDER_URL, id="legacy-empty"),
]


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    for name in (
        "KEYSTONE_CONTROLLER_IP",
        "KEYSTONE_CONTROLLER_HOST",
        "KEYSTONE_VISION_BASE_URL",
        "KEYSTONE_VISION_PROVIDER",
        "KEYSTONE_OLLAMA_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def setup_compose(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("setup_compose", SCRIPTS / "setup-compose.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "config.example.yaml").write_bytes((REPO / "config.example.yaml").read_bytes())
    (tmp_path / "docker-compose.yml").write_bytes((REPO / "docker-compose.yml").read_bytes())
    monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setattr(module, "subprocess", SimpleNamespace(run=Mock()))
    monkeypatch.setattr(
        "builtins.input", Mock(side_effect=AssertionError("Unexpected setup prompt"))
    )
    return module


def test_compose_setup_with_vision_url(setup_compose, tmp_path, monkeypatch, capsys):
    prompt = Mock(side_effect=[CONTROLLER, VISION_URL])
    monkeypatch.setattr("builtins.input", prompt)

    setup_compose.main()

    assert "Ollama or OpenAI-compatible URL" in prompt.call_args.args[0]
    config = load_config(tmp_path / "config.yaml")
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == "ollama"
    assert config.vision.base_url == VISION_URL
    output = capsys.readouterr().out
    assert "vision.model" in output
    assert "openai-compatible" in output
    assert "docker compose up -d" in output


@pytest.mark.parametrize("skip", ["", EOFError], ids=["enter", "eof"])
def test_compose_setup_without_vision_url(setup_compose, tmp_path, monkeypatch, capsys, skip):
    monkeypatch.setattr("builtins.input", Mock(side_effect=[CONTROLLER, skip]))

    setup_compose.main()

    config = load_config(tmp_path / "config.yaml")
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == "disabled"
    assert not VisionClient(config.vision).enabled
    output = capsys.readouterr().out
    assert "Event descriptions are disabled" in output
    assert "Find Anything" in output
    assert "docker compose up -d" in output


def test_compose_setup_rejects_invalid_vision_url(setup_compose, tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", Mock(side_effect=[CONTROLLER, "ftp://192.0.2.30"]))

    with pytest.raises(SystemExit, match=r"vision server URL must start with http:// or https://"):
        setup_compose.main()

    assert not (tmp_path / "config.yaml").exists()


def test_compose_rerun_preserves_existing_files(setup_compose, tmp_path):
    files = {
        tmp_path / ".env": f"KEYSTONE_CONTROLLER_IP={CONTROLLER}\nKEYSTONE_CONFIG_GID=10001\n",
        tmp_path / "config.yaml": "# Operator settings\nvision:\n  provider: disabled\n",
    }
    for path, contents in files.items():
        path.write_text(contents, encoding="utf-8")

    setup_compose.main()

    for path, contents in files.items():
        assert path.read_text(encoding="utf-8") == contents


@pytest.mark.parametrize(("vision_env", "provider", "base_url"), VISION_ENV_CASES)
def test_compose_setup_from_env(
    setup_compose, tmp_path, monkeypatch, vision_env, provider, base_url
):
    with monkeypatch.context() as setup_vars:
        setup_vars.setenv("KEYSTONE_CONTROLLER_IP", CONTROLLER)
        for name, value in vision_env.items():
            setup_vars.setenv(name, value)
        setup_compose.main()

    # Read the generated YAML without load_config's runtime environment override.
    config = load_config(tmp_path / "config.yaml")
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == provider
    assert config.vision.base_url == base_url
    env_lines = (tmp_path / ".env").read_text(encoding="utf-8").splitlines()
    assert f"KEYSTONE_CONTROLLER_IP={CONTROLLER}" in env_lines


@pytest.mark.parametrize("script", ["install.sh", "proxmox-lxc.sh"])
def test_shell_setup_syntax(script):
    subprocess.run(["bash", "-n", SCRIPTS / script], check=True)


def _make_fake_venv(tmp_path: Path) -> Path:
    fake_venv = tmp_path / "venv"
    bin_dir = fake_venv / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    wrapper = bin_dir / "python"
    wrapper.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
    return fake_venv


@pytest.mark.parametrize(("vision_env", "provider", "base_url"), VISION_ENV_CASES)
def test_install_config_generation(tmp_path, vision_env, provider, base_url):
    # Exercise the real writer against the repo template without running the system installer.
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    _, start, tail = installer.partition("\nwrite_config() {\n")
    body, end, _ = tail.partition("\n}\n")
    assert start and end
    config_path = tmp_path / "etc" / "keystone" / "config.yaml"
    harness = (
        'die() { echo "$*" >&2; exit 1; }\n'
        'ask() { die "Unexpected setup prompt"; }\n'
        'write_if_changed() { cat > "$1"; }\n'
        f"{start}{body}{end}\nwrite_config"
    )
    fake_venv = _make_fake_venv(tmp_path)
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", harness],
        env={
            **os.environ,
            **vision_env,
            "VENV": str(fake_venv),
            "SRC_DIR": str(REPO),
            "CONFIG": str(config_path),
            "KEYSTONE_CONTROLLER_IP": CONTROLLER,
        },
        check=True,
    )

    config = load_config(config_path)
    assert config.controller.host == CONTROLLER
    assert config.vision.provider == provider
    assert config.vision.base_url == base_url


def test_install_status_readback_ignores_shell_vision_env(tmp_path):
    installer = (SCRIPTS / "install.sh").read_text(encoding="utf-8")
    _, start, tail = installer.partition(
        "\nread -r controller web_host web_port web_enabled vision_provider < <("
    )
    line_end = tail.find('|| die "Could not read $CONFIG."')
    assert start and line_end != -1
    snippet = f"{start}{tail[:line_end]}|| exit 1\nprintf '%s\\n' \"$vision_provider\"\n"

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"state_dir: {tmp_path / 'state'}\n"
        f'controller:\n  host: "{CONTROLLER}"\n'
        'device:\n  advertise_ip: "192.0.2.11"\n'
        "vision:\n  provider: ollama\n  base_url: http://192.0.2.30:11434\n",
        encoding="utf-8",
    )
    fake_venv = _make_fake_venv(tmp_path)

    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", snippet],
        env={
            **os.environ,
            "VENV": str(fake_venv),
            "CONFIG": str(config_path),
            "KEYSTONE_VISION_PROVIDER": "disabled",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "ollama"
