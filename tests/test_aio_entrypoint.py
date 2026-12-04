import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from keystone.brand import env_var
from keystone.config import load_config

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "docker/aio-entrypoint.sh"
EXAMPLE_CONFIG = ROOT / "config.example.yaml"
UNRAID_TEMPLATE = ROOT / "unraid/keystone.xml"
VISION_URL = "http://192.0.2.50:11434"


def test_aio_entrypoint_bash_syntax():
    subprocess.run(["bash", "-n", ENTRYPOINT], check=True)


def test_unraid_template_variables():
    container = ET.parse(UNRAID_TEMPLATE).getroot()
    assert container.tag == "Container"
    assert container.get("version") == "2"

    fields = container.findall("Config")
    attributes = {
        "Name",
        "Target",
        "Default",
        "Mode",
        "Description",
        "Type",
        "Display",
        "Required",
        "Mask",
    }
    for field in fields:
        assert attributes <= field.attrib.keys()
    assert len({field.attrib["Target"] for field in fields}) == len(fields)

    variables = {
        field.attrib["Target"]: field for field in fields if field.get("Type") == "Variable"
    }
    config_env = {
        env_var(suffix)
        for suffix in re.findall(r'\(\s*"([A-Z0-9_]+)",\s*cfg\.', inspect.getsource(load_config))
    }
    entrypoint_env = set(re.findall(r"\bKEYSTONE_[A-Z0-9_]+\b", ENTRYPOINT.read_text()))
    assert variables.keys() <= config_env | entrypoint_env
    assert variables["KEYSTONE_CONTROLLER_HOST"].get("Required") == "true"

    provider = variables["KEYSTONE_VISION_PROVIDER"]
    assert provider.attrib["Default"].split("|") == [
        "",
        "ollama",
        "openai-compatible",
        "openai",
        "anthropic",
        "disabled",
    ]
    assert not provider.text

    for target in ("PROVIDER", "BASE_URL", "MODEL", "API_KEY"):
        assert variables[f"KEYSTONE_VISION_{target}"].get("Required") == "false"
    for target in ("BASE_URL", "MODEL", "API_KEY"):
        field = variables[f"KEYSTONE_VISION_{target}"]
        assert field.get("Default") == ""
        assert not field.text
    api_key = variables["KEYSTONE_VISION_API_KEY"]
    assert api_key.get("Mask") == "true"
    assert api_key.get("Display") == "advanced"

    for target in ("KEYSTONE_STT_ENABLED", "KEYSTONE_LPR_ENABLED", "KEYSTONE_ENHANCE_ENABLED"):
        field = variables[target]
        assert field.get("Default") == "true|false"
        assert field.text == "true"
        assert field.get("Required") == "false"

    faces = variables["KEYSTONE_FACES_ENABLED"]
    assert faces.get("Default") == "false|true"
    assert faces.text == "false"
    assert "non-commercial" in faces.get("Description", "")

    aiport = variables["KEYSTONE_AIPORT_ENABLED"]
    assert aiport.get("Default") == "false|true"
    assert aiport.text == "false"

    for target, default in {
        "PROVIDER": "|auto|openvino|migraphx|cpu",
        "OPENVINO_DEVICE": "",
        "FFMPEG_HWACCEL": "|auto|vaapi|none",
    }.items():
        field = variables[f"KEYSTONE_ACCEL_{target}"]
        assert field.get("Default") == default
        assert field.get("Display") == "advanced"
        assert field.get("Required") == "false"
        assert not field.text

    assert container.findtext("Repository") == "ghcr.io/seearms/keystone-aio:latest"
    assert "ghcr.io/seearms/keystone-aio:latest-intel" in container.findtext("Overview", "")
    assert not container.findall("./Config[@Type='Device']")


@pytest.fixture(scope="module")
def aio_bash():
    # The entrypoint uses wait -n with explicit child PIDs, supported since Bash 5.1.
    bash = shutil.which("bash")
    assert bash
    result = subprocess.run(
        [bash, "-c", "(( BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1] >= 501 ))"],
        check=False,
    )
    if result.returncode != 0:
        pytest.skip("AIO startup tests require Bash 5.1 or newer")
    return bash


@pytest.fixture
def aio_start(tmp_path, aio_bash):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pgdata = tmp_path / "postgres"
    pgdata.mkdir()
    (pgdata / "PG_VERSION").write_text("17\n")
    config_path = tmp_path / "config.yaml"
    # Point the real startup script at test devices without touching host GPU devices.
    entrypoint = tmp_path / ENTRYPOINT.name
    script = ENTRYPOINT.read_text().replace("/dev/dri/", f"{tmp_path}/dri/")
    entrypoint.write_text(script.replace("/dev/kfd", f"{tmp_path}/kfd"))
    stubs = {
        "install": 'if [ "$1" != "-d" ]; then cp "$EXAMPLE_CONFIG" "$KEYSTONE_CONFIG"; fi',
        "chown": "exit 0",
        "setpriv": r"""is_keystone=false
if [ "$1" = "--reuid=keystone" ]; then is_keystone=true; fi
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    if "$is_keystone"; then printf '%s\n' "$1" >> "$SETPRIV_LOG"; fi
    shift
done
test "$#" -gt 0 || exit 1
shift
exec "$@"
""",
        "id": 'test "$*" = "-G keystone" && echo "10001 78 107"',
        "stat": """case "${3##*/}" in
    renderD128|card1) echo 109 ;;
    card0) echo 107 ;;
    kfd) echo 110 ;;
    renderD129) echo 111 ;;
    *) exit 1 ;;
esac
""",
        "postgres": 'echo "$$" > "$PGDATA/test.pid"; exec sleep 15',
        "pg_isready": 'while [ ! -s "$PGDATA/test.pid" ]; do sleep 0.01; done',
        "psql": 'if [ "${6:-}" = "-c" ]; then echo 1; else cat >/dev/null; fi',
        "pg_ctl": 'kill "$(cat "$PGDATA/test.pid")"; rm "$PGDATA/test.pid"',
        "python3": 'exec "$TEST_PYTHON" "$@"',
        "keystone": """test "$1" = run || exit 1
exec python3 - <<'PY'
import json
from dataclasses import asdict
from keystone.config import load_config
from keystone.vlm import VisionClient

vision = load_config().vision
print(json.dumps(dict(asdict(vision), enabled=VisionClient(vision).enabled)))
PY
""",
    }
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.defpath}",
        "EXAMPLE_CONFIG": str(EXAMPLE_CONFIG),
        "TEST_PYTHON": sys.executable,
        "SETPRIV_LOG": str(tmp_path / "setpriv.log"),
        "PGDATA": str(pgdata),
        "KEYSTONE_CONFIG": str(config_path),
        "KEYSTONE_STATE_DIR": str(tmp_path / "state"),
        "KEYSTONE_CONTROLLER_HOST": "192.0.2.10",
        "KEYSTONE_DEVICE_ADVERTISE_IP": "192.0.2.11",
    }

    def start(**overrides):
        result = subprocess.run(
            [aio_bash, entrypoint],
            env={**env, **overrides},
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(result.stdout.splitlines()[-1])

    return start, config_path


@pytest.mark.parametrize(
    ("has_dri", "has_kfd", "groups"),
    [
        (False, False, "--init-groups"),
        (True, False, "--groups=78,107,109,10001"),
        (False, True, "--groups=78,107,110,10001"),
        (True, True, "--groups=78,107,109,110,10001"),
    ],
)
def test_aio_keystone_supplementary_groups(aio_start, has_dri, has_kfd, groups):
    start, config_path = aio_start
    if has_dri:
        dri = config_path.parent / "dri"
        dri.mkdir()
        (dri / "renderD129").touch()  # A regular file should never supply a group.
        for name in ("renderD128", "card0", "card1"):
            (dri / name).symlink_to("/dev/null")
    if has_kfd:
        (config_path.parent / "kfd").symlink_to("/dev/null")

    start()

    assert (config_path.parent / "setpriv.log").read_text().splitlines() == [
        "--reuid=keystone",
        "--regid=keystone",
        groups,
    ]


@pytest.mark.parametrize("provider", [None, "", "ollama"])
def test_aio_enables_ollama_after_adding_url(aio_start, provider):
    start, config_path = aio_start
    env = (
        {}
        if provider is None
        else {
            "KEYSTONE_VISION_PROVIDER": provider,
            "KEYSTONE_VISION_BASE_URL": "",
        }
    )
    assert not start(**env)["enabled"]
    assert config_path.read_bytes() == EXAMPLE_CONFIG.read_bytes()

    vision = start(**(env | {"KEYSTONE_VISION_BASE_URL": VISION_URL}))
    assert vision["enabled"]
    assert vision["provider"] == "ollama"
    assert vision["base_url"] == VISION_URL
    assert config_path.read_bytes() == EXAMPLE_CONFIG.read_bytes()


@pytest.mark.parametrize(
    ("provider", "url", "expected_url"),
    [
        ("openai-compatible", VISION_URL, VISION_URL),
        ("openai", "", "https://api.openai.com"),
        ("anthropic", "", "https://api.anthropic.com"),
        ("openai", VISION_URL, VISION_URL),
        ("anthropic", VISION_URL, VISION_URL),
    ],
)
def test_aio_configures_non_ollama_provider(aio_start, provider, url, expected_url):
    start, _ = aio_start
    vision = start(
        KEYSTONE_VISION_PROVIDER=provider,
        KEYSTONE_VISION_BASE_URL=url,
        KEYSTONE_VISION_API_KEY="test-api-key",
        KEYSTONE_VISION_MODEL="test-vision-model",
    )
    assert vision["enabled"]
    assert vision["provider"] == provider
    assert vision["base_url"] == expected_url
    assert vision["api_key"] == "test-api-key"
    assert vision["model"] == "test-vision-model"


@pytest.mark.parametrize(("provider", "url"), [("openai-compatible", ""), ("disabled", VISION_URL)])
def test_aio_disables_vision_without_usable_provider(aio_start, provider, url):
    start, _ = aio_start
    vision = start(KEYSTONE_VISION_PROVIDER=provider, KEYSTONE_VISION_BASE_URL=url)
    assert not vision["enabled"]


@pytest.mark.parametrize("env", [{}, {"KEYSTONE_VISION_PROVIDER": ""}])
@pytest.mark.parametrize(
    ("edits", "provider", "enabled"),
    [
        ({"base_url": VISION_URL}, "ollama", True),
        ({"provider": "disabled"}, "disabled", False),
        ({"provider": "openai-compatible", "base_url": VISION_URL}, "openai-compatible", True),
    ],
)
def test_aio_preserves_manual_config(aio_start, env, edits, provider, enabled):
    start, config_path = aio_start
    assert not start()["enabled"]
    config = yaml.safe_load(config_path.read_text())
    config["vision"].update(edits)
    contents = yaml.safe_dump(config)
    config_path.write_text(contents)

    vision = start(**env)
    assert vision["enabled"] == enabled
    assert vision["provider"] == provider
    assert vision["base_url"] == config["vision"]["base_url"]
    assert config_path.read_text() == contents


@pytest.mark.parametrize(
    ("yaml_provider", "expected_enabled", "expected_url"),
    [
        ("openai", True, "https://api.openai.com"),
        ("anthropic", True, "https://api.anthropic.com"),
        ("openai-compatible", False, "http://192.0.2.20:11434"),
    ],
)
def test_aio_handles_yaml_provider_with_example_url(
    aio_start, yaml_provider, expected_enabled, expected_url
):
    start, config_path = aio_start
    assert not start()["enabled"]
    config = yaml.safe_load(config_path.read_text())
    config["vision"]["provider"] = yaml_provider
    config_path.write_text(yaml.safe_dump(config))

    vision = start(KEYSTONE_VISION_PROVIDER="", KEYSTONE_VISION_BASE_URL="")
    assert vision["enabled"] == expected_enabled
    assert vision["base_url"] == expected_url


@pytest.mark.parametrize("provider", ["openai-compatible", "openai", "anthropic"])
def test_aio_uses_yaml_url_with_explicit_provider(aio_start, provider):
    start, config_path = aio_start
    config_path.write_text(yaml.safe_dump({"vision": {"base_url": VISION_URL}}))

    vision = start(KEYSTONE_VISION_PROVIDER=provider, KEYSTONE_VISION_BASE_URL="")
    assert vision["enabled"]
    assert vision["provider"] == provider
    assert vision["base_url"] == VISION_URL
