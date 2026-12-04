import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "docker/Dockerfile.aio"])
def test_intel_image_is_opt_in(dockerfile):
    contents = (ROOT / dockerfile).read_text()
    stages = re.findall(r"^FROM (\S+) AS (\S+)$", contents, re.MULTILINE)
    expected = [("python:3.12-slim-trixie", "runtime")]
    if dockerfile == "Dockerfile":
        expected.append(("runtime", "cuda"))
    assert stages == [*expected, ("runtime", "intel"), ("runtime", "cpu")]

    intel = contents.split("FROM runtime AS intel\n", 1)[1].partition("FROM runtime AS cpu")[0]
    assert "sh /tmp/install-intel.sh" in intel
    assert "KEYSTONE_ACCEL_FFMPEG_HWACCEL" not in contents
    if dockerfile == "Dockerfile":
        assert re.search(r"^USER keystone$", intel, re.MULTILINE)


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "docker/Dockerfile.aio"])
def test_runtime_installs_mesa_va_drivers(dockerfile):
    runtime = (ROOT / dockerfile).read_text().split(" AS runtime\n", 1)[1].split("\nFROM ", 1)[0]
    packages = runtime.split("apt-get install -y --no-install-recommends", 1)[1].split("&&", 1)[0]
    assert "mesa-va-drivers" in packages.split()


def test_intel_install_script_syntax():
    subprocess.run(["sh", "-n", ROOT / "docker/install-intel.sh"], check=True)


def test_intel_workflow_builds_only_amd64_and_pushes_only_outside_prs():
    workflow = yaml.load((ROOT / ".github/workflows/docker.yml").read_text(), Loader=yaml.BaseLoader)
    assert "pull_request" in workflow["on"]
    images = workflow["jobs"]["image"]["strategy"]["matrix"]
    assert {platform["arch"] for platform in images["platform"]} == {"amd64", "arm64"}
    assert {image["name"] for image in images["image"]} == {
        "keystone", "keystone-postgres", "keystone-aio",
    }

    intel = workflow["jobs"]["intel"]
    assert intel["runs-on"] == "ubuntu-latest"
    assert {image["name"]: image["dockerfile"] for image in intel["strategy"]["matrix"]["image"]} == {
        "keystone": "Dockerfile",
        "keystone-aio": "docker/Dockerfile.aio",
    }
    actions = {step.get("uses"): step["with"] for step in intel["steps"] if "with" in step}
    metadata = actions["docker/metadata-action@v5"]
    assert metadata["flavor"] == "suffix=-intel,onlatest=true"
    assert metadata["tags"].splitlines() == [
        "type=edge,branch=main",
        "type=semver,pattern={{version}}",
        "type=semver,pattern={{major}}.{{minor}}",
        "type=sha",
    ]
    build = actions["docker/build-push-action@v6"]
    assert build["target"] == "intel"
    assert build["platforms"] == "linux/amd64"
    assert build["tags"] == "${{ steps.meta.outputs.tags }}"
    assert build["push"] == "${{ github.event_name != 'pull_request' }}"
