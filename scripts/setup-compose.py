"""Prepare the local files used by docker-compose.yml on a Linux Docker host.

Works either inside a cloned repository (scripts/setup-compose.py) or standalone
in an empty directory without cloning. When config.example.yaml or a Compose
file is not present locally, it downloads them from GitHub (override the branch
or tag with KEYSTONE_REF; pass KEYSTONE_CONTROLLER_IP to skip the prompt).
"""

import ipaddress
import os
import re
import secrets
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

KEYSTONE_ID = "10001"  # UID and GID of the keystone user in the image
RAW_BASE_URL = "https://raw.githubusercontent.com/seeARMS/keystone"
COMPOSE_FILENAMES = ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")


def resolve_target_dir() -> Path:
    script = globals().get("__file__")
    if script:
        script_path = Path(script).resolve()
        if (
            script_path.parent.name == "scripts"
            and (script_path.parents[1] / "config.example.yaml").is_file()
        ):
            return script_path.parents[1]
    return Path.cwd().resolve()


def github_ref() -> str:
    ref = os.environ.get("KEYSTONE_REF", "main").strip() or "main"
    if (
        not re.fullmatch(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*", ref)
        or ".." in ref.split("/")
    ):
        raise SystemExit(f"Invalid KEYSTONE_REF: {ref!r}")
    return ref


def fetch_repo_file(rel_path: str) -> str:
    url = f"{RAW_BASE_URL}/{github_ref()}/{rel_path}"
    request = urllib.request.Request(url, headers={"User-Agent": "keystone-setup-compose"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError, UnicodeDecodeError) as exc:
        raise SystemExit(f"Could not download {rel_path} from {url}: {exc}") from exc


def create_file(path: Path, contents: str, *, mode: int = 0o600) -> None:
    # Publish a complete file atomically. An existing file always wins.
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as temp:
        temp.write(contents)
        temp.flush()
        if mode != 0o600:
            os.chmod(temp.name, mode)
        try:
            os.link(temp.name, path)
        except FileExistsError:
            pass


def parse_env(text: str) -> dict[str, str]:
    values = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip()] = value.strip().strip("'\"")
    return values


def controller_address(env: dict[str, str]) -> ipaddress.IPv4Address:
    # Reuse the value from an earlier setup if only config.yaml is missing.
    try:
        return ipaddress.IPv4Address(env.get("KEYSTONE_CONTROLLER_IP", ""))
    except ValueError:
        pass  # Unset, or a custom pg_hba allowlist with several IPs or CIDRs.
    try:
        raw = os.environ.get("KEYSTONE_CONTROLLER_IP", "").strip() or input(
            "UniFi Protect controller IPv4 address: "
        ).strip()
        return ipaddress.IPv4Address(raw)
    except (EOFError, ValueError) as exc:
        raise SystemExit("Enter a single IPv4 address for LAN discovery.") from exc


def main(target: Path | None = None) -> None:
    work_dir = target if target is not None else resolve_target_dir()
    env_file = work_dir / ".env"
    config = work_dir / "config.yaml"
    state = work_dir / "state"
    for path in (env_file, config, state):
        if path.is_symlink():
            raise SystemExit(f"Setup requires a regular local path for {path.name}.")
    if config.is_dir():
        raise SystemExit(
            "config.yaml is a directory, which Docker creates if Compose starts before setup. "
            "Remove it with 'sudo rmdir config.yaml' and rerun setup."
        )
    if not env_file.exists() and (work_dir / "pgdata").exists():
        raise SystemExit("Existing pgdata found. Restore its .env with the original database password.")

    if not env_file.exists():
        if config.exists():
            print("Use the controller.host address from your existing config.yaml.")
        create_file(
            env_file,
            f"KEYSTONE_CONTROLLER_IP={controller_address({})}\n"
            f"KEYSTONE_PG_ADMIN_PASSWORD={secrets.token_hex(32)}\n",
        )
    env_text = env_file.read_text(encoding="utf-8")
    env = parse_env(env_text)
    if "KEYSTONE_CONFIG_GID" not in env:
        # Keystone reads config.yaml through this group (group_add in docker-compose.yml).
        # It is the operator's group, so files that editors save as replacements keep it.
        env["KEYSTONE_CONFIG_GID"] = str(os.getgid() or KEYSTONE_ID)
        separator = "" if env_text.endswith("\n") else "\n"
        with env_file.open("a", encoding="utf-8") as f:
            f.write(f"{separator}KEYSTONE_CONFIG_GID={env['KEYSTONE_CONFIG_GID']}\n")
    if not config.exists():
        example_path = work_dir / "config.example.yaml"
        if example_path.is_file():
            template = example_path.read_text(encoding="utf-8")
        else:
            template = fetch_repo_file("config.example.yaml")
        contents, count = re.subn(
            r"(?m)^(controller:\n  host:) .+$", rf'\g<1> "{controller_address(env)}"', template
        )
        if count != 1:
            raise SystemExit("Could not find controller.host in config.example.yaml.")
        create_file(config, contents)

    compose_file = work_dir / "docker-compose.yml"
    if not any((work_dir / name).is_file() for name in COMPOSE_FILENAMES):
        if compose_file.is_symlink() or compose_file.exists():
            raise SystemExit(f"Setup requires a regular local path for {compose_file.name}.")
        create_file(compose_file, fetch_repo_file("docker-compose.yml"), mode=0o644)

    # The operator edits the config and Keystone reads it. Keystone owns state.
    privileged = [] if os.geteuid() == 0 else ["sudo"]
    env_file.chmod(0o600)
    subprocess.run(
        [*privileged, "install", "-d", "-m", "0700", "-o", KEYSTONE_ID, "-g", KEYSTONE_ID, state],
        check=True,
    )
    subprocess.run([*privileged, "chgrp", env["KEYSTONE_CONFIG_GID"], config], check=True)
    subprocess.run([*privileged, "chmod", "0640", config], check=True)
    print("Set vision.base_url and vision.model in config.yaml, then run docker compose up -d.")


if __name__ == "__main__":
    main()
