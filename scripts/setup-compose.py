"""Prepare the local files used by docker-compose.yml on a Linux Docker host."""

import ipaddress
import os
import re
import secrets
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

REPO = Path(__file__).resolve().parents[1]
KEYSTONE_ID = "10001"  # UID and GID of the keystone user in the image


def create_private_file(path: Path, contents: str) -> None:
    # Publish a complete, owner-only file. An existing file always wins.
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as temp:
        temp.write(contents)
        temp.flush()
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
        return ipaddress.IPv4Address(input("UniFi Protect controller IPv4 address: ").strip())
    except (EOFError, ValueError) as exc:
        raise SystemExit("Enter a single IPv4 address for LAN discovery.") from exc


def main() -> None:
    env_file = REPO / ".env"
    config = REPO / "config.yaml"
    state = REPO / "state"
    for path in (env_file, config, state):
        if path.is_symlink():
            raise SystemExit(f"Setup requires a regular local path for {path.name}.")
    if config.is_dir():
        raise SystemExit(
            "config.yaml is a directory, which Docker creates if Compose starts before setup. "
            "Remove it with 'sudo rmdir config.yaml' and rerun setup."
        )
    if not env_file.exists() and (REPO / "pgdata").exists():
        raise SystemExit("Existing pgdata found. Restore its .env with the original database password.")

    if not env_file.exists():
        if config.exists():
            print("Use the controller.host address from your existing config.yaml.")
        create_private_file(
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
        template = (REPO / "config.example.yaml").read_text(encoding="utf-8")
        contents, count = re.subn(
            r"(?m)^(controller:\n  host:) .+$", rf'\g<1> "{controller_address(env)}"', template
        )
        if count != 1:
            raise SystemExit("Could not find controller.host in config.example.yaml.")
        create_private_file(config, contents)

    # The operator edits the config and Keystone reads it. Keystone owns state.
    privileged = [] if os.geteuid() == 0 else ["sudo"]
    env_file.chmod(0o600)
    subprocess.run(
        [*privileged, "install", "-d", "-m", "0700", "-o", KEYSTONE_ID, "-g", KEYSTONE_ID, state],
        check=True,
    )
    subprocess.run([*privileged, "chgrp", env["KEYSTONE_CONFIG_GID"], config], check=True)
    subprocess.run([*privileged, "chmod", "0640", config], check=True)
    print("Set vision.base_url and vision.model in config.yaml, then run docker compose up -d --build.")


if __name__ == "__main__":
    main()
