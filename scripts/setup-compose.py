"""Prepare the local files used by docker-compose.yml on a Linux Docker host."""

import ipaddress
import os
import re
import secrets
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

REPO = Path(__file__).resolve().parents[1]


def create_private_file(path: Path, contents: str) -> None:
    # Publish a complete, owner-only file. An existing file always wins.
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as temp:
        temp.write(contents)
        temp.flush()
        try:
            os.link(temp.name, path)
        except FileExistsError:
            pass


def controller_address(env_file: Path) -> ipaddress.IPv4Address:
    if env_file.exists():
        # Reuse the value from an earlier setup if only config.yaml is missing.
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "KEYSTONE_CONTROLLER_IP":
                try:
                    return ipaddress.IPv4Address(value.strip().strip("'\""))
                except ValueError:
                    break  # A custom pg_hba allowlist can contain several IPs or CIDRs.
    try:
        return ipaddress.IPv4Address(input("UniFi Protect controller IPv4 address: ").strip())
    except ValueError as exc:
        raise SystemExit("Enter a single IPv4 address for LAN discovery.") from exc


def main() -> None:
    env_file = REPO / ".env"
    config = REPO / "config.yaml"
    state = REPO / "state"
    for path in (env_file, config, state):
        if path.is_symlink():
            raise SystemExit(f"Setup requires a regular local path for {path.name}.")
    if not env_file.exists() and (REPO / "pgdata").exists():
        raise SystemExit("Existing pgdata found. Restore its .env with the original database password.")

    if not env_file.exists():
        if config.exists():
            print("Use the controller.host address from your existing config.yaml.")
        controller = controller_address(env_file)
        create_private_file(
            env_file,
            f"KEYSTONE_CONTROLLER_IP={controller}\nKEYSTONE_PG_ADMIN_PASSWORD={secrets.token_hex(32)}\n",
        )
    if not config.exists():
        controller = controller_address(env_file)
        template = (REPO / "config.example.yaml").read_text(encoding="utf-8")
        contents, count = re.subn(
            r"(?m)^(controller:\n  host:) .+$", rf'\g<1> "{controller}"', template
        )
        if count != 1:
            raise SystemExit("Could not find controller.host in config.example.yaml.")
        create_private_file(config, contents)

    # The operator edits the config. Keystone (UID/GID 10001) reads it and owns state.
    privileged = [] if os.geteuid() == 0 else ["sudo"]
    env_file.chmod(0o600)
    subprocess.run(
        [*privileged, "install", "-d", "-m", "0700", "-o", "10001", "-g", "10001", state],
        check=True,
    )
    subprocess.run([*privileged, "chgrp", "10001", config], check=True)
    subprocess.run([*privileged, "chmod", "0640", config], check=True)
    print("Set vision.base_url and vision.model in config.yaml, then run docker compose up -d --build.")


if __name__ == "__main__":
    main()
