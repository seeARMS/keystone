"""Prepare the local files used by docker-compose.yml on a Linux Docker host."""

import ipaddress
import json
import os
import re
import secrets
import subprocess
from collections.abc import Mapping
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


def controller_address(env: Mapping[str, str]) -> ipaddress.IPv4Address:
    # Reuse the value from an earlier setup if only config.yaml is missing.
    try:
        return ipaddress.IPv4Address(env.get("KEYSTONE_CONTROLLER_IP", ""))
    except ValueError:
        pass  # Unset, or a custom pg_hba allowlist with several IPs or CIDRs.
    try:
        return ipaddress.IPv4Address(input("UniFi Protect controller IPv4 address: ").strip())
    except (EOFError, ValueError) as exc:
        raise SystemExit("Enter a single IPv4 address for LAN discovery.") from exc


def vision_server_url() -> str:
    url = os.environ.get("KEYSTONE_VISION_BASE_URL", os.environ.get("KEYSTONE_OLLAMA_URL"))
    if url is None:
        try:
            url = input(
                "Ollama or OpenAI-compatible URL for event descriptions, e.g. "
                "http://192.0.2.20:11434 (Enter to disable descriptions for now): "
            ).strip()
        except EOFError:
            url = ""
    if url and not url.startswith(("http://", "https://")):
        raise SystemExit("The vision server URL must start with http:// or https://.")
    return url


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
            f"KEYSTONE_CONTROLLER_IP={controller_address(os.environ)}\n"
            f"KEYSTONE_PG_ADMIN_PASSWORD={secrets.token_hex(32)}\n"
            f"KEYSTONE_CONFIG_GID={os.getgid() or KEYSTONE_ID}\n",
        )
    env_text = env_file.read_text(encoding="utf-8")
    env = parse_env(env_text)
    if "KEYSTONE_CONFIG_GID" not in env:
        # Migrate .env files from before Compose used the operator's group to read config.yaml.
        env["KEYSTONE_CONFIG_GID"] = str(os.getgid() or KEYSTONE_ID)
        separator = "" if env_text.endswith("\n") else "\n"
        with env_file.open("a", encoding="utf-8") as f:
            f.write(f"{separator}KEYSTONE_CONFIG_GID={env['KEYSTONE_CONFIG_GID']}\n")
    vision_url = None
    if not config.exists():
        template = (REPO / "config.example.yaml").read_text(encoding="utf-8")
        contents, count = re.subn(
            r"(?m)^(controller:\n  host:) .+$", rf'\g<1> "{controller_address(env)}"', template
        )
        if count != 1:
            raise SystemExit("Could not find controller.host in config.example.yaml.")
        vision_url = vision_server_url()
        if vision_url:
            field = "base_url"
            # JSON quoting plus YAML's escapes for non-ASCII characters, without a PyYAML dependency.
            value = json.dumps(vision_url, ensure_ascii=False)
            value = value.encode("ascii", "backslashreplace").decode("ascii")
            value = value.replace("\x7f", r"\x7f")
        else:
            field, value = "provider", "disabled"
        contents, count = re.subn(
            rf"(?m)^(vision:\n(?:  .*\n)*?  {field}:) .+$",
            lambda match: f"{match[1]} {value}",
            contents,
        )
        if count != 1:
            raise SystemExit(f"Could not find vision.{field} in config.example.yaml.")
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
    if vision_url == "":
        print(
            "Event descriptions are disabled. "
            "Find Anything and detections work without a vision server."
        )
        print(
            "To enable descriptions later, set vision.provider, vision.base_url, "
            "and vision.model in config.yaml."
        )
    elif vision_url:
        print(
            "Confirm vision.model in config.yaml. "
            "For an OpenAI-compatible server, set vision.provider to openai-compatible."
        )
    print("Run docker compose up -d to start Keystone.")


if __name__ == "__main__":
    main()
