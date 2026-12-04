"""Pass Supervisor options to the Keystone all-in-one entrypoint."""

import json
import os
from ipaddress import AddressValueError, IPv4Address
from pathlib import Path
from urllib.parse import urlsplit

OPTIONS_PATH = Path("/data/options.json")
FEATURE_ENV = {
    "speech_to_text": "KEYSTONE_STT_ENABLED",
    "license_plate_recognition": "KEYSTONE_LPR_ENABLED",
    "enhance_face": "KEYSTONE_ENHANCE_ENABLED",
    "face_recognition": "KEYSTONE_FACES_ENABLED",
    "ai_port": "KEYSTONE_AIPORT_ENABLED",
}
# Supervisor proxies Ingress from 172.30.32.2 to a host-network app at the
# hassio gateway address. Keep the dashboard off the LAN and match ingress_port.
INGRESS_ENV = {
    "KEYSTONE_WEB_BIND_HOST": "172.30.32.1",
    "KEYSTONE_WEB_PORT": "8088",
    "KEYSTONE_WEB_ALLOWED_CLIENTS": "172.30.32.2",
}


def app_environment(options: dict[str, str | bool | None]) -> dict[str, str]:
    def option(name: str) -> str:
        return str(options.get(name) or "").strip()

    try:
        address = IPv4Address(option("controller_ip"))
    except AddressValueError:
        raise ValueError("Set controller_ip to your Protect console's LAN IPv4 address.") from None

    env = {variable: str(options.get(name, True)).lower() for name, variable in FEATURE_ENV.items()}
    env |= INGRESS_ENV
    env["KEYSTONE_CONTROLLER_HOST"] = str(address)
    provider = option("vision_provider") or "ollama"
    url = option("vision_base_url")
    model = option("vision_model")
    api_key = option("vision_api_key")
    if provider == "disabled" or (provider == "ollama" and not url):
        env["KEYSTONE_VISION_PROVIDER"] = "disabled"
        return env

    if provider not in {"ollama", "openai-compatible", "openai", "anthropic"}:
        raise ValueError("Select a supported vision_provider.")
    if provider == "openai-compatible" and not url:
        raise ValueError("Set vision_base_url for the OpenAI-compatible endpoint.")
    if url:
        try:
            parsed = urlsplit(url)
            valid = (
                parsed.scheme in {"http", "https"}
                and parsed.hostname
                and parsed.username is None
                and not any(char.isspace() for char in url)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Set vision_base_url to an HTTP(S) URL without credentials.")
    if provider != "ollama" and not model:
        raise ValueError("Set vision_model to the model ID served by the vision provider.")
    if provider in {"openai", "anthropic"} and not api_key:
        raise ValueError("Set vision_api_key for the hosted vision provider.")

    env["KEYSTONE_VISION_PROVIDER"] = provider
    for key, value in (("BASE_URL", url), ("MODEL", model), ("API_KEY", api_key)):
        if value:
            env[f"KEYSTONE_VISION_{key}"] = value
    return env


def main() -> None:
    try:
        options = json.loads(OPTIONS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit("Could not read Supervisor app options from /data/options.json.") from None
    try:
        env = app_environment(options)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    os.execvpe("tini", ["tini", "--", "/app/docker/aio-entrypoint.sh"], os.environ | env)


if __name__ == "__main__":
    main()
