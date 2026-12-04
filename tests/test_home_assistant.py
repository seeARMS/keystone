import runpy
from pathlib import Path

import pytest
import yaml

from keystone.config import load_config

APP_DIR = Path(__file__).resolve().parents[1] / "home-assistant" / "keystone"
app_environment = runpy.run_path(str(APP_DIR / "run.py"))["app_environment"]
CONSOLE_IP = "192.0.2.10"
FEATURE_ENV = {
    "speech_to_text": "KEYSTONE_STT_ENABLED",
    "license_plate_recognition": "KEYSTONE_LPR_ENABLED",
    "enhance_face": "KEYSTONE_ENHANCE_ENABLED",
    "face_recognition": "KEYSTONE_FACES_ENABLED",
    "ai_port": "KEYSTONE_AIPORT_ENABLED",
}
ENABLED_FEATURES = dict.fromkeys(FEATURE_ENV.values(), "true")
INGRESS_ENV = {
    "KEYSTONE_WEB_BIND_HOST": "172.30.32.1",
    "KEYSTONE_WEB_PORT": "8088",
    "KEYSTONE_WEB_ALLOWED_CLIENTS": "172.30.32.2",
}


@pytest.mark.parametrize("address", ["", "192.0.2.300", "192.0.2.10/24", "protect.example.com"])
def test_console_address_must_be_one_ipv4_address(address):
    with pytest.raises(ValueError, match="controller_ip"):
        app_environment({"controller_ip": address})


def test_vision_is_disabled_until_an_endpoint_is_configured():
    assert app_environment({"controller_ip": CONSOLE_IP, "vision_base_url": None}) == {
        **ENABLED_FEATURES,
        **INGRESS_ENV,
        "KEYSTONE_CONTROLLER_HOST": CONSOLE_IP,
        "KEYSTONE_VISION_PROVIDER": "disabled",
    }


def test_dashboard_is_served_through_ingress(monkeypatch):
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["host_network"] and manifest["ingress"]
    for name, value in app_environment({"controller_ip": CONSOLE_IP}).items():
        monkeypatch.setenv(name, value)
    web = load_config(use_env=True).web
    assert web.enabled and web.port == manifest["ingress_port"]
    assert (web.bind_host, web.allowed_clients) == ("172.30.32.1", ["172.30.32.2/32"])


@pytest.mark.parametrize(("option", "variable"), FEATURE_ENV.items())
def test_each_feature_defaults_on_and_can_be_disabled(option, variable):
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["schema"][option] == "bool"
    assert manifest["options"][option] is True

    options = {**manifest["options"], "controller_ip": CONSOLE_IP, option: False}
    env = app_environment(options)
    assert {key: env[key] for key in FEATURE_ENV.values()} == ENABLED_FEATURES | {variable: "false"}


@pytest.mark.parametrize(
    ("provider", "url", "model", "key"),
    [
        ("ollama", "http://192.0.2.20:11434", "", ""),
        ("openai-compatible", "http://192.0.2.20:1234/v1", "my-model", ""),
        ("openai", "", "gpt-4o", "example-key"),
        ("anthropic", "", "my-model", "example-key"),
        ("disabled", "http://192.0.2.20:11434", "my-model", "example-key"),
    ],
)
def test_options_map_to_aio_environment(provider, url, model, key):
    env = app_environment(
        {
            "controller_ip": CONSOLE_IP,
            "vision_provider": provider,
            "vision_base_url": url,
            "vision_model": model,
            "vision_api_key": key,
        }
    )
    expected = {
        **ENABLED_FEATURES,
        **INGRESS_ENV,
        "KEYSTONE_CONTROLLER_HOST": CONSOLE_IP,
        "KEYSTONE_VISION_PROVIDER": provider,
    }
    if provider != "disabled":
        if url:
            expected["KEYSTONE_VISION_BASE_URL"] = url
        if model:
            expected["KEYSTONE_VISION_MODEL"] = model
        if key:
            expected["KEYSTONE_VISION_API_KEY"] = key
    assert env == expected


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"vision_base_url": "gopher://192.0.2.20"}, "vision_base_url"),
        ({"vision_base_url": "https://user:example-key@192.0.2.20"}, "vision_base_url"),
        ({"vision_provider": "openai-compatible"}, "vision_base_url"),
        ({"vision_provider": "openai", "vision_api_key": "example-key"}, "vision_model"),
        ({"vision_provider": "anthropic", "vision_model": "my-model"}, "vision_api_key"),
    ],
)
def test_invalid_vision_options_report_the_field_without_secrets(options, error):
    with pytest.raises(ValueError, match=error) as caught:
        app_environment({"controller_ip": CONSOLE_IP, **options})
    assert "example-key" not in str(caught.value)
