"""Tests for the dashboard settings UI: spec, store and /api/settings.

The settings UI renders forms dynamically from the JSON Schema in
``keystone.settings_spec``. These tests cover what Python owns: the spec
covers the config dataclasses exactly (drift), spec validation, secret
masking, safe read/write round-trips (backup, atomic write, unknown-key
preservation, stale-revision rejection), and the HTTP endpoints. What the
browser renders from the spec lives in ``web/src/lib/settings.test.ts``
and the bundle smoke test in ``test_web_ui.py``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer

from keystone.config import Config, load_config
from keystone.settings_spec import (
    _KNOWN_FUTURE_PATHS,
    _OVERLAY,
    SpecValidationError,
    build_settings_schema,
    check_overlay_drift,
    config_to_values,
    secret_paths,
    validate_against_spec,
)
from keystone.settings_store import SettingsError, SettingsStore
from keystone.web_ui import create_status_app


def _schema_at(schema: dict[str, Any], dotted: str) -> dict[str, Any]:
    node: dict[str, Any] = schema
    for part in dotted.split("."):
        if part.endswith("[]"):
            part = part[:-2]
            node = node["items"] if "items" in node else node["additionalProperties"]
        node = node["properties"][part]
    return node


def _write_config(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Spec drift + shape
# ---------------------------------------------------------------------------


def test_spec_drift_is_clean() -> None:
    assert check_overlay_drift() == []


def test_future_overlay_entries_are_all_declared() -> None:
    assert _KNOWN_FUTURE_PATHS <= set(_OVERLAY)
    # After the rebase onto the split-provider / per-camera tracks the
    # future fields exist, so the generated schema must claim them; they
    # appear with no spec change.
    schema = build_settings_schema()
    vision = schema["properties"]["vision"]["properties"]
    assert "saved_configs" in vision
    assert "camera_overrides" in vision
    assert "summary_provider" in vision


def test_spec_shape_and_secret_flags() -> None:
    schema = build_settings_schema()
    assert schema["$schema"].endswith("draft-07/schema#")
    assert schema["additionalProperties"] is False
    provider = _schema_at(schema, "vision.provider")
    assert provider["enum"] == [
        "ollama",
        "openai",
        "openai-compatible",
        "anthropic",
        "openvino",
        "disabled",
    ]
    assert _schema_at(schema, "vision.api_key")["x-secret"] is True
    assert _schema_at(schema, "vision.api_key")["x-secret-ref"] is True
    assert _schema_at(schema, "vision.extra_body")["x-widget"] == "json"
    assert _schema_at(schema, "device.password")["x-secret"] is True
    assert "controller.api_key" in secret_paths(schema)
    # Every section renders as an object with no additional properties.
    for name, node in schema["properties"].items():
        if isinstance(node, dict) and "properties" in node:
            assert node["additionalProperties"] is False, name


def test_spec_enums_match_canonical_validation_constants() -> None:
    from keystone.aiport_package import PACKAGE_MODELS
    from keystone.embedder import CLIP_MODEL_SOURCES, CLIP_QUANTIZATIONS
    from keystone.enhancer import ENHANCE_BACKENDS
    from keystone.face import DETECTOR_MODELS, RECOGNIZER_MODELS
    from keystone.lpr import PLATE_DETECTORS, PLATE_FORMATS, PLATE_OCR_MODELS
    from keystone.ort_runtime import (
        ACCEL_PROVIDERS,
        COREML_COMPUTE_UNITS,
        COREML_MODEL_FORMATS,
        FFMPEG_HWACCEL_MODES,
        MIGRAPHX_PRECISIONS,
        OPENVINO_PRECISIONS,
    )
    from keystone.vlm import (
        SUBJECT_TYPES,
        VISION_FRAME_LAYOUTS,
        VISION_MULTIMODAL_CONTENT_ORDERS,
        VISION_STRUCTURED_OUTPUTS,
    )

    schema = build_settings_schema()
    checks = [
        ("vision.frame_layout", list(VISION_FRAME_LAYOUTS)),
        ("vision.multimodal_content_order", list(VISION_MULTIMODAL_CONTENT_ORDERS)),
        ("vision.structured_output", list(VISION_STRUCTURED_OUTPUTS)),
        ("embeddings.model", sorted(CLIP_MODEL_SOURCES)),
        ("embeddings.quantization", sorted(CLIP_QUANTIZATIONS)),
        ("faces.detector", sorted(DETECTOR_MODELS)),
        ("faces.recognizer", sorted(RECOGNIZER_MODELS)),
        ("enhance.backend", list(ENHANCE_BACKENDS)),
        ("lpr.detector", sorted(PLATE_DETECTORS)),
        ("lpr.ocr_model", sorted(PLATE_OCR_MODELS)),
        ("aiport.package_quantization", sorted(PACKAGE_MODELS)),
        ("acceleration.provider", list(ACCEL_PROVIDERS)),
        ("acceleration.openvino_precision", list(OPENVINO_PRECISIONS)),
        ("acceleration.coreml_compute_units", list(COREML_COMPUTE_UNITS)),
        ("acceleration.coreml_model_format", list(COREML_MODEL_FORMATS)),
        ("acceleration.migraphx_precision", list(MIGRAPHX_PRECISIONS)),
        ("acceleration.ffmpeg_hwaccel", list(FFMPEG_HWACCEL_MODES)),
    ]
    for dotted, expected in checks:
        node = _schema_at(schema, dotted)
        assert sorted(node["enum"]) == sorted(expected), dotted
    assert sorted(_schema_at(schema, "vision.caption_object_types")["items"]["enum"]) == sorted(
        SUBJECT_TYPES
    )
    assert sorted(_schema_at(schema, "lpr.plate_formats")["items"]["enum"]) == sorted(
        PLATE_FORMATS
    )


def test_spec_validates_defaults_and_rejects_bad_values() -> None:
    schema = build_settings_schema()
    values = config_to_values(load_config(use_env=False))
    validate_against_spec(values, schema)

    bad = config_to_values(load_config(use_env=False))
    bad["vision"]["provider"] = "not-a-provider"
    with pytest.raises(SpecValidationError, match="vision.provider"):
        validate_against_spec(bad, schema)

    bad = config_to_values(load_config(use_env=False))
    bad["lpr"]["threads"] = 99
    with pytest.raises(SpecValidationError, match="lpr.threads"):
        validate_against_spec(bad, schema)

    bad = config_to_values(load_config(use_env=False))
    bad["vision"]["bogus_field"] = 1
    with pytest.raises(SpecValidationError, match="bogus_field"):
        validate_against_spec(bad, schema)

    bad = config_to_values(load_config(use_env=False))
    bad["vision"]["api_key"] = "$BAD-REF"
    with pytest.raises(SpecValidationError, match="vision.api_key"):
        validate_against_spec(bad, schema)
    good = config_to_values(load_config(use_env=False))
    good["vision"]["api_key"] = "${MY_VISION_KEY}"
    validate_against_spec(good, schema)


def test_spec_nullable_pep604_params_allow_null_and_keep_types() -> None:
    # Regression: the Track A param fields are declared ``X | None``
    # (PEP 604), not ``Optional[X]``. The spec must recognise both union
    # spellings, or every saved config / override with an unset param
    # fails validation as "must be of type string (got NoneType)".
    import typing

    from keystone.settings_spec import _is_nullable, _strip_none

    assert _is_nullable(bool | None) is True
    assert _is_nullable(int | None) is True
    assert _is_nullable(float | None) is True
    assert _is_nullable(typing.Optional[bool]) is True  # noqa: UP045 - old spelling under test
    assert _is_nullable(bool) is False
    assert _strip_none(bool | None) is bool
    assert _strip_none(int | None) is int
    assert _strip_none(float | None) is float
    assert _strip_none(typing.Optional[int]) is int  # noqa: UP045 - old spelling under test
    assert _strip_none(int) is int

    schema = build_settings_schema()
    expected = {
        "reasoning_first": ["boolean", "null"],
        "reasoning_max_tokens": ["integer", "null"],
        "max_tokens": ["integer", "null"],
        "timeout_seconds": ["number", "null"],
    }
    vision_props = schema["properties"]["vision"]["properties"]
    collections = {
        "vision.saved_configs": vision_props["saved_configs"]["items"]["properties"],
        "vision.camera_overrides": vision_props["camera_overrides"][
            "additionalProperties"
        ]["properties"],
    }
    for collection, props in collections.items():
        for name, types in expected.items():
            assert props[name]["type"] == types, f"{collection}.{name}"

    # Unset (None) params validate; concrete values validate; wrong
    # types are still rejected.
    values = config_to_values(load_config(use_env=False))
    values["vision"]["saved_configs"] = [
        {
            "id": "local-fast",
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "model": "qwen3-vl-2b",
            "api_key": "",
            "extra_body": {},
            "reasoning_first": None,
            "reasoning_max_tokens": None,
            "max_tokens": None,
            "timeout_seconds": None,
        }
    ]
    values["vision"]["camera_overrides"] = {
        "cam-01": {
            "config": "local-fast",
            "extra_body": {},
            "reasoning_first": None,
            "reasoning_max_tokens": None,
            "max_tokens": None,
            "timeout_seconds": None,
        }
    }
    validate_against_spec(values, schema)

    values["vision"]["saved_configs"][0]["reasoning_first"] = True
    values["vision"]["saved_configs"][0]["reasoning_max_tokens"] = 1024
    values["vision"]["saved_configs"][0]["max_tokens"] = 100
    values["vision"]["saved_configs"][0]["timeout_seconds"] = 30.5
    values["vision"]["camera_overrides"]["cam-01"]["reasoning_first"] = False
    validate_against_spec(values, schema)

    bad = config_to_values(load_config(use_env=False))
    bad["vision"]["saved_configs"] = [dict(values["vision"]["saved_configs"][0])]
    bad["vision"]["saved_configs"][0]["reasoning_first"] = "yes"
    with pytest.raises(SpecValidationError, match="reasoning_first"):
        validate_against_spec(bad, schema)

    bad = config_to_values(load_config(use_env=False))
    bad["vision"]["camera_overrides"] = {
        "cam-01": dict(values["vision"]["camera_overrides"]["cam-01"])
    }
    bad["vision"]["camera_overrides"]["cam-01"]["max_tokens"] = "220"
    with pytest.raises(SpecValidationError, match="max_tokens"):
        validate_against_spec(bad, schema)


def test_absent_settings_mean_todays_behaviour() -> None:
    # A file with no vision section at all loads with exactly the
    # dataclass defaults -- the UI never invents settings.
    cfg = load_config(use_env=False)
    defaults = Config()
    assert cfg.vision.provider == defaults.vision.provider
    assert cfg.vision.model == defaults.vision.model
    assert cfg.vision.max_tokens == defaults.vision.max_tokens
    assert cfg.web.port == 8088


# ---------------------------------------------------------------------------
# Store: read / mask / write
# ---------------------------------------------------------------------------

_SAMPLE_CONFIG = """\
# Operator comment: this line is intentionally lost on save (see docs).
controller:
  host: 192.168.1.50
  api_key: file-secret-value
vision:
  provider: ollama
  model: qwen3.5:9b
  max_tokens: 220
unknown_top_level: keep-me
vision_extra_unknown: also-kept
"""


def _sample_store(tmp_path: Path) -> tuple[SettingsStore, Path]:
    path = _write_config(tmp_path / "config.yaml", _SAMPLE_CONFIG)
    return SettingsStore(path), path


def test_read_masks_secrets_and_reports_revision(tmp_path: Path) -> None:
    store, path = _sample_store(tmp_path)
    snap = store.read()
    assert snap.config_path == str(path)
    assert snap.writable is True
    assert snap.revision is not None and snap.revision.startswith("sha256:")
    assert snap.values["controller"]["host"] == "192.168.1.50"
    assert snap.values["controller"]["api_key"] == ""
    assert "controller.api_key" in snap.masked
    assert any("restart" in w.lower() for w in snap.warnings)
    # Effective values fill in defaults for fields absent from the file.
    assert snap.values["vision"]["provider"] == "ollama"
    assert snap.values["web"]["port"] == 8088


def test_write_round_trip_preserves_secrets_and_unknown_keys(tmp_path: Path) -> None:
    store, path = _sample_store(tmp_path)
    snap = store.read()
    values = snap.values
    values["vision"]["max_tokens"] = 512
    values["controller"]["api_key"] = ""  # keep the saved secret
    new_revision = store.write(values, snap.revision)
    assert new_revision != snap.revision

    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert parsed["vision"]["max_tokens"] == 512
    assert parsed["controller"]["api_key"] == "file-secret-value"
    assert parsed["unknown_top_level"] == "keep-me"
    assert parsed["vision_extra_unknown"] == "also-kept"
    # A backup of the original bytes sits beside the file.
    backups = sorted(path.parent.glob("config.yaml.*.bak"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == _SAMPLE_CONFIG
    # Re-reading shows the edit and still masks the secret.
    snap2 = store.read()
    assert snap2.values["vision"]["max_tokens"] == 512
    assert snap2.values["controller"]["api_key"] == ""
    assert snap2.revision == new_revision


_TRACK_A_CONFIG = """\
controller:
  host: 192.168.1.50
vision:
  provider: ollama
  model: qwen3-vl-2b
  saved_configs:
    - id: local-fast
      provider: ollama
      base_url: http://127.0.0.1:11434
      model: qwen3-vl-2b
      reasoning_first: true
      reasoning_max_tokens: 1024
      max_tokens: 100
      timeout_seconds: 30.5
    - id: inherit-all
      provider: ollama
      base_url: http://127.0.0.1:11434
      model: qwen3-vl-2b
  camera_overrides:
    cam-01:
      config: local-fast
      reasoning_first:
      reasoning_max_tokens:
      max_tokens:
      timeout_seconds:
    cam-02:
      config: local-fast
      reasoning_first: false
      max_tokens: 100
"""


def test_saved_configs_and_overrides_store_round_trip(tmp_path: Path) -> None:
    # A config with saved configs + camera overrides -- including
    # omitted and explicitly-null params -- must pass spec validation,
    # survive a store write, and re-read identically.
    path = _write_config(tmp_path / "config.yaml", _TRACK_A_CONFIG)
    store = SettingsStore(path)
    snap = store.read()
    validate_against_spec(snap.values)

    saved = snap.values["vision"]["saved_configs"]
    assert saved[0]["id"] == "local-fast"
    assert saved[0]["reasoning_first"] is True
    assert saved[0]["reasoning_max_tokens"] == 1024
    assert saved[0]["max_tokens"] == 100
    assert saved[0]["timeout_seconds"] == 30.5
    assert saved[1]["id"] == "inherit-all"
    assert saved[1]["reasoning_first"] is None
    assert saved[1]["reasoning_max_tokens"] is None
    assert saved[1]["max_tokens"] is None
    assert saved[1]["timeout_seconds"] is None

    overrides = snap.values["vision"]["camera_overrides"]
    assert overrides["cam-01"]["config"] == "local-fast"
    assert overrides["cam-01"]["reasoning_first"] is None
    assert overrides["cam-01"]["reasoning_max_tokens"] is None
    assert overrides["cam-01"]["max_tokens"] is None
    assert overrides["cam-01"]["timeout_seconds"] is None
    assert overrides["cam-02"]["reasoning_first"] is False
    assert overrides["cam-02"]["max_tokens"] == 100
    assert overrides["cam-02"]["reasoning_max_tokens"] is None

    new_revision = store.write(snap.values, snap.revision)
    snap2 = store.read()
    assert snap2.revision == new_revision
    assert snap2.values["vision"]["saved_configs"] == saved
    assert snap2.values["vision"]["camera_overrides"] == overrides

    cfg = load_config(path, use_env=False)
    assert cfg.vision.saved_config("local-fast").reasoning_first is True
    assert cfg.vision.saved_config("inherit-all").reasoning_first is None
    assert cfg.vision.saved_config("inherit-all").max_tokens is None
    assert cfg.vision.override_for_camera("cam-01").max_tokens is None
    assert cfg.vision.override_for_camera("cam-02").max_tokens == 100
    assert cfg.vision.override_for_camera("cam-02").reasoning_first is False


def test_write_replaces_a_secret_when_given(tmp_path: Path) -> None:
    store, _path = _sample_store(tmp_path)
    snap = store.read()
    values = snap.values
    values["controller"]["api_key"] = "new-secret-value"
    store.write(values, snap.revision)
    parsed = yaml.safe_load(store.config_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    assert parsed["controller"]["api_key"] == "new-secret-value"


def test_untouched_save_leaves_minimal_file_unchanged(tmp_path: Path) -> None:
    path = _write_config(tmp_path / "config.yaml", "vision:\n  provider: ollama\n")
    store = SettingsStore(path)
    snap = store.read()
    store.write(snap.values, snap.revision)
    # Fields absent from the file and equal to their effective defaults
    # are not materialised: the file stays minimal.
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {"vision": {"provider": "ollama"}}


def test_write_validates_with_startup_validation_and_leaves_file_untouched(
    tmp_path: Path,
) -> None:
    store, path = _sample_store(tmp_path)
    snap = store.read()
    values = snap.values
    values["lpr"]["threads"] = 99  # spec range is 1..16; startup agrees
    with pytest.raises(SettingsError, match="lpr.threads"):
        store.write(values, snap.revision)
    assert path.read_text(encoding="utf-8") == _SAMPLE_CONFIG
    assert list(path.parent.glob("*.bak")) == []

    # A value the spec allows but startup rejects (cross-field rule) is
    # also refused and leaves the file untouched.
    values = store.read().values
    values["device"]["enabled"] = False
    values["aiport"]["enabled"] = False
    with pytest.raises(SettingsError, match="At least one of"):
        store.write(values, snap.revision)
    assert path.read_text(encoding="utf-8") == _SAMPLE_CONFIG


def test_write_rejects_stale_revision(tmp_path: Path) -> None:
    store, path = _sample_store(tmp_path)
    snap = store.read()
    path.write_text("vision:\n  provider: ollama\n", encoding="utf-8")
    with pytest.raises(SettingsError, match="changed on disk"):
        store.write(snap.values, snap.revision)


def test_read_write_with_unwritable_file(tmp_path: Path) -> None:
    store, path = _sample_store(tmp_path)
    os.chmod(path, 0o444)
    try:
        snap = store.read()
        assert snap.writable is False
        with pytest.raises(SettingsError, match="not writable"):
            store.write(snap.values, snap.revision)
    finally:
        os.chmod(path, 0o644)


def test_no_config_file_is_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEYSTONE_CONFIG", raising=False)
    store = SettingsStore(None)
    snap = store.read()
    assert snap.config_path is None
    assert snap.writable is False
    assert snap.revision is None
    assert snap.values["vision"]["provider"] == "ollama"
    with pytest.raises(SettingsError, match="No config file"):
        store.write(snap.values, None)


def test_missing_config_file_reports_404(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "does-not-exist.yaml")
    with pytest.raises(SettingsError) as exc_info:
        store.read()
    assert exc_info.value.status == 404


def test_cameras_shorthand_normalises_to_mapping_form(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path / "config.yaml",
        "cameras:\n  cam-01: just a hint\n  cam-02:\n    name: Porch\n",
    )
    store = SettingsStore(path)
    snap = store.read()
    assert snap.values["cameras"]["cam-01"] == {"name": "", "hint": "just a hint"}
    assert snap.values["cameras"]["cam-02"] == {"name": "Porch", "hint": ""}
    snap.values["cameras"]["cam-01"]["name"] = "Gate"
    store.write(snap.values, snap.revision)
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert parsed["cameras"]["cam-01"] == {"name": "Gate", "hint": "just a hint"}


def test_partial_payload_only_changes_submitted_fields(tmp_path: Path) -> None:
    store, path = _sample_store(tmp_path)
    snap = store.read()
    store.write({"vision": {"max_tokens": 333}}, snap.revision)
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert parsed["vision"]["max_tokens"] == 333
    assert parsed["vision"]["provider"] == "ollama"
    assert parsed["controller"]["api_key"] == "file-secret-value"


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_settings_api_get_put_round_trip(tmp_path: Path) -> None:
    store, path = _sample_store(tmp_path)
    app = create_status_app(
        lambda: {"app": "Keystone"},
        lambda: [],
        settings=store,
    )
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/api/settings")
        assert resp.status == 200
        payload = await resp.json()
        assert payload["restartRequired"] is True
        assert payload["writable"] is True
        assert payload["configPath"] == str(path)
        assert payload["values"]["controller"]["api_key"] == ""
        assert "controller.api_key" in payload["masked"]
        assert payload["schema"]["properties"]["vision"]["properties"]["provider"]["enum"]

        values = payload["values"]
        values["vision"]["max_tokens"] = 777
        resp = await client.put(
            "/api/settings", json={"values": values, "revision": payload["revision"]}
        )
        assert resp.status == 200
        saved = await resp.json()
        assert saved["values"]["vision"]["max_tokens"] == 777
        assert saved["values"]["controller"]["api_key"] == ""
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert parsed["vision"]["max_tokens"] == 777
        assert parsed["controller"]["api_key"] == "file-secret-value"

        # A bad value is a 400 with a named key, and the file is untouched.
        values["lpr"]["threads"] = 0
        resp = await client.put(
            "/api/settings", json={"values": values, "revision": saved["revision"]}
        )
        assert resp.status == 400
        error = await resp.json()
        assert "lpr.threads" in error["error"]
        assert yaml.safe_load(path.read_text(encoding="utf-8"))["vision"]["max_tokens"] == 777

        # Stale revision is a 409.
        resp = await client.put(
            "/api/settings", json={"values": values, "revision": "sha256:stale"}
        )
        assert resp.status == 409

        # Malformed JSON is a 400, not a crash.
        resp = await client.put("/api/settings", data="{not json")
        assert resp.status == 400


@pytest.mark.asyncio
async def test_settings_api_full_draft_put_with_saved_configs_and_overrides(
    tmp_path: Path,
) -> None:
    # A full-draft PUT using the server's own GET values -- including the
    # None params -- must return 200, not the 400 the PEP 604 defect
    # produced for every saved config / override with an unset param.
    path = _write_config(tmp_path / "config.yaml", _TRACK_A_CONFIG)
    store = SettingsStore(path)
    app = create_status_app(
        lambda: {"app": "Keystone"},
        lambda: [],
        settings=store,
    )
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/api/settings")
        assert resp.status == 200
        payload = await resp.json()
        resp = await client.put(
            "/api/settings",
            json={"values": payload["values"], "revision": payload["revision"]},
        )
        assert resp.status == 200, await resp.text()
        saved = await resp.json()
        assert (
            saved["values"]["vision"]["saved_configs"]
            == payload["values"]["vision"]["saved_configs"]
        )
        assert (
            saved["values"]["vision"]["camera_overrides"]
            == payload["values"]["vision"]["camera_overrides"]
        )


@pytest.mark.asyncio
async def test_settings_routes_absent_without_a_store() -> None:
    app = create_status_app(lambda: {"app": "Keystone"}, lambda: [])
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/api/settings")).status == 404
        assert (await client.put("/api/settings", json={})).status in (404, 405)


@pytest.mark.asyncio
async def test_settings_api_read_only_without_a_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEYSTONE_CONFIG", raising=False)
    app = create_status_app(
        lambda: {"app": "Keystone"}, lambda: [], settings=SettingsStore(None)
    )
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/api/settings")
        assert resp.status == 200
        payload = await resp.json()
        assert payload["writable"] is False
        assert payload["configPath"] is None
        resp = await client.put(
            "/api/settings", json={"values": payload["values"], "revision": None}
        )
        assert resp.status == 409
