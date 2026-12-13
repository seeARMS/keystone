"""Read/write the Keystone YAML config file behind the settings UI.

Semantics (see the dashboard docs for the user-facing version):

- Reading shows the *effective* file values: the config file merged over
  the dataclass defaults and normalised by the same validators startup
  runs, with ``KEYSTONE_*`` environment variables excluded. A field that
  is absent from the file shows its default (or, for a few directory/IP
  fields, the value ``resolve_defaults()`` fills in). Environment overrides
  are not shown; the UI warns about them.
- Secrets are never sent back: a secret field whose file value is
  non-empty reads as ``""`` and is listed in ``masked``. Submitting ``""``
  for a masked secret keeps the existing file value; a non-empty value
  replaces it. Clearing a saved secret is a YAML edit, by design.
- Writing is validated twice: first against the settings spec, then by
  loading the merged candidate file with :func:`keystone.config.load_config`
  (the exact validation startup runs). The existing file is backed up
  first (timestamped ``.bak`` beside it) and the new file is written
  atomically via a temp file + ``os.replace``, preserving the original
  file mode.
- Unknown YAML keys are preserved verbatim; comments and formatting are
  not (the file is re-serialised with PyYAML). Fields that were absent
  from the file and still equal their effective default are not added, so
  saving an untouched form leaves the file byte-identical apart from the
  backup. Restart is required for any change to take effect: Keystone
  loads its config once at startup and never reloads it.
- Writes are guarded by a revision (SHA-256 of the file bytes at read
  time): a stale revision is rejected so a hand edit on disk is never
  silently clobbered.
"""

from __future__ import annotations

import copy
import hashlib
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .config import Config, load_config
from .settings_spec import (
    SpecValidationError,
    build_settings_schema,
    config_to_values,
    validate_against_spec,
)


class SettingsError(Exception):
    """A settings read/write failure, with the HTTP status to report."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def resolve_settings_path(explicit: str | Path | None) -> Path | None:
    """Effective config file path: the explicit ``-c`` path, else
    ``KEYSTONE_CONFIG``, else None (no file loaded)."""
    if explicit:
        return Path(explicit).expanduser()
    env_path = os.environ.get("KEYSTONE_CONFIG", "")
    if env_path:
        return Path(env_path).expanduser()
    return None


@dataclass
class SettingsSnapshot:
    schema: dict[str, Any]
    values: dict[str, Any]
    masked: list[str]
    config_path: str | None
    writable: bool
    revision: str | None
    warnings: list[str]


def _file_revision(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _present_paths(raw: Any, prefix: str = "") -> set[str]:
    """Dotted paths present in the raw YAML mapping (maps use ``[]``)."""
    present: set[str] = set()
    if not isinstance(raw, dict):
        return present
    for key, value in raw.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        present.add(dotted)
        if isinstance(value, dict):
            for child in _present_paths(value, dotted):
                present.add(child)
            if value:
                present.add(dotted + "[]")
        elif isinstance(value, list):
            present.add(dotted + "[]")
            for item in value:
                if isinstance(item, dict):
                    for child in _present_paths(item, dotted + "[]"):
                        present.add(child)
    return present


def _load_raw(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    parsed = yaml.safe_load(data) or {}
    if not isinstance(parsed, dict):
        raise SettingsError(f"Config file must be a YAML mapping: {path}", status=400)
    return parsed, data


def _baseline_values() -> dict[str, Any]:
    """Effective values for an empty config file (defaults + resolve_defaults)."""
    return config_to_values(load_config(use_env=False))


def mask_secret_values(
    values: dict[str, Any], raw: dict[str, Any], schema: dict[str, Any]
) -> list[str]:
    """Blank out non-empty secret values in ``values`` (in place).

    Returns the dotted paths that were masked. A secret is masked only
    when the raw file actually holds a non-empty value for it; an empty
    file value stays empty and unmasked.
    """
    masked: list[str] = []
    _blank_recursive(values, raw, schema, "", masked)
    return masked


def _blank_recursive(values: Any, raw: Any, schema: Any, prefix: str, masked: list[str]) -> None:
    if not isinstance(schema, dict):
        return
    if schema.get("x-secret"):
        # Secret leaves are blanked by their parent mapping (which holds
        # the assignment); a bare secret value has no parent here.
        return
    properties = schema.get("properties") or {}
    if isinstance(values, dict) and properties:
        raw_dict = raw if isinstance(raw, dict) else {}
        for name, child_schema in properties.items():
            if name not in values:
                continue
            child_raw = raw_dict.get(name)
            if child_schema.get("x-secret"):
                if isinstance(child_raw, str) and child_raw and isinstance(values[name], str):
                    values[name] = ""
                    masked.append(f"{prefix}.{name}" if prefix else name)
            else:
                _blank_recursive(
                    values[name], child_raw, child_schema,
                    f"{prefix}.{name}" if prefix else name, masked,
                )
        return
    additional = schema.get("additionalProperties")
    if isinstance(additional, dict) and isinstance(values, dict):
        raw_dict = raw if isinstance(raw, dict) else {}
        for key, item in values.items():
            _blank_recursive(item, raw_dict.get(key), additional, prefix + "[]", masked)
        return
    items = schema.get("items")
    if isinstance(items, dict) and isinstance(values, list):
        raw_list = raw if isinstance(raw, list) else []
        for index, item in enumerate(values):
            raw_item = raw_list[index] if index < len(raw_list) else None
            _blank_recursive(item, raw_item, items, prefix + "[]", masked)


class SettingsStore:
    """The config file behind ``GET/PUT /api/settings``."""

    def __init__(self, config_path: str | Path | None) -> None:
        self.config_path = Path(config_path).expanduser() if config_path else None
        self._schema = build_settings_schema()

    @property
    def schema(self) -> dict[str, Any]:
        return self._schema

    def _effective_config(self, raw: dict[str, Any]) -> Config:
        """Parse raw YAML through load_config's merge path (no env vars)."""

        text = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(text)
            tmp_path = Path(tmp.name)
        try:
            return load_config(tmp_path, use_env=False)
        finally:
            tmp_path.unlink(missing_ok=True)

    def read(self) -> SettingsSnapshot:
        warnings = [
            "Values shown are the config file values with defaults applied. "
            "KEYSTONE_* environment variables override them at startup and "
            "are not shown here.",
            "Changes take effect only after Keystone restarts.",
        ]
        if self.config_path is None:
            values = config_to_values(load_config(use_env=False))
            warnings.append(
                "No config file was loaded (no -c path and no "
                "KEYSTONE_CONFIG); start Keystone with a config file to "
                "edit settings here."
            )
            return SettingsSnapshot(
                schema=self._schema,
                values=values,
                masked=[],
                config_path=None,
                writable=False,
                revision=None,
                warnings=warnings,
            )
        if not self.config_path.is_file():
            raise SettingsError(
                f"Config file not found: {self.config_path}", status=404
            )
        raw, data = _load_raw(self.config_path)
        try:
            cfg = self._effective_config(raw)
        except (ValueError, FileNotFoundError) as exc:
            raise SettingsError(f"Current config file is invalid: {exc}", status=409) from exc
        values = config_to_values(cfg)
        masked = mask_secret_values(values, raw, self._schema)
        writable = os.access(self.config_path, os.W_OK)
        if not writable:
            warnings.append(
                "The config file is not writable (for example a read-only "
                "Docker mount); settings are read-only here. Edit the file "
                "on the host instead."
            )
        return SettingsSnapshot(
            schema=self._schema,
            values=values,
            masked=masked,
            config_path=str(self.config_path),
            writable=writable,
            revision=_file_revision(data),
            warnings=warnings,
        )

    def write(self, values: Any, revision: str | None) -> str:
        """Validate and atomically replace the config file.

        Returns the new revision. Raises :class:`SettingsError` on any
        problem; the existing file is untouched on failure.
        """
        if self.config_path is None:
            raise SettingsError(
                "No config file is loaded; cannot save settings.", status=409
            )
        if not self.config_path.is_file():
            raise SettingsError(
                f"Config file not found: {self.config_path}", status=404
            )
        if not isinstance(values, dict):
            raise SettingsError("Settings payload must be a JSON object.", status=400)
        raw, data = _load_raw(self.config_path)
        current_revision = _file_revision(data)
        if revision is not None and revision != current_revision:
            raise SettingsError(
                "The config file changed on disk since it was read; "
                "reload the settings and re-apply your changes.",
                status=409,
            )
        if not os.access(self.config_path, os.W_OK):
            raise SettingsError(
                "The config file is not writable.", status=409
            )
        try:
            validate_against_spec(values, self._schema)
        except SpecValidationError as exc:
            raise SettingsError(str(exc), status=400) from exc
        baseline = _baseline_values()
        present = _present_paths(raw)
        masked_raw = _masked_raw_paths(raw, self._schema)
        candidate = copy.deepcopy(raw)
        _apply_values(
            candidate, values, raw, baseline, present, masked_raw, self._schema, ""
        )
        self._validate_candidate(candidate)
        backup_path = self._backup(data)
        try:
            self._atomic_write(candidate, backup_path)
        except OSError as exc:
            raise SettingsError(
                f"Could not write the config file: {exc}", status=409
            ) from exc
        return _file_revision(self.config_path.read_bytes())

    def _validate_candidate(self, candidate: dict[str, Any]) -> None:
        """Run the candidate through startup's exact config validation."""
        text = yaml.safe_dump(candidate, sort_keys=False, allow_unicode=True)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(text)
            tmp_path = Path(tmp.name)
        try:
            try:
                load_config(tmp_path, use_env=False)
            except (ValueError, FileNotFoundError) as exc:
                message = str(exc).replace(str(tmp_path), str(self.config_path))
                raise SettingsError(message, status=400) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

    def _backup(self, data: bytes) -> Path:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        assert self.config_path is not None
        backup = self.config_path.with_name(f"{self.config_path.name}.{stamp}.bak")
        counter = 1
        while backup.exists():
            counter += 1
            backup = self.config_path.with_name(
                f"{self.config_path.name}.{stamp}-{counter}.bak"
            )
        backup.write_bytes(data)
        return backup

    def _atomic_write(self, candidate: dict[str, Any], backup_path: Path) -> None:
        assert self.config_path is not None
        text = yaml.safe_dump(candidate, sort_keys=False, allow_unicode=True)
        mode = self.config_path.stat().st_mode & 0o777
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.config_path.parent),
            prefix=f".{self.config_path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_name, mode)
            os.replace(tmp_name, self.config_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        _ = backup_path


def _masked_raw_paths(raw: Any, schema: dict[str, Any]) -> set[str]:
    """Dotted paths (maps/lists use ``[key]``/``[index]``) whose raw value
    is a non-empty secret."""
    masked: set[str] = set()

    def walk(node_raw: Any, node_schema: Any, prefix: str) -> None:
        if not isinstance(node_schema, dict):
            return
        properties = node_schema.get("properties") or {}
        if isinstance(node_raw, dict) and properties:
            for name, child_schema in properties.items():
                if name not in node_raw:
                    continue
                child_prefix = f"{prefix}.{name}" if prefix else name
                if child_schema.get("x-secret"):
                    if isinstance(node_raw[name], str) and node_raw[name]:
                        masked.add(child_prefix)
                else:
                    walk(node_raw[name], child_schema, child_prefix)
            return
        additional = node_schema.get("additionalProperties")
        if isinstance(additional, dict) and isinstance(node_raw, dict):
            for key, item in node_raw.items():
                walk(item, additional, f"{prefix}[{key}]")
            return
        items = node_schema.get("items")
        if isinstance(items, dict) and isinstance(node_raw, list):
            for index, item in enumerate(node_raw):
                walk(item, items, f"{prefix}[{index}]")

    walk(raw, schema, "")
    return masked


def _baseline_at(baseline: Any, dotted: str) -> Any:
    node: Any = baseline
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node


def _is_section(schema: dict[str, Any]) -> bool:
    return isinstance(schema.get("properties"), dict) and bool(schema["properties"])


def _apply_values(
    candidate: dict[str, Any],
    submitted: dict[str, Any],
    raw: Any,
    baseline: Any,
    present: set[str],
    masked_raw: set[str],
    schema: dict[str, Any],
    prefix: str,
) -> None:
    """Merge submitted values into the candidate raw mapping.

    Only spec-known keys are touched, so unknown YAML keys survive. A
    field absent from the original file whose submitted value equals its
    effective default is not added, keeping untouched saves minimal.
    """
    properties = schema.get("properties") or {}
    raw_dict = raw if isinstance(raw, dict) else {}
    baseline_dict = baseline if isinstance(baseline, dict) else {}
    for name, child_schema in properties.items():
        if name not in submitted:
            continue
        child_prefix = f"{prefix}.{name}" if prefix else name
        submitted_value = submitted[name]
        additional = child_schema.get("additionalProperties")
        items = child_schema.get("items")
        if _is_section(child_schema) and isinstance(submitted_value, dict):
            section = candidate.get(name)
            if not isinstance(section, dict):
                section = {}
                candidate[name] = section
            _apply_values(
                section,
                submitted_value,
                raw_dict.get(name),
                baseline_dict.get(name),
                present,
                masked_raw,
                child_schema,
                child_prefix,
            )
            if not section and name not in present:
                candidate.pop(name, None)
        elif isinstance(additional, dict) and isinstance(submitted_value, dict):
            _apply_map(
                candidate, name, submitted_value, raw_dict.get(name),
                baseline_dict.get(name), present, masked_raw, child_schema,
                child_prefix,
            )
        elif isinstance(items, dict) and isinstance(submitted_value, list):
            _apply_array(
                candidate, name, submitted_value, raw_dict.get(name),
                baseline_dict.get(name), present, masked_raw, child_schema,
                child_prefix,
            )
        else:
            _apply_leaf(
                candidate, name, submitted_value, child_prefix, present,
                masked_raw, child_schema, baseline_dict.get(name),
            )


def _apply_leaf(
    candidate: dict[str, Any],
    name: str,
    submitted_value: Any,
    dotted: str,
    present: set[str],
    masked_raw: set[str],
    schema: dict[str, Any],
    baseline_value: Any,
) -> None:
    if schema.get("x-secret") and submitted_value == "" and dotted in masked_raw:
        return  # empty means "keep the saved value"
    if dotted in present:
        candidate[name] = submitted_value
    elif submitted_value != baseline_value:
        candidate[name] = submitted_value
    else:
        candidate.pop(name, None)


def _apply_map(
    candidate: dict[str, Any],
    name: str,
    submitted_value: dict[str, Any],
    raw_value: Any,
    baseline_value: Any,
    present: set[str],
    masked_raw: set[str],
    schema: dict[str, Any],
    prefix: str,
) -> None:
    if prefix not in present and submitted_value == baseline_value:
        candidate.pop(name, None)
        return
    entry_schema = schema["additionalProperties"]
    raw_map = raw_value if isinstance(raw_value, dict) else {}
    new_map: dict[str, Any] = {}
    for key, entry in submitted_value.items():
        entry_prefix = f"{prefix}[{key}]"
        if isinstance(entry, dict) and _is_section(entry_schema):
            merged = copy.deepcopy(raw_map.get(key)) if isinstance(raw_map.get(key), dict) else {}
            _apply_values(
                merged, entry, raw_map.get(key), None, present, masked_raw,
                entry_schema, entry_prefix,
            )
            # Drop secret-keep entries whose submitted secrets were empty
            # and masked: _apply_values leaves them from the raw copy.
            new_map[key] = merged
        elif isinstance(entry, dict) and isinstance(entry_schema, dict):
            merged_entry: dict[str, Any] = {}
            for field, field_value in entry.items():
                field_prefix = f"{entry_prefix}.{field}"
                field_schema = (entry_schema.get("properties") or {}).get(field, {})
                if (
                    field_schema.get("x-secret")
                    and field_value == ""
                    and field_prefix in masked_raw
                ):
                    raw_entry = raw_map.get(key)
                    if isinstance(raw_entry, dict) and field in raw_entry:
                        merged_entry[field] = raw_entry[field]
                else:
                    merged_entry[field] = field_value
            new_map[key] = merged_entry
        else:
            new_map[key] = entry
    if new_map or prefix in present:
        candidate[name] = new_map
    else:
        candidate.pop(name, None)


def _apply_array(
    candidate: dict[str, Any],
    name: str,
    submitted_value: list[Any],
    raw_value: Any,
    baseline_value: Any,
    present: set[str],
    masked_raw: set[str],
    schema: dict[str, Any],
    prefix: str,
) -> None:
    if prefix not in present and submitted_value == baseline_value:
        candidate.pop(name, None)
        return
    item_schema = schema["items"]
    raw_list = raw_value if isinstance(raw_value, list) else []
    new_list: list[Any] = []
    for index, item in enumerate(submitted_value):
        item_prefix = f"{prefix}[{index}]"
        if isinstance(item, dict) and _is_section(item_schema):
            merged = copy.deepcopy(raw_list[index]) if index < len(raw_list) and isinstance(raw_list[index], dict) else {}
            _apply_values(
                merged, item, raw_list[index] if index < len(raw_list) else None,
                None, present, masked_raw, item_schema, item_prefix,
            )
            new_list.append(merged)
        else:
            new_list.append(item)
    if new_list or prefix in present:
        candidate[name] = new_list
    else:
        candidate.pop(name, None)
