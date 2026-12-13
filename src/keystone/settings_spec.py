"""Machine-readable settings spec for the dashboard settings UI.

The spec is a JSON Schema (draft-07) derived from the ``Config`` dataclasses
in :mod:`keystone.config`, plus a curated overlay (``_OVERLAY``) carrying the
human-facing metadata the dataclasses do not: titles, descriptions, enums,
ranges, secret flags and widget hints. The dashboard renders its forms
dynamically from this spec (via ``GET /api/settings``), so a new config field
appears in the UI once it has an overlay entry -- no UI code change is needed.
Adding a field: (1) add the field to the ``Config`` dataclass in
:mod:`keystone.config` (with its ``KEYSTONE_*`` env override if it has one);
(2) add an ``_OVERLAY`` entry for its dotted path (title and description at
minimum; ``secret=True`` for secrets, ``enum``/``minimum``/``maximum`` where
the dataclass does not already imply them, ``widget`` for textarea/JSON
fields). The drift test (``tests/test_settings_ui.py``) fails until both
exist, and the dashboard then renders the field with no UI code change.
Fields with no overlay entry never render. See the dashboard docs
("Editing configuration from the dashboard") for the user-facing
behaviour: restart required, secrets masked, env overrides not shown.

The same spec validates on the server too: :func:`validate_against_spec`
checks a submitted payload against the generated schema, and the settings
store then runs the candidate file through :func:`keystone.config.load_config`
plus ``resolve_defaults()`` -- the exact validation startup runs -- so the UI
can never bypass Keystone's existing config validation. Client-side
validation (RJSF + AJV in the browser) is UX only; the server re-validates
everything.

Custom ``x-`` keywords in the schema are metadata for the UI and are stripped
by the client before the schema reaches AJV:

- ``x-secret``: the value is a secret; the server masks it on read (empty
  string) and an empty submitted value keeps the existing file value.
- ``x-secret-ref``: a secret that may also be a ``${VAR}`` environment
  reference; a value starting with ``$`` must match that form.
- ``x-widget``: ``"textarea"`` or ``"json"`` (free-form JSON object editor).
- ``x-options-from``: render this string field as a dropdown whose options
  are read from another value in the submitted config, e.g.
  ``vision.saved_configs`` with ``x-options-from-field: "id"``. This is how
  per-camera overrides select a saved config id.
- ``x-advanced``: a field that can break adoption or connectivity if changed
  carelessly; the UI surfaces its description prominently.

Overlay entries for fields from the per-camera / saved-config contract
(the ``feature/per-camera-provider-overrides`` track) and the
``summary_*`` fields (the ``feature/split-vision-providers`` track) are
listed in ``_KNOWN_FUTURE_PATHS``. The drift test enforces both
directions: every dataclass field present on the branch must have an
overlay entry, and every overlay entry must either resolve to a dataclass
field or be a known-future path. Those fields exist on this branch and
render from their overlay entries.
"""

from __future__ import annotations

import re
import types
import typing
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

from .config import Config

_SCHEMA_DRAFT = "http://json-schema.org/draft-07/schema#"

# Dotted paths (``[]`` = the items of an array / the values of a map) whose
# overlay entries describe fields from the split-provider and per-camera
# override tracks, now present on this branch.
_KNOWN_FUTURE_PATHS: frozenset[str] = frozenset(
    {
        "vision.summary_provider",
        "vision.summary_base_url",
        "vision.summary_model",
        "vision.summary_api_key",
        "vision.summary_extra_body",
        "vision.saved_configs",
        "vision.saved_configs[].id",
        "vision.saved_configs[].provider",
        "vision.saved_configs[].base_url",
        "vision.saved_configs[].model",
        "vision.saved_configs[].api_key",
        "vision.saved_configs[].extra_body",
        "vision.saved_configs[].reasoning_first",
        "vision.saved_configs[].reasoning_max_tokens",
        "vision.saved_configs[].max_tokens",
        "vision.saved_configs[].timeout_seconds",
        "vision.camera_overrides",
        "vision.camera_overrides[].config",
        "vision.camera_overrides[].extra_body",
        "vision.camera_overrides[].reasoning_first",
        "vision.camera_overrides[].reasoning_max_tokens",
        "vision.camera_overrides[].max_tokens",
        "vision.camera_overrides[].timeout_seconds",
    }
)

# Providers a saved vision config or a summary backend may select. The
# built-in openvino model and "disabled" cannot serve as a separate backend.
_VISION_REMOTE_PROVIDERS = ["ollama", "openai", "openai-compatible", "anthropic"]
_SAVED_CONFIG_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]*"


def _d(text: str, **kw: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"description": text}
    entry.update(kw)
    return entry


# Overlay: dotted path -> metadata. Every dataclass leaf field must appear
# here (or be in _EXCLUDED_PATHS); see tests/test_settings_ui.py.
_OVERLAY: dict[str, dict[str, Any]] = {
    # -- Top level ---------------------------------------------------------
    "state_dir": _d(
        "Where Keystone keeps its identity, pinned certificates, downloaded "
        "models, face gallery, caches and activity history. Changing it "
        "moves where all of that is read from on the next restart."
    ),
    "ffmpeg_path": _d("Path to the ffmpeg executable. Empty means auto-detect."),
    "log_level": _d(
        "Log verbosity: DEBUG, INFO, WARNING, ERROR or CRITICAL. "
        "Unrecognised values fall back to INFO."
    ),
    "max_video_duration_ms": _d("Maximum video duration kept per event, in milliseconds."),
    "caption_window_ms": _d("Caption window per event, in milliseconds."),
    "max_queue_size": _d("Maximum number of caption jobs queued at once."),
    # -- Controller --------------------------------------------------------
    "controller.host": _d("UniFi Protect console IP address or hostname."),
    "controller.control_port": _d("Protect control port.", minimum=1, maximum=65535),
    "controller.search_port": _d("Protect search port.", minimum=1, maximum=65535),
    "controller.media_port": _d("Protect media port.", minimum=1, maximum=65535),
    "controller.control_profile": _d(
        "Control protocol: device-service (Protect 7.3+) or ucp4.",
        enum=["device-service", "ucp4"],
    ),
    "controller.control_fingerprint": _d(
        "SHA-256 fingerprint of the Protect controller certificate to pin. "
        "Empty means trust on first use (see auto_pin_tls)."
    ),
    "controller.search_fingerprint": _d(
        "SHA-256 fingerprint of the Protect search certificate to pin."
    ),
    "controller.auto_pin_tls": _d(
        "Trust the controller certificate on first use when no fingerprint "
        "is pinned yet."
    ),
    "controller.trusted_peers": _d(
        "Trusted peer networks (CIDRs) for controller connections. "
        "One entry per line in the UI; comma-separated in YAML."
    ),
    "controller.api_key": _d(
        "Optional Protect integration API key, used to fetch camera names. "
        "Leave empty to keep the saved value.",
        secret=True,
    ),
    "controller.api_fingerprint": _d(
        "Certificate fingerprint for the UniFi OS HTTPS endpoint (port 443), "
        "which can use a different certificate from Protect."
    ),
    # -- Device (virtual AI Key) -------------------------------------------
    "device.enabled": _d(
        "Run the virtual AI Key device. At least one of device.enabled or "
        "aiport.enabled must be true.",
        advanced=True,
    ),
    "device.hostname": _d(
        "Hostname Protect sees for the virtual AI Key.",
        advanced=True,
    ),
    "device.model": _d(
        "Device model Protect sees for the virtual AI Key.",
        advanced=True,
    ),
    "device.sysid": _d(
        "System id Protect sees for the virtual AI Key.",
        advanced=True,
    ),
    "device.firmware_version": _d(
        "Firmware version Protect sees for the virtual AI Key.",
        advanced=True,
    ),
    "device.mac": _d(
        "MAC address Protect sees. Empty means auto-generate (Ubiquiti OUI) "
        "and persist it in state_dir. Protect 7.4.118+ refuses non-Ubiquiti "
        "MAC prefixes; changing this after adoption can require re-adoption.",
        advanced=True,
    ),
    "device.advertise_ip": _d(
        "LAN IP advertised to Protect. Empty means auto-detect toward "
        "controller.host."
    ),
    "device.bind_host": _d("Address the management HTTPS listener binds to."),
    "device.mgmt_port": _d("Management HTTPS port.", minimum=1, maximum=65535),
    "device.mgmt_use_tls": _d("Serve the management interface over HTTPS."),
    "device.discovery_enabled": _d("Announce this device with UDP discovery for Protect adoption."),
    "device.discovery_port": _d(
        "UDP discovery port.", minimum=1, maximum=65535
    ),
    "device.discovery_controller_port": _d(
        "Optional cross-VLAN Protect UDP discovery port (from ss -ulpn). "
        "0 means unset.",
        minimum=0,
        maximum=65535,
    ),
    "device.username": _d("Enrollment username Protect uses for this device."),
    "device.password": _d(
        "Enrollment password Protect uses (factory default ubnt/ubnt; "
        "Protect rotates it on adoption). Leave empty to keep the saved value.",
        secret=True,
    ),
    "device.sync_postgres_password": _d(
        "Sync the rotated enrollment password to the local PostgreSQL "
        "'unifi-protect' role."
    ),
    "device.psql_path": _d("Override for the PostgreSQL client executable. Empty means auto-detect."),
    "device.postgres_admin_url": _d(
        "Libpq DSN for the PostgreSQL admin connection (for example a "
        "Docker Compose pgvector setup). Leave empty to keep the saved value.",
        secret=True,
    ),
}
_OVERLAY.update(
    {
        # -- AI Port -------------------------------------------------------
        "aiport.enabled": _d(
            "Run the virtual AI Port device for ONVIF / third-party cameras. "
            "At least one of device.enabled or aiport.enabled must be true.",
            advanced=True,
        ),
        "aiport.hostname": _d("Hostname Protect sees for the virtual AI Port.", advanced=True),
        "aiport.model": _d("Device model Protect sees for the virtual AI Port.", advanced=True),
        "aiport.sysid": _d("System id Protect sees for the virtual AI Port.", advanced=True),
        "aiport.firmware_version": _d(
            "Firmware version Protect sees for the virtual AI Port.", advanced=True
        ),
        "aiport.mac": _d(
            "MAC address Protect sees for the AI Port. Empty means "
            "auto-generate and persist it under state_dir/aiport.",
            advanced=True,
        ),
        "aiport.bind_host": _d(
            "Dedicated bind IP for the AI Port :443 listener. Empty means "
            "device.bind_host."
        ),
        "aiport.advertise_ip": _d(
            "Dedicated LAN IP advertised to Protect for the AI Port. Empty "
            "means device.advertise_ip."
        ),
        "aiport.mgmt_port": _d("AI Port management port.", minimum=1, maximum=65535),
        "aiport.mgmt_use_tls": _d("Serve the AI Port management interface over HTTPS."),
        "aiport.restream_tls": _d(
            "Pull paired UniFi cameras from Protect's RTSPS restream (TCP "
            "7441) instead of plain RTSP (7447)."
        ),
        "aiport.username": _d("Enrollment username Protect uses for the AI Port."),
        "aiport.password": _d(
            "Enrollment password Protect uses for the AI Port. Leave empty "
            "to keep the saved value.",
            secret=True,
        ),
        "aiport.detector_variant": _d(
            "YOLOX detector size: yolox_tiny (416px) or yolox_s / yolox_m / "
            "yolox_l (640px).",
            enum=["yolox_tiny", "yolox_s", "yolox_m", "yolox_l"],
        ),
        "aiport.detector_model_dir": _d(
            "Where the YOLOX detector model is kept. Empty means "
            "<state_dir>/models/yolox."
        ),
        "aiport.detector_auto_download": _d(
            "Download the detector model on first use when missing."
        ),
        "aiport.detector_threads": _d("Detector inference threads.", minimum=1),
        "aiport.detect_fps": _d("Frames analysed per second per paired camera.", minimum=0),
        "aiport.camera_clock": _d(
            "Experimental clock source: ALL, or one Protect camera device id. "
            "Empty means unset."
        ),
        "aiport.camera_motion_events": _d(
            "ONVIF camera motion alarms: auto uses a verified ONVIF "
            "camera's own motion alarm after its first active notification; "
            "off keeps frame-based detection.",
            enum=["auto", "off"],
        ),
        "aiport.onvif_motion_sources": _d(
            "ONVIF motion-event sources, keyed by paired camera MAC: each "
            "entry gives the events URL and credentials for one camera."
        ),
        "aiport.onvif_motion_sources[].events_url": _d(
            "ONVIF events (PullPoint / notification) endpoint URL."
        ),
        "aiport.onvif_motion_sources[].username": _d("ONVIF username for this source."),
        "aiport.onvif_motion_sources[].password_env": _d(
            "Name of the environment variable holding this source's "
            "password (the password itself is never stored in config.yaml)."
        ),
        "aiport.onvif_motion_sources[].source_token": _d(
            "Token identifying this motion source. Leave empty to keep the "
            "saved value.",
            secret=True,
        ),
        "aiport.analyze_max_width": _d(
            "Analyzer frame width cap (never upscales; even widths only). "
            "Minimum 320.",
            minimum=320,
        ),
        "aiport.snapshot_max_width": _d(
            "Width of the frames smart-detection snapshots are cropped "
            "from (never upscales). 0 means snapshots use the analyzer "
            "frames; otherwise at least 320.",
            minimum=0,
        ),
        "aiport.motion_crops": _d(
            "Snapshot-resolution crops scanned per analysed frame around "
            "small unexplained foreground motion (0 = off, max 4). Each "
            "crop costs one extra YOLOX inference.",
            minimum=0,
            maximum=4,
        ),
        "aiport.motion_crop_types": _d(
            "Protect object types kept from motion crops.",
            items_enum=["animal", "person", "vehicle"],
        ),
        "aiport.motion_crop_clip_animals": _d(
            "When motion crops are on and animal is active, also classify "
            "small foreground blobs with the shared CLIP encoder."
        ),
        "aiport.motion_threshold": _d("Motion detection threshold."),
        "aiport.confidence_threshold": _d(
            "Detector confidence threshold for smart events.", minimum=0, maximum=1
        ),
        "aiport.leave_grace_seconds": _d(
            "Grace period after a subject leaves before its track closes.", minimum=0
        ),
        "aiport.reentry_seconds": _d(
            "Window in which a returning subject rejoins its previous track.",
            minimum=0,
            maximum=60,
        ),
        "aiport.thumbnail_priority": _d(
            "Object types preferred for event thumbnails, in order.",
            items_enum=["person", "animal", "package", "vehicle", "licensePlate"],
        ),
        "aiport.stationary_timeout_seconds": _d(
            "How long a stationary subject stays tracked before timing out.", minimum=0
        ),
        "aiport.audio_vad_enabled": _d(
            "Speech detection (Protect alrmSpeak) via Silero VAD."
        ),
        "aiport.audio_vad_model_dir": _d(
            "Where the Silero VAD model is kept. Empty means "
            "<state_dir>/models/silero-vad."
        ),
        "aiport.audio_vad_auto_download": _d("Download the VAD model on first use when missing."),
        "aiport.audio_vad_threads": _d("VAD inference threads.", minimum=1, maximum=16),
        "aiport.audio_vad_threshold": _d(
            "VAD speech probability threshold.", minimum=0.05, maximum=0.99
        ),
        "aiport.audio_vad_min_speech_ms": _d(
            "Minimum speech segment length, in milliseconds.",
            minimum=32,
            maximum=10000,
        ),
        "aiport.audio_vad_hangover_ms": _d(
            "Speech hangover after the last voiced frame, in milliseconds.",
            minimum=100,
            maximum=60000,
        ),
        "aiport.audio_vad_max_event_seconds": _d(
            "Maximum length of one speech event, in seconds.",
            minimum=5,
            maximum=3600,
        ),
        "aiport.audio_vad_min_dbfs": _d(
            "Minimum loudness for speech candidates, in dBFS.",
            minimum=-90,
            maximum=0,
        ),
        "aiport.audio_vad_yamnet_verify": _d(
            "Confirm Silero VAD candidates with YAMNet (rejects birds and animals)."
        ),
        "aiport.audio_vad_yamnet_threshold": _d(
            "YAMNet confirmation threshold.", minimum=0.05, maximum=0.95
        ),
        "aiport.audio_alarms_enabled": _d(
            "Smart Audio alarm classification (the non-speech Protect "
            "alrm* types) via YAMNet."
        ),
        "aiport.audio_alarms_model_dir": _d(
            "Where the YAMNet model is kept. Empty means "
            "<state_dir>/models/yamnet."
        ),
        "aiport.audio_alarms_auto_download": _d(
            "Download the YAMNet model on first use when missing."
        ),
        "aiport.audio_alarms_threads": _d("Alarm classifier threads.", minimum=1, maximum=16),
        "aiport.audio_alarms_threshold": _d(
            "Alarm classification threshold.", minimum=0.05, maximum=0.99
        ),
        "aiport.audio_alarms_hop_ms": _d(
            "Classifier hop between windows, in milliseconds.",
            minimum=100,
            maximum=2000,
        ),
        "aiport.audio_alarms_hangover_ms": _d(
            "Alarm hangover, in milliseconds.", minimum=100, maximum=60000
        ),
        "aiport.audio_alarms_cooldown_ms": _d(
            "Cooldown between repeated alarms of the same type, in "
            "milliseconds.",
            minimum=0,
            maximum=300000,
        ),
        "aiport.audio_alarms_max_event_seconds": _d(
            "Maximum length of one alarm event, in seconds.",
            minimum=5,
            maximum=3600,
        ),
        "aiport.audio_alarms_min_dbfs": _d(
            "Minimum loudness for alarm candidates, in dBFS.",
            minimum=-90,
            maximum=0,
        ),
        "aiport.flv_audio_header_timeout": _d(
            "How long to wait for the initial FLV audio header before "
            "falling back to video-only, in seconds.",
            minimum=2,
            maximum=120,
        ),
        "aiport.substream_discovery": _d(
            "Query ONVIF Media GetProfiles/GetStreamUri so Protect "
            "video2/video3 use a native H.264 substream."
        ),
        "aiport.animal_clip_verify": _d(
            "CLIP-check a YOLOX animal candidate before it reaches the "
            "smart-event tracker."
        ),
        "aiport.animal_clip_min_margin": _d(
            "Minimum CLIP margin for animal verification.",
            minimum=-1,
            maximum=1,
        ),
        "aiport.animal_clip_timeout_seconds": _d(
            "CLIP animal verification timeout, in seconds.",
            minimum=0.1,
            maximum=30,
        ),
        "aiport.animal_clip_cache_seconds": _d(
            "How long CLIP animal verification results are cached, in seconds.",
            minimum=0,
        ),
        "aiport.animal_clip_positive_prompts": _d(
            "CLIP prompts that count as an animal for verification. "
            "One prompt per line in the UI.",
        ),
        "aiport.animal_clip_negative_prompts": _d(
            "CLIP prompts that count against an animal for verification. "
            "One prompt per line in the UI."
        ),
        "aiport.package_enabled": _d("Package detection (Protect package events) via D-FINE."),
        "aiport.package_quantization": _d(
            "Package detector quantization: int8 (~11 MB), fp16 (~21 MB) "
            "or fp32 (~42 MB).",
            enum=["int8", "fp16", "fp32"],
        ),
        "aiport.package_model_dir": _d(
            "Where the package detector model is kept. Empty means "
            "<state_dir>/models/dfine-package."
        ),
        "aiport.package_auto_download": _d(
            "Download the package model on first use when missing."
        ),
        "aiport.package_confidence_threshold": _d(
            "Package detection confidence threshold.", minimum=0.05, maximum=0.99
        ),
        "aiport.package_clip_verify": _d("CLIP-verify package candidates before emitting events."),
        "aiport.package_clip_min_margin": _d(
            "Minimum CLIP margin for package verification.",
            minimum=-1,
            maximum=1,
        ),
        "aiport.package_scan_interval_seconds": _d(
            "Interval between package scans, in seconds.",
            minimum=0.25,
            maximum=300,
        ),
        "aiport.package_threads": _d("Package detector threads.", minimum=1, maximum=16),
    }
)
_OVERLAY.update(
    {
        # -- Vision --------------------------------------------------------
        "vision.provider": _d(
            "Caption backend: ollama, openai, openai-compatible, anthropic, "
            "openvino (built-in local model) or disabled (no captions).",
            enum=["ollama", "openai", "openai-compatible", "anthropic", "openvino", "disabled"],
        ),
        "vision.base_url": _d("Base URL of the vision backend (for example the Ollama server)."),
        "vision.model": _d(
            "Model id for captions. For openvino: qwen3-vl-2b, qwen3-vl-4b "
            "or qwen3-vl-8b, or a model folder."
        ),
        "vision.api_key": _d(
            "API key for the vision backend. May be a ${VAR} environment "
            "reference. Leave empty to keep the saved value.",
            secret=True,
            secret_ref=True,
        ),
        "vision.keep_alive": _d(
            "How long the backend keeps the model loaded after a request "
            "(Ollama duration such as 30m; 0 unloads immediately). "
            "Main-provider only: per-camera overrides cannot change it."
        ),
        "vision.timeout_seconds": _d("Vision request timeout, in seconds."),
        "vision.max_tokens": _d("Maximum completion tokens per caption request."),
        "vision.reasoning_max_tokens": _d(
            "Retry budget when reasoning uses up max_tokens (0 disables "
            "the retry)."
        ),
        "vision.num_ctx": _d(
            "Context window for the vision model. Main-provider only: "
            "per-camera overrides cannot change it."
        ),
        "vision.max_image_side": _d(
            "Long side, in pixels, frames are resized to before captioning.",
            minimum=1,
        ),
        "vision.max_frames": _d("Frames sampled per event for captioning.", minimum=1),
        "vision.frame_layout": _d(
            "How sampled frames are sent: separate images, one labelled "
            "strip, or hybrid.",
            enum=["separate", "strip", "hybrid"],
        ),
        "vision.max_concurrency": _d(
            "Concurrent caption requests. Forced to 1 for the openvino provider.",
            minimum=1,
        ),
        "vision.process_past_deadline": _d(
            "Still caption events whose Protect deadline has passed."
        ),
        "vision.custom_prompt": _d(
            "Extra prompt text appended to the caption prompt. Empty means "
            "the built-in prompt only.",
            widget="textarea",
        ),
        "vision.cross_camera_context_seconds": _d(
            "Window, in seconds, for sharing sightings across cameras in "
            "prompts. 0 disables cross-camera context."
        ),
        "vision.cross_camera_min_similarity": _d(
            "CLIP similarity a cross-camera sighting needs to be injected.",
            minimum=0,
            maximum=1,
        ),
        "vision.cross_camera_relaxed_similarity": _d(
            "Lower CLIP floor for VLM-verified cross-camera sightings.",
            minimum=0,
            maximum=1,
        ),
        "vision.cross_camera_max_sightings": _d(
            "Maximum cross-camera sightings injected into a prompt.",
            minimum=1,
            maximum=8,
        ),
        "vision.extra_body": _d(
            "Extra JSON request body merged into vision requests "
            "(provider-specific fields such as reasoning effort). Edit as JSON.",
            widget="json",
        ),
        "vision.reasoning_first": _d(
            "Start with the reasoning budget (reasoning_max_tokens) instead "
            "of max_tokens."
        ),
        "vision.language": _d(
            "Caption language. Empty (or en / english) means the default "
            "English behaviour. Quote YAML values such as \"no\"."
        ),
        "vision.multimodal_content_order": _d(
            "Order of text and image parts in vision requests.",
            enum=["text-first", "image-first"],
        ),
        "vision.structured_output": _d(
            "How structured captions are requested from the backend.",
            enum=["json_object", "json_schema", "none"],
        ),
        "vision.caption_object_types": _d(
            "Subject types the caption prompt asks about. Empty means all "
            "supported types.",
            items_enum=["person", "vehicle", "animal", "package"],
        ),
        "vision.allowed_cameras": _d(
            "Protect camera ids allowed captions. Empty means all cameras. "
            "One id per line in the UI."
        ),
        "vision.device": _d(
            "OpenVINO device for the built-in model. Empty means "
            "acceleration.openvino_device."
        ),
        "vision.model_dir": _d(
            "Where the built-in vision model is kept. Empty means "
            "<state_dir>/models/vision."
        ),
        "vision.auto_download": _d("Download a missing built-in model on first use."),
        # -- Split-provider fields (feature/split-vision-providers) -------
        "vision.summary_provider": _d(
            "Separate backend for on-demand AI Summaries. Empty means "
            "summaries use the main vision settings. Openvino and disabled "
            "cannot be summary providers.",
            enum=["", "ollama", "openai", "openai-compatible", "anthropic"],
        ),
        "vision.summary_base_url": _d(
            "Base URL of the summary backend. Empty means the main base_url."
        ),
        "vision.summary_model": _d(
            "Model id for summaries. Empty means the main model."
        ),
        "vision.summary_api_key": _d(
            "API key for the summary backend. May be a ${VAR} environment "
            "reference. Empty means the main api_key. Leave empty to keep "
            "the saved value.",
            secret=True,
            secret_ref=True,
        ),
        "vision.summary_extra_body": _d(
            "Extra JSON request body for summary requests only. Edit as JSON.",
            widget="json",
        ),
        # -- Saved configs / per-camera overrides --------------------------
        # (feature/per-camera-provider-overrides). Saved configs are
        # selected by id from per-camera overrides; keep_alive/num_ctx are
        # intentionally not overridable and do not appear here.
        "vision.saved_configs": _d(
            "Saved model/provider configs, each selectable by its id from "
            "per-camera overrides. An empty provider, base_url, model or "
            "api_key means inherit from the workload route."
        ),
        "vision.saved_configs[].id": _d(
            "Stable id for this saved config, referenced by per-camera "
            "overrides (a slug such as local-fast).",
            pattern=_SAVED_CONFIG_ID_PATTERN,
        ),
        "vision.saved_configs[].provider": _d(
            "Backend for this saved config. Empty means inherit from the "
            "workload route.",
            enum=["", "ollama", "openai", "openai-compatible", "anthropic"],
        ),
        "vision.saved_configs[].base_url": _d(
            "Base URL for this saved config. Empty means inherit."
        ),
        "vision.saved_configs[].model": _d("Model id for this saved config. Empty means inherit."),
        "vision.saved_configs[].api_key": _d(
            "API key for this saved config. May be a ${VAR} environment "
            "reference. Empty means inherit. Leave empty to keep the saved value.",
            secret=True,
            secret_ref=True,
        ),
        "vision.saved_configs[].extra_body": _d(
            "Extra JSON request body merged over the workload route's "
            "extra_body, key by key. Edit as JSON.",
            widget="json",
        ),
        "vision.saved_configs[].reasoning_first": _d(
            "Start with the reasoning budget for this saved config. "
            "Empty (null) means inherit."
        ),
        "vision.saved_configs[].reasoning_max_tokens": _d(
            "Reasoning retry budget for this saved config. Empty (null) "
            "means inherit.",
            minimum=0,
        ),
        "vision.saved_configs[].max_tokens": _d(
            "Maximum completion tokens for this saved config. Empty (null) "
            "means inherit.",
            minimum=1,
        ),
        "vision.saved_configs[].timeout_seconds": _d(
            "Request timeout for this saved config, in seconds. Empty "
            "(null) means inherit.",
            minimum=0,
        ),
        "vision.camera_overrides": _d(
            "Per-camera vision routing, keyed by Protect camera id. Each "
            "entry selects a saved config and/or overrides request "
            "budgets. A plain saved-config id (a string) is the shorthand "
            "form; the UI always writes the mapping form."
        ),
        "vision.camera_overrides[].config": _d(
            "Saved config id for this camera. Empty means keep the workload "
            "backend and only apply the param overrides below.",
            options_from="vision.saved_configs",
            options_from_field="id",
        ),
        "vision.camera_overrides[].extra_body": _d(
            "Extra JSON request body merged over the saved config's "
            "extra_body, key by key. Edit as JSON.",
            widget="json",
        ),
        "vision.camera_overrides[].reasoning_first": _d(
            "Start with the reasoning budget for this camera. Empty (null) "
            "means inherit from the saved config or workload route."
        ),
        "vision.camera_overrides[].reasoning_max_tokens": _d(
            "Reasoning retry budget for this camera. Empty (null) means inherit.",
            minimum=0,
        ),
        "vision.camera_overrides[].max_tokens": _d(
            "Maximum completion tokens for this camera. Empty (null) means inherit.",
            minimum=1,
        ),
        "vision.camera_overrides[].timeout_seconds": _d(
            "Request timeout for this camera, in seconds. Empty (null) "
            "means inherit.",
            minimum=0,
        ),
        # -- Acceleration --------------------------------------------------
        "acceleration.enabled": _d("Enable hardware acceleration for ONNX inference."),
        "acceleration.provider": _d(
            "Acceleration provider: auto, cpu, openvino, coreml, cuda or migraphx.",
            enum=["auto", "cpu", "openvino", "coreml", "cuda", "migraphx"],
        ),
        "acceleration.cpu_models": _d(
            "Per-model overrides by inference label, forcing those models "
            "onto the CPU. One label per line in the UI."
        ),
        "acceleration.openvino_device": _d(
            "OpenVINO device selection, for example GPU, NPU, CPU or "
            "AUTO:GPU,CPU."
        ),
        "acceleration.openvino_cache_dir": _d(
            "Where compiled OpenVINO blobs are cached. Empty means "
            "<state_dir>/ov_cache."
        ),
        "acceleration.openvino_precision": _d(
            "OpenVINO precision applied on GPU/NPU.",
            enum=["FP16", "FP32", "ACCURACY"],
        ),
        "acceleration.openvino_gpu_large_allocations": _d(
            "Pass GPU_ENABLE_LARGE_ALLOCATIONS=YES on OpenVINO GPU "
            "sessions (Intel Xe2/Xe3 workaround). Ignored on CPU/NPU-only configs."
        ),
        "acceleration.coreml_compute_units": _d(
            "CoreML compute units.",
            enum=["CPUAndNeuralEngine", "ALL", "CPUAndGPU", "CPUOnly"],
        ),
        "acceleration.coreml_model_format": _d(
            "CoreML model format.", enum=["MLProgram", "NeuralNetwork"]
        ),
        "acceleration.coreml_cache_dir": _d(
            "Where CoreML compiled models are cached. Empty means "
            "<state_dir>/coreml_cache."
        ),
        "acceleration.migraphx_precision": _d(
            "MIGraphX precision.", enum=["FP16", "FP32"]
        ),
        "acceleration.migraphx_cache_dir": _d(
            "Where MIGraphX compiled models are cached. Empty means "
            "<state_dir>/migraphx_cache."
        ),
        "acceleration.ffmpeg_hwaccel": _d(
            "FFmpeg hardware acceleration.",
            enum=["none", "auto", "vaapi", "videotoolbox"],
        ),
        "acceleration.ffmpeg_device": _d("VA-API render device, for example /dev/dri/renderD128."),
        "acceleration.ffmpeg_transcode": _d(
            "Transcode backend for event clips.",
            enum=["auto", "none", "vaapi"],
        ),
        "acceleration.ffmpeg_transcode_rc_mode": _d(
            "Transcode rate-control mode.", enum=["bitrate", "cqp"]
        ),
        "acceleration.ffmpeg_transcode_qp": _d(
            "Transcode quantisation parameter (cqp mode).",
            minimum=1,
            maximum=51,
        ),
        "acceleration.restart_on_gpu_loss": _d(
            "Exit so the supervisor restarts Keystone when the GPU context "
            "is lost (exit code 75). Turn off when running without a "
            "process supervisor."
        ),
        "acceleration.gpu_loss_max_restarts": _d(
            "After this many GPU-loss restarts within gpu_loss_window_minutes, "
            "start on the CPU instead.",
            minimum=1,
        ),
        "acceleration.gpu_loss_window_minutes": _d(
            "Window for gpu_loss_max_restarts, in minutes.", minimum=1
        ),
    }
)
_OVERLAY.update(
    {
        # -- Embeddings / Find Anything ------------------------------------
        "embeddings.enabled": _d("Enable Find Anything CLIP embeddings and search."),
        "embeddings.backend": _d(
            "Embedding backend: clip (local CLIP ViT-L/14 ONNX) or ollama "
            "(nomic-embed-text).",
            enum=["clip", "ollama"],
        ),
        "embeddings.model": _d(
            "CLIP model profile.",
            enum=["openai-vit-l-14", "laion-vit-l-14"],
        ),
        "embeddings.model_dir": _d(
            "Where the embedding model is kept. Empty means a profile "
            "directory under <state_dir>/models."
        ),
        "embeddings.auto_download": _d("Download a missing embedding model on first use."),
        "embeddings.hf_repo": _d(
            "Hugging Face repository for the embedding model. Empty means "
            "the selected profile's repository."
        ),
        "embeddings.quantization": _d(
            "CLIP quantization. The laion profile requires fp32.",
            enum=["fp16", "fp32", "int8", "q4", "q4f16", "uint8"],
        ),
        "embeddings.coreai_vision_model": _d(
            "Optional ViT-L/14 .aimodel package for Apple Silicon (CoreAI)."
        ),
        "embeddings.coreai_python": _d(
            "Optional separate Python environment with coreai-core."
        ),
        "embeddings.lazy_text_model": _d(
            "Load the CLIP text encoder on the first text query instead of "
            "at startup."
        ),
        "embeddings.text_model_idle_unload_seconds": _d(
            "Unload the idle text encoder after this many seconds (lazy "
            "mode only; 0 keeps it resident).",
            minimum=0,
        ),
        "embeddings.threads": _d("Embedding inference threads.", minimum=1),
        "embeddings.ollama_base_url": _d("Ollama base URL for the ollama embedding backend."),
        "embeddings.ollama_model": _d("Ollama embedding model for the ollama backend."),
        "embeddings.retroactive_processing": _d(
            "Retroactively index past events for Find Anything search."
        ),
        "embeddings.retroactive_max_queued": _d(
            "Maximum retroactive jobs queued at once.", minimum=1
        ),
        "embeddings.retroactive_batch_delay_ms": _d(
            "Delay between retroactive batches, in milliseconds.", minimum=0
        ),
        "embeddings.reverification": _d("Re-verify indexed objects against later frames."),
        "embeddings.max_objects_per_event": _d(
            "Maximum objects indexed per event.", minimum=1
        ),
        # -- Search --------------------------------------------------------
        "search.language": _d(
            "Search query language.",
            enum=["en", "de", "fr", "nl", "ru", "auto"],
        ),
        "search.auto_default_language": _d(
            "Default language assumed for queries when detection is unsure.",
            enum=["en", "de", "fr", "nl", "ru"],
        ),
        "search.translation.enabled": _d("Translate search queries to the index language."),
        "search.translation.backend": _d(
            "Translation backend: none, dictionary or ollama.",
            enum=["none", "dictionary", "ollama"],
        ),
        "search.translation.fallback_to_original": _d(
            "Fall back to the original query text when translation fails."
        ),
        "search.translation.timeout_seconds": _d(
            "Translation timeout, in seconds.", minimum=0, maximum=60
        ),
        "search.translation.cache_size": _d(
            "Translation cache entries.", minimum=0, maximum=4096
        ),
        "search.translation.ollama.base_url": _d(
            "Ollama base URL for translation. Empty means reuse the vision "
            "Ollama URL when the vision provider is ollama."
        ),
        "search.translation.ollama.model": _d(
            "Ollama text-generation model for translation. Empty means "
            "reuse the vision model when the vision provider is ollama."
        ),
        # -- Faces ---------------------------------------------------------
        "faces.enabled": _d("Enable face recognition against the local gallery."),
        "faces.gallery_dir": _d(
            "Face gallery directory (<Person Name>/*.jpg). Empty means "
            "<state_dir>/faces."
        ),
        "faces.model_dir": _d(
            "Where face models are kept. Empty means <state_dir>/models/face."
        ),
        "faces.auto_download": _d("Download missing face models on first use."),
        "faces.detector": _d(
            "Face detector model.",
            enum=["scrfd_2.5g", "scrfd_500m", "yunet"],
        ),
        "faces.recognizer": _d(
            "Face recognizer model.",
            enum=["w600k_r50", "w600k_mbf", "sface"],
        ),
        "faces.threads": _d("Face inference threads.", minimum=1),
        "faces.det_size": _d("Detector input size, in pixels.", minimum=1),
        "faces.min_det_score": _d(
            "Minimum detector confidence to attempt matching.",
            minimum=0,
            maximum=1,
        ),
        "faces.min_face_px": _d(
            "Minimum face box short side, in source pixels, to attempt matching.",
            minimum=1,
        ),
        "faces.min_reference_face_px": _d(
            "Minimum face box short side, in source pixels, for gallery "
            "reference images.",
            minimum=1,
        ),
        "faces.min_sharpness": _d(
            "Minimum Laplacian sharpness of a face crop to attempt matching.",
            minimum=0,
        ),
        "faces.max_yaw": _d(
            "Maximum face yaw accepted (0 = frontal).", minimum=0
        ),
        "faces.min_similarity": _d(
            "Minimum combined cosine score to name a face.",
            minimum=0,
            maximum=1,
        ),
        "faces.min_margin": _d(
            "Required score gap to the runner-up identity.",
            minimum=0,
            maximum=1,
        ),
        "faces.top_k": _d("Nearest gallery templates averaged per identity.", minimum=1),
        "faces.max_faces_per_frame": _d("Faces matched per frame.", minimum=1),
        "faces.max_frames": _d(
            "Frames scanned per event for faces.", minimum=1
        ),
        "faces.frame_max_side": _d(
            "Frames are decoded at up to this long side (no upscaling).",
            minimum=1,
        ),
        "faces.refresh_interval_seconds": _d(
            "Gallery refresh interval, in seconds.", minimum=0
        ),
        "faces.propagate": _d(
            "Propagate a matched name to nearby unidentified faces of the "
            "same person."
        ),
        "faces.propagation_seconds": _d(
            "Window for name propagation, in seconds.", minimum=0
        ),
        "faces.propagation_min_similarity": _d(
            "Minimum face similarity to inherit a propagated name.",
            minimum=0,
            maximum=1,
        ),
        "faces.propagation_min_margin": _d(
            "Minimum margin for a propagated name.", minimum=0, maximum=1
        ),
        "faces.propagation_companion_min_similarity": _d(
            "CLIP person-crop similarity floor for companion propagation.",
            minimum=0,
            maximum=1,
        ),
        "faces.native_protect": _d(
            "Advertise native Protect face recognition support."
        ),
        # -- Enhance -------------------------------------------------------
        "enhance.enabled": _d("Enable Enhance Face (face upscaling into Protect)."),
        "enhance.backend": _d(
            "Enhance backend: gfpgan (downloads ~340 MB) or pillow "
            "(zero-download).",
            enum=["gfpgan", "pillow"],
        ),
        "enhance.model_dir": _d(
            "Where the enhance model is kept. Empty means "
            "<state_dir>/models/gfpgan."
        ),
        "enhance.auto_download": _d("Download a missing enhance model on first use."),
        "enhance.preload": _d("Load the enhance model at startup instead of on first use."),
        "enhance.threads": _d("Enhance inference threads.", minimum=1),
        "enhance.max_output_side": _d(
            "Long side of the JPEG stored in Protect's enhancedImages.",
            minimum=1,
        ),
        "enhance.jpeg_quality": _d("JPEG quality of enhanced images.", minimum=1, maximum=100),
        "enhance.idle_unload_seconds": _d(
            "Unload the idle enhance model after this many seconds "
            "(0 keeps it resident).",
            minimum=0,
        ),
        # -- Speech-to-text -------------------------------------------------
        "stt.enabled": _d(
            "Enable speech-to-text transcripts for audio events. Off by "
            "default to avoid surprise model downloads."
        ),
        "stt.backend": _d(
            "STT backend: onnx (local Whisper) or openai "
            "(/v1/audio/transcriptions).",
            enum=["onnx", "openai"],
        ),
        "stt.model": _d(
            "Whisper model for the onnx backend (whisper-tiny, "
            "whisper-base or whisper-small, with .en variants), or the "
            "server model id for the openai backend."
        ),
        "stt.quantization": _d(
            "ONNX quantization: int8 (~77 MB for base), fp32 or fp16.",
            enum=["int8", "fp32", "fp16", "q4"],
        ),
        "stt.model_dir": _d(
            "Where the STT model is kept. Empty means "
            "<state_dir>/models/<model> for the onnx backend."
        ),
        "stt.auto_download": _d("Download a missing STT model on first use."),
        "stt.language": _d(
            "Transcription language: empty or auto detects per 30-second "
            "window, or an ISO code such as en."
        ),
        "stt.threads": _d("STT inference threads.", minimum=1),
        "stt.base_url": _d(
            "Base URL for the openai backend (for example "
            "http://127.0.0.1:8000/v1). Required when the backend is openai."
        ),
        "stt.api_key": _d(
            "API key for the openai backend. Leave empty to keep the saved value.",
            secret=True,
        ),
        "stt.timeout_seconds": _d("STT request timeout, in seconds. Must be greater than 0.", minimum=0),
        "stt.max_audio_seconds": _d(
            "Maximum audio window transcribed per request, in seconds. "
            "Must be greater than 0.",
            minimum=0,
        ),
        "stt.cuda_encoder": _d(
            "Use the CUDA encoder (requires fp32 and acceleration.provider: cuda)."
        ),
        "stt.window_seconds": _d(
            "OpenAI backend only: request JSON text with approximate window "
            "timestamps. 0 disables; otherwise 1 to 30 seconds.",
            minimum=0,
            maximum=30,
        ),
        # -- License plates -------------------------------------------------
        "lpr.enabled": _d(
            "Enable license plate recognition. Off by default to avoid "
            "surprise model downloads."
        ),
        "lpr.native_protect": _d(
            "Advertise supportLicensePlateRecognition / AI Port licensePlate."
        ),
        "lpr.detector": _d(
            "Plate detector model.",
            enum=["yolox_tiny", "yolox_s"],
        ),
        "lpr.ocr_model": _d(
            "Plate OCR model.", enum=["cct_s_v2", "cct_xs_v2"]
        ),
        "lpr.model_dir": _d(
            "Where LPR models are kept. Empty means <state_dir>/models/lpr."
        ),
        "lpr.auto_download": _d("Download missing LPR models on first use."),
        "lpr.threads": _d("LPR inference threads.", minimum=1, maximum=16),
        "lpr.min_det_score": _d(
            "Minimum detector confidence for a plate candidate.",
            minimum=0.05,
            maximum=0.99,
        ),
        "lpr.min_ocr_confidence": _d(
            "Minimum OCR confidence for a plate read.",
            minimum=0.05,
            maximum=0.99,
        ),
        "lpr.min_plate_chars": _d(
            "Minimum plate length accepted.", minimum=1, maximum=10
        ),
        "lpr.max_plate_chars": _d(
            "Maximum plate length accepted. Must be at least min_plate_chars.",
            minimum=1,
            maximum=10,
        ),
        "lpr.min_plate_px": _d(
            "Minimum plate box short side, in source pixels.",
            minimum=8,
            maximum=512,
        ),
        "lpr.max_frames": _d("Frames scanned per event for plates.", minimum=1, maximum=32),
        "lpr.stationary_cooldown_seconds": _d(
            "AI Key only: suppress repeat reads of the same stationary "
            "plate for this long. 0 disables suppression.",
            minimum=0,
        ),
        "lpr.plate_formats": _d(
            "Plate formats used to fix look-alike characters (0/O, 1/I, 8/B).",
            items_enum=["us", "de"],
        ),
        "lpr.reader": _d(
            "Plate reader: local (on-device OCR) or openai (AI Key only).",
            enum=["local", "openai"],
        ),
        "lpr.openai_base_url": _d("Base URL for the OpenAI plate reader."),
        "lpr.openai_model": _d("Model id for the OpenAI plate reader."),
        "lpr.openai_api_key": _d(
            "API key for the OpenAI plate reader. Leave empty to keep the "
            "saved value.",
            secret=True,
        ),
        "lpr.openai_max_crops": _d(
            "Maximum plate crops sent to the OpenAI reader per event.", minimum=1
        ),
        "lpr.openai_timeout_seconds": _d(
            "OpenAI plate reader timeout, in seconds. Must be greater than 0.",
            minimum=0,
        ),
        # -- Notifier / web / cameras / vehicles ---------------------------
        "notifier.webhook_url": _d(
            "Webhook URL notified on events. Empty disables webhooks. "
            "Leave empty to keep the saved value.",
            secret=True,
        ),
        "notifier.webhook_headers": _d(
            "Extra HTTP headers sent with webhook notifications, as "
            "name/value pairs."
        ),
        "notifier.mqtt_host": _d("MQTT broker host for event notifications. Empty disables MQTT."),
        "notifier.mqtt_port": _d("MQTT broker port.", minimum=1, maximum=65535),
        "notifier.mqtt_username": _d("MQTT username."),
        "notifier.mqtt_password": _d(
            "MQTT password. Leave empty to keep the saved value.", secret=True
        ),
        "notifier.mqtt_topic_prefix": _d("Topic prefix for MQTT event messages."),
        "web.enabled": _d(
            "Serve the status dashboard and JSON API. Turning this off "
            "from the dashboard itself leaves no UI until Keystone is "
            "restarted with it on again.",
            advanced=True,
        ),
        "web.bind_host": _d(
            "Address the dashboard binds to. Changing it moves the "
            "dashboard after a restart.",
            advanced=True,
        ),
        "web.port": _d(
            "Dashboard port. Changing it moves the dashboard after a restart.",
            minimum=1,
            maximum=65535,
            advanced=True,
        ),
        "web.allowed_clients": _d(
            "Clients allowed to open the dashboard (CIDRs). Empty allows "
            "any client. One entry per line in the UI.",
            advanced=True,
        ),
        "cameras": _d(
            "Per-camera context, keyed by Protect camera id: a display "
            "name and a hint injected into caption prompts. A plain string "
            "in YAML is the shorthand for a hint-only entry; the UI always "
            "writes the mapping form."
        ),
        "cameras[].name": _d("Display name for this camera."),
        "cameras[].hint": _d(
            "Hint about this camera's view, injected into caption prompts.",
            widget="textarea",
        ),
        "vehicles": _d(
            "Known vehicles, keyed by plate (alphanumerics only): the label "
            "shown for that plate."
        ),
    }
)

_SECTION_TITLES: dict[str, str] = {
    "": "General",
    "controller": "Protect controller",
    "device": "Virtual AI Key device",
    "aiport": "Virtual AI Port",
    "vision": "Vision captions & summaries",
    "acceleration": "Hardware acceleration",
    "embeddings": "Find Anything embeddings",
    "search": "Search & translation",
    "faces": "Face recognition",
    "enhance": "Enhance Face",
    "stt": "Speech-to-text",
    "lpr": "License plates",
    "notifier": "Notifications",
    "web": "Dashboard & API",
    "cameras": "Cameras",
    "vehicles": "Vehicles",
}

_SECTION_DESCRIPTIONS: dict[str, str] = {
    "": "Top-level settings: state directory, logging and caption queues.",
    "controller": "How Keystone reaches the UniFi Protect console.",
    "device": "The virtual AI Key device Protect adopts. Changing identity fields after adoption can require re-adoption.",
    "aiport": "The virtual AI Port device for ONVIF and third-party cameras.",
    "vision": "Which vision backend captions events and answers on-demand AI Summary requests, and with what budgets.",
    "acceleration": "ONNX / ffmpeg hardware acceleration for inference and video.",
    "embeddings": "CLIP embeddings behind Find Anything search.",
    "search": "Search languages and query translation.",
    "faces": "Face recognition against the local gallery.",
    "enhance": "Face enhancement into Protect.",
    "stt": "Speech-to-text transcripts for audio events.",
    "lpr": "License plate recognition.",
    "notifier": "Webhook and MQTT event notifications.",
    "web": "The dashboard itself. Changing these settings moves or disables the page you are editing; they take effect after a restart.",
    "cameras": "Per-camera names and prompt hints, keyed by Protect camera id.",
    "vehicles": "Known vehicles by plate.",
}


def _humanize(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


def _is_union(tp: Any) -> bool:
    """Whether ``tp`` is a union type, in either spelling.

    ``typing.Union`` (``Optional[X]`` / ``Union[X, Y]``) and PEP 604
    ``types.UnionType`` (``X | Y``) report different origins from
    :func:`typing.get_origin`; both must be recognised, or ``X | None``
    fields are misread as plain ``X`` (see :func:`_strip_none`).
    """
    return get_origin(tp) in (typing.Union, types.UnionType)


def _is_nullable(tp: Any) -> bool:
    return _is_union(tp) and type(None) in get_args(tp)


def _strip_none(tp: Any) -> Any:
    if _is_union(tp):
        args = [a for a in get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _type_name(tp: Any) -> str:
    base = _strip_none(tp)
    if base is not tp:
        return _type_name(base)
    if base is bool:
        return "boolean"
    if base is int:
        return "integer"
    if base is float:
        return "number"
    if base is str or base is Path:
        return "string"
    return "string"


def _schema_for_field(
    tp: Any, overlay: dict[str, Any], *, dotted: str
) -> dict[str, Any]:
    """Build the JSON Schema node for one dataclass field."""
    nullable = _is_nullable(tp)
    base = _strip_none(tp)
    origin = get_origin(base)
    schema: dict[str, Any] = {}
    if origin is list:
        (item_tp,) = get_args(base)
        item_dotted = dotted + "[]"
        if is_dataclass(item_tp):
            schema = {
                "type": "array",
                "items": _schema_for_dataclass(item_tp, item_dotted),
            }
        else:
            item_schema: dict[str, Any] = {"type": _type_name(item_tp)}
            if "items_enum" in overlay:
                item_schema["enum"] = list(overlay["items_enum"])
            schema = {"type": "array", "items": item_schema}
    elif origin is dict:
        _key_tp, value_tp = get_args(base)
        if is_dataclass(value_tp):
            schema = {
                "type": "object",
                "additionalProperties": _schema_for_dataclass(value_tp, dotted + "[]"),
            }
        elif value_tp is Any:
            schema = {"type": "object", "additionalProperties": True}
        else:
            schema = {
                "type": "object",
                "additionalProperties": {"type": _type_name(value_tp)},
            }
    elif is_dataclass(base):
        schema = _schema_for_dataclass(base, dotted)
    else:
        schema = {"type": _type_name(base)}
        if "enum" in overlay:
            schema["enum"] = list(overlay["enum"])
        if "pattern" in overlay:
            schema["pattern"] = overlay["pattern"]
        for bound in ("minimum", "maximum"):
            if bound in overlay:
                schema[bound] = overlay[bound]
    if nullable:
        current = schema.get("type")
        if isinstance(current, str):
            schema["type"] = [current, "null"]
        elif isinstance(current, list) and "null" not in current:
            schema["type"] = [*current, "null"]
    schema["title"] = overlay.get("title") or _humanize(dotted.rsplit(".", 1)[-1].rstrip("[]"))
    if "description" in overlay:
        schema["description"] = overlay["description"]
    if overlay.get("secret"):
        schema["x-secret"] = True
    if overlay.get("secret_ref"):
        schema["x-secret-ref"] = True
    if "widget" in overlay:
        schema["x-widget"] = overlay["widget"]
    if overlay.get("advanced"):
        schema["x-advanced"] = True
    if "options_from" in overlay:
        schema["x-options-from"] = overlay["options_from"]
        schema["x-options-from-field"] = overlay.get("options_from_field", "id")
    return schema


def _schema_for_dataclass(cls: type, prefix: str) -> dict[str, Any]:
    hints = get_type_hints(cls)
    properties: dict[str, Any] = {}
    for f in fields(cls):
        dotted = f"{prefix}.{f.name}" if prefix else f.name
        overlay = _OVERLAY.get(dotted, {})
        properties[f.name] = _schema_for_field(hints[f.name], overlay, dotted=dotted)
    return {
        "type": "object",
        "title": _humanize(prefix.rsplit(".", 1)[-1]) if prefix else "Settings",
        "additionalProperties": False,
        "properties": properties,
    }


def build_settings_schema() -> dict[str, Any]:
    """Return the JSON Schema describing every settable config field.

    Derived from the ``Config`` dataclasses present on this branch, so
    fields added by a later rebase (summary_*, saved_configs,
    camera_overrides) appear automatically once their overlay entries
    resolve. Overlay entries for fields that do not exist yet are ignored.
    """
    hints = get_type_hints(Config)
    properties: dict[str, Any] = {}
    for f in fields(Config):
        dotted = f.name
        tp = _strip_none(hints[f.name])
        if is_dataclass(tp):
            node = _schema_for_dataclass(tp, dotted)
            node["title"] = _SECTION_TITLES.get(dotted, _humanize(dotted))
            if dotted in _SECTION_DESCRIPTIONS:
                node["description"] = _SECTION_DESCRIPTIONS[dotted]
            properties[f.name] = node
        else:
            properties[f.name] = _schema_for_field(
                hints[f.name], _OVERLAY.get(dotted, {}), dotted=dotted
            )
    return {
        "$schema": _SCHEMA_DRAFT,
        "title": "Keystone settings",
        "description": (
            "Every settable Keystone config.yaml field. Changes take "
            "effect after Keystone restarts; environment variables "
            "(KEYSTONE_*) override the file at startup."
        ),
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
    }


def _overlay_paths_for_dataclass(cls: type, prefix: str, out: set[str]) -> None:
    """Collect the dotted paths the overlay must describe.

    Section nodes (fields whose value is itself a dataclass, such as
    ``controller`` or ``search.translation``) need no entry of their own;
    every leaf field, every list/dict leaf, and every list/dict-of-dataclass
    collection (``cameras``, ``vision.saved_configs``) does.
    """
    hints = get_type_hints(cls)
    for f in fields(cls):
        dotted = f"{prefix}.{f.name}" if prefix else f.name
        tp = _strip_none(hints[f.name])
        origin = get_origin(tp)
        if origin is list:
            (item_tp,) = get_args(tp)
            out.add(dotted)
            if is_dataclass(item_tp):
                _overlay_paths_for_dataclass(item_tp, dotted + "[]", out)
        elif origin is dict:
            _key_tp, value_tp = get_args(tp)
            out.add(dotted)
            if is_dataclass(value_tp):
                _overlay_paths_for_dataclass(value_tp, dotted + "[]", out)
        elif is_dataclass(tp):
            _overlay_paths_for_dataclass(tp, dotted, out)
        else:
            out.add(dotted)


def expected_overlay_paths() -> set[str]:
    """Every dotted path the overlay must describe on this branch."""
    out: set[str] = set()
    _overlay_paths_for_dataclass(Config, "", out)
    return out


def check_overlay_drift() -> list[str]:
    """Return drift problems: dataclass fields without overlay entries, and
    overlay entries that match neither a dataclass field nor a known-future
    path. An empty list means the spec covers the config exactly."""
    expected = expected_overlay_paths()
    problems: list[str] = []
    for path in sorted(expected - set(_OVERLAY)):
        problems.append(f"config field {path!r} has no settings-spec overlay entry")
    for path in sorted(set(_OVERLAY) - expected):
        if path not in _KNOWN_FUTURE_PATHS:
            problems.append(f"settings-spec overlay entry {path!r} matches no config field")
    return problems


def secret_paths(schema: dict[str, Any] | None = None) -> list[str]:
    """Dotted paths of secret fields in the spec (``x-secret``)."""
    schema = schema if schema is not None else build_settings_schema()
    found: list[str] = []

    def walk(node: Any, prefix: str) -> None:
        if not isinstance(node, dict):
            return
        if node.get("x-secret") and prefix:
            found.append(prefix)
        props = node.get("properties")
        if isinstance(props, dict):
            for name, child in props.items():
                walk(child, f"{prefix}.{name}" if prefix else name)
        additional = node.get("additionalProperties")
        if isinstance(additional, dict):
            walk(additional, prefix + "[]")
        items = node.get("items")
        if isinstance(items, dict):
            walk(items, prefix + "[]")

    walk(schema, "")
    return found


_SECRET_REF_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}\Z")


class SpecValidationError(ValueError):
    """A submitted payload failed validation against the settings spec."""


def validate_against_spec(values: Any, schema: dict[str, Any] | None = None) -> None:
    """Validate ``values`` against the settings spec (JSON Schema draft-07
    subset generated by :func:`build_settings_schema`).

    Checks types, enums, numeric bounds, string patterns, required object
    keys (none are required: every field is optional in the file) and
    ``additionalProperties``. Raises :class:`SpecValidationError` naming the
    dotted path of the first problem. This mirrors what the browser's AJV
    validator checks; the settings store then re-validates with
    ``load_config`` for the semantic rules the schema cannot express.
    """
    schema = schema if schema is not None else build_settings_schema()
    _validate_node(values, schema, "")


def _validate_node(value: Any, schema: dict[str, Any], path: str) -> None:
    label = path or "settings"
    schema_type = schema.get("type")
    if schema_type is not None:
        types = [schema_type] if isinstance(schema_type, str) else list(schema_type)
        if not _matches_type(value, types):
            raise SpecValidationError(
                f"{label} must be of type {' or '.join(types)} (got {type(value).__name__})"
            )
        if value is None:
            return
    if "enum" in schema and value not in schema["enum"]:
        raise SpecValidationError(f"{label} must be one of {schema['enum']!r} (got {value!r})")
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if "minimum" in schema and value < schema["minimum"]:
            raise SpecValidationError(f"{label} must be at least {schema['minimum']} (got {value})")
        if "maximum" in schema and value > schema["maximum"]:
            raise SpecValidationError(f"{label} must be at most {schema['maximum']} (got {value})")
        return
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            raise SpecValidationError(f"{label} must match {schema['pattern']!r} (got {value!r})")
        if schema.get("x-secret-ref") and value.startswith("$") and not _SECRET_REF_RE.match(value):
            raise SpecValidationError(f"{label} requires a reference in the form ${{VAR}}")
        return
    if isinstance(value, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                _validate_node(item, item_schema, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        properties = schema.get("properties") or {}
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if key in properties:
                _validate_node(item, properties[key], child_path)
            elif additional is False:
                raise SpecValidationError(f"{label} has unknown setting {key!r}")
            elif isinstance(additional, dict):
                _validate_node(item, additional, child_path)
        return


def _matches_type(value: Any, types: list[str]) -> bool:
    for name in types:
        if name == "null" and value is None:
            return True
        if name == "boolean" and isinstance(value, bool):
            return True
        if name == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if name == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if name == "string" and isinstance(value, str):
            return True
        if name == "array" and isinstance(value, list):
            return True
        if name == "object" and isinstance(value, dict):
            return True
    return False


def config_to_values(cfg: Config) -> dict[str, Any]:
    """Serialise a parsed ``Config`` to plain JSON/YAML values.

    Dataclass instances become mappings (lists of dataclasses become lists
    of mappings; maps of dataclasses become mappings of mappings), and
    ``Path`` values become strings. Properties and methods are skipped.
    """

    def convert(value: Any) -> Any:
        if is_dataclass(value) and not isinstance(value, type):
            return {
                f.name: convert(getattr(value, f.name))
                for f in fields(value)
            }
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        return value

    return {
        f.name: convert(getattr(cfg, f.name))
        for f in fields(cfg)
    }
