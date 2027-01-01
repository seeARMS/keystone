"""Pure configuration dataclasses: no YAML, environment-file or host-application dependencies."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

DEFAULT_VISION_MODEL = "qwen3.5:9b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def normalize_camera_id(camera_id: str) -> str:
    """Normalize a camera ID (MAC-style or opaque) for comparison."""
    return camera_id.replace(":", "").replace("-", "").strip().upper()


def camera_allowed(allowed_cameras: Sequence[str], camera_id: str | None) -> bool:
    """Return True when ``allowed_cameras`` is empty or matches ``camera_id``."""
    if not allowed_cameras:
        return True
    normalized = normalize_camera_id(camera_id or "")
    return bool(normalized) and any(
        normalize_camera_id(allowed) == normalized for allowed in allowed_cameras
    )


def vision_origin(base_url: str) -> str:
    """Scheme, host and port identifying a vision backend's origin.

    Two URLs on the same origin (even with different paths) share one
    server; anything else is a different backend. Unparseable values fall
    back to the stripped URL itself.
    """
    value = (base_url or "").strip()
    try:
        parts = urlsplit(value)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return value.rstrip("/")
    if not parts.scheme or not host:
        return value.rstrip("/")
    if port is None:
        port = 443 if parts.scheme.lower() == "https" else 80
    return f"{parts.scheme.lower()}://{host}:{port}"


def _resolve_api_key_reference(key: str, setting: str) -> str:
    """Resolve a vision API key, expanding a whole-value ${VAR} reference."""
    if not key.startswith("${"):
        return key
    ref = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", key)
    if not ref:
        raise ValueError(f"{setting} requires a reference in the form ${{VAR}}")
    name = ref.group(1)
    value = os.environ.get(name, "")
    if not value.strip():
        raise ValueError(f"{setting} references unset or empty environment variable {name}")
    return value


@dataclass(frozen=True)
class VisionEndpoint:
    """One resolved vision backend: provider, base URL, model, and request extras."""

    provider: str
    base_url: str
    model: str
    api_key: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict)
    summary: bool = False


@dataclass
class VisionConfig:
    """Vision-language model settings. Hosts may subclass it to add their own fields."""

    # "ollama", "openai", "openai-compatible", "anthropic", "gemini", "workers-ai",
    # a host-provided local provider, "disabled"
    provider: str = "ollama"
    # Workers AI: the account's .../ai/run URL or a proxy; the model name is appended.
    base_url: str = DEFAULT_OLLAMA_URL
    model: str = DEFAULT_VISION_MODEL
    api_key: str = ""
    keep_alive: str = "30m"
    timeout_seconds: float = 75.0
    max_tokens: int = 220
    reasoning_max_tokens: int = 2048  # Retry budget when reasoning uses up max_tokens (0 disables)
    num_ctx: int = 4096
    max_image_side: int = 960
    max_frames: int = 3
    frame_layout: str = "separate"  # "separate" | "strip" | "hybrid"
    custom_prompt: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict)
    # Optional separate backend for on-demand AI Summaries (Protect RequestAI).
    # When every summary_* setting is empty, summaries use the main provider
    # above, exactly as before. A summary_* value overrides only its own field;
    # the rest fall back to the main provider's settings.
    summary_provider: str = ""
    summary_base_url: str = ""
    summary_model: str = ""
    summary_api_key: str = ""
    summary_extra_body: dict[str, Any] = field(default_factory=dict)
    reasoning_first: bool = False
    language: str = ""
    multimodal_content_order: str = "text-first"  # "text-first" | "image-first"
    structured_output: str = "json_object"  # "json_object" | "json_schema" | "none"
    allowed_cameras: list[str] = field(default_factory=list)

    def allows_camera(self, camera_id: str | None) -> bool:
        return camera_allowed(self.allowed_cameras, camera_id)

    @property
    def captions_enabled(self) -> bool:
        return self.provider.lower() != "disabled" and bool(self.model)

    @property
    def localized_description_language(self) -> str:
        """Return the configured language, or an empty string for default English behavior."""
        language = (self.language or "").strip()
        return "" if language.casefold() in {"english", "en"} else language


    def resolved_api_key(self) -> str:
        return _resolve_api_key_reference(str(self.api_key), "vision.api_key")

    @property
    def summary_configured(self) -> bool:
        """Whether any summary_* override is set (summaries then use a separate backend)."""
        return bool(
            (self.summary_provider or "").strip()
            or (self.summary_base_url or "").strip()
            or (self.summary_model or "").strip()
            or (self.summary_api_key or "").strip()
            or self.summary_extra_body
        )

    def _summary_inherits_key(self) -> bool:
        """Whether an omitted summary key may reuse the main key.

        Only when the summary backend is the same provider on the same
        origin as the main backend. A second server never inherits the
        caption key, even when it serves the same provider.
        """
        provider = (self.summary_provider or "").strip().lower() or self.provider.strip().lower()
        if provider != self.provider.strip().lower():
            return False
        summary_url = (self.summary_base_url or "").strip() or self.base_url
        return vision_origin(summary_url) == vision_origin(self.base_url)

    def resolved_summary_api_key(self) -> str:
        """Resolve the summary API key (${VAR} refs supported).

        An explicitly set summary key always wins. An omitted one reuses
        the main key only for the same provider and origin; a keyless
        second server gets no key at all.
        """
        if (self.summary_api_key or "").strip():
            return _resolve_api_key_reference(
                str(self.summary_api_key), "vision.summary_api_key"
            )
        if self._summary_inherits_key():
            return _resolve_api_key_reference(str(self.api_key), "vision.summary_api_key")
        return ""

    def endpoint(self, *, summary_only: bool) -> VisionEndpoint:
        """Resolve the backend for a caption (main) or an on-demand summary.

        Without any summary_* setting this is the main provider, exactly as
        before. With summary settings, summaries resolve to the summary
        backend; captions always use the main backend.
        """
        if not summary_only or not self.summary_configured:
            return VisionEndpoint(
                provider=self.provider,
                base_url=self.base_url,
                model=self.model,
                api_key=str(self.api_key),
                extra_body=self.extra_body,
            )
        provider = (self.summary_provider or "").strip().lower() or self.provider
        if (self.summary_api_key or "").strip():
            api_key = str(self.summary_api_key)
        elif self._summary_inherits_key():
            api_key = str(self.api_key)
        else:
            api_key = ""
        return VisionEndpoint(
            provider=provider,
            base_url=(self.summary_base_url or "").strip() or self.base_url,
            model=(self.summary_model or "").strip() or self.model,
            api_key=api_key,
            extra_body=self.summary_extra_body,
            summary=True,
        )


@dataclass
class CropConfig:
    """Detail close-ups cut around small tracked subjects."""

    enabled: bool = True
    detail_size: int = 384  # Output side of each square close-up
    detail_padding: float = 3.0  # Close-up side as a multiple of the subject's longest side


@dataclass
class WildlifeConfig:
    """Zero-shot species gates for an optional multimodal embedder."""

    enabled: bool = True
    min_score: float = 0.25
    min_background_margin: float = 0.04
    min_species_margin: float = 0.02
    cache_dir: str | os.PathLike[str] | None = None


@dataclass
class DetectorConfig:
    """Which object detector fills in boxes for frames that arrive without them."""

    kind: str = "none"  # "none" | "motion_diff" | host adapters such as "yolox"
    min_confidence: float = 0.3
    # motion_diff: per-pixel luma change and the smallest moving area (fraction of the frame)
    diff_threshold: int = 25
    min_area: float = 0.0005
    # An animal-triggered event whose detector finds no animal gets a second pass over 2x2
    # overlapping tiles of each frame at least this many pixels on its long side (0 turns it off),
    # so a small animal in a 4K frame is not lost to the detector's downscaling.
    tile_min_side: int = 1280
    tile_overlap: float = 0.15
    # At most this many frames are tiled, those nearest the middle of the frames the model sees
    # (0 turns tiling off). Each costs four more detector passes.
    tile_max_frames: int = 2


@dataclass
class EngineConfig:
    """Everything :func:`keystone_perception.pipeline.analyze_event` reads."""

    vision: VisionConfig = field(default_factory=VisionConfig)
    crops: CropConfig = field(default_factory=CropConfig)
    wildlife: WildlifeConfig = field(default_factory=WildlifeConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)


LANGUAGE_NAMES = {
    "de": "German", "es": "Spanish", "fr": "French", "it": "Italian", "ja": "Japanese",
    "ko": "Korean", "nl": "Dutch", "pt": "Portuguese", "ru": "Russian", "zh": "Chinese",
}


def caption_language(language: str) -> str:
    """A request language ("fr", "pt-BR", "French") as a prompt language name, or "" for English."""
    value = language.strip()
    if value.casefold() in {"", "en", "english"} or value.casefold().startswith("en-"):
        return ""
    return LANGUAGE_NAMES.get(value.casefold().replace("_", "-").split("-")[0], value)
