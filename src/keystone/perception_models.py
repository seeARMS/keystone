"""Keystone's local YOLOX and CLIP models for the keystone-perception HTTP server.

Registered as the ``keystone_perception.local_models`` entry point, so
``python -m keystone_perception.server`` offers the ``yolox`` detector and ``clip`` embedder
when it runs from a Keystone install with ``PERCEPTION_MODEL_DIR`` set. Weights download on first
use and are checked against Keystone's pinned SHA-256 digests.

Optional environment variables size the models for the host:

``PERCEPTION_YOLOX_VARIANT``
    ``yolox_tiny``, ``yolox_s``, ``yolox_m`` (default) or ``yolox_l``.
``PERCEPTION_ORT_THREADS``
    ONNX Runtime intra-op threads for each model (default 2).
``PERCEPTION_ORT_SPINNING``
    ``0`` stops idle ONNX Runtime threads from busy-waiting, which suits a CPU quota of one or two
    cores. It defaults to ``0`` with one thread and ``1`` otherwise.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from keystone_perception.onnx_adapters import ClipOnnxEmbedder, YoloxOnnxDetector

from .aiport_detector import YOLOX_URLS, YoloxDetector
from .config import AiPortConfig, EmbeddingsConfig
from .embedder import CLIP_DIM
from .embedder import ClipOnnxEmbedder as KeystoneClip

DEFAULT_ORT_THREADS = 2
_BOOLEANS = {"1": True, "true": True, "yes": True, "on": True, "0": False, "false": False, "no": False, "off": False}


def _runtime_settings(env: Mapping[str, str]) -> tuple[str, int, bool]:
    """The YOLOX variant, ORT threads and ORT spinning that ``env`` asks for."""
    variant = env.get("PERCEPTION_YOLOX_VARIANT", "").strip() or AiPortConfig.detector_variant
    if variant not in YOLOX_URLS:
        raise ValueError(f"PERCEPTION_YOLOX_VARIANT must be one of {sorted(YOLOX_URLS)} (got {variant!r})")
    raw = env.get("PERCEPTION_ORT_THREADS", "").strip()
    if raw and not (raw.isdigit() and int(raw) >= 1):
        raise ValueError(f"PERCEPTION_ORT_THREADS must be a positive integer (got {raw!r})")
    threads = int(raw or DEFAULT_ORT_THREADS)
    raw = env.get("PERCEPTION_ORT_SPINNING", "").strip().lower()
    if raw and raw not in _BOOLEANS:
        raise ValueError(f"PERCEPTION_ORT_SPINNING must be 0 or 1 (got {raw!r})")
    return variant, threads, _BOOLEANS[raw] if raw else threads > 1


def local_models(
    model_dir: Path, *, cache_dir: Path | None = None, env: Mapping[str, str] = os.environ
) -> dict[str, dict[str, Callable[[], Any]]]:
    """Factories for the server's ``yolox`` detector and ``clip`` embedder under ``model_dir``."""
    variant, threads, spinning = _runtime_settings(env)

    def yolox() -> YoloxOnnxDetector:
        return YoloxOnnxDetector(YoloxDetector(
            model_dir=model_dir / "yolox", variant=variant, threads=threads, allow_spinning=spinning,
            cache_dir=cache_dir,
        ))

    def clip() -> ClipOnnxEmbedder:
        # int8 CLIP keeps a perception container small.
        config = EmbeddingsConfig(
            model_dir=str(model_dir / "clip"), quantization="int8", lazy_text_model=True, threads=threads
        )
        model = KeystoneClip(config, cache_dir=cache_dir, allow_spinning=spinning)
        return ClipOnnxEmbedder(model, dimensions=CLIP_DIM)

    return {"detectors": {"yolox": yolox}, "embedders": {"clip": clip}}
