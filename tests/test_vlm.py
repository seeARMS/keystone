"""Tests for VLM compact prompts, non-empty attributes, and strip/hybrid frame layouts."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from keystone.config import Config, VisionConfig, load_config
from keystone.vlm import (
    _JSON_SCHEMA,
    _SUMMARY_SYSTEM_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    NAME_RULES,
    VisionClient,
    make_frame_strip,
    normalize_frame_layout,
    parse_vision_output,
)


def _jpeg(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _decode_b64_image(b64: str) -> Image.Image:
    raw = base64.b64decode(b64)
    img = Image.open(BytesIO(raw))
    img.load()
    return img


# ---------------------------------------------------------------------------
# Config & validation
# ---------------------------------------------------------------------------


def test_vision_frame_layout_config_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    assert cfg.vision.frame_layout == "separate"

    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\n"
        "device:\n  advertise_ip: 127.0.0.1\n"
        "vision:\n  frame_layout: hybrid\n",
        encoding="utf-8",
    )
    assert load_config(yml).vision.frame_layout == "hybrid"

    monkeypatch.setenv("KEYSTONE_VISION_FRAME_LAYOUT", "strip")
    assert load_config(yml).vision.frame_layout == "strip"

    with pytest.raises(ValueError, match="vision.frame_layout"):
        normalize_frame_layout("collage")


# ---------------------------------------------------------------------------
# Compact system prompt & schema compatibility
# ---------------------------------------------------------------------------


def test_compact_prompt_rules_and_schema_compatibility():
    # Preserves NAME_RULES verbatim and core accuracy/motion rules
    assert NAME_RULES.strip() in DEFAULT_SYSTEM_PROMPT
    assert NAME_RULES.strip() in _SUMMARY_SYSTEM_PROMPT
    assert "chronological frames" in DEFAULT_SYSTEM_PROMPT
    assert "Model Y" not in DEFAULT_SYSTEM_PROMPT
    assert "compact single-line JSON" in DEFAULT_SYSTEM_PROMPT
    assert "omit empty keys" in DEFAULT_SYSTEM_PROMPT.lower()
    # Tighter than original (2042 chars / 308 words -> ~34% fewer chars, ~40% fewer words)
    assert len(DEFAULT_SYSTEM_PROMPT) < 1450
    assert len(DEFAULT_SYSTEM_PROMPT.split()) < 215

    # All 6 attributes remain optional in _JSON_SCHEMA (none required)
    attr_schema = _JSON_SCHEMA["properties"]["attributes"]
    assert set(attr_schema["properties"]) == {
        "vehicle_color",
        "vehicle_make",
        "vehicle_type",
        "clothing",
        "accessories",
        "carrier",
    }
    assert "required" not in attr_schema
    assert _JSON_SCHEMA["required"] == ["description", "tags"]

    # parse_vision_output accepts sparse attributes, empty {}, or omitted attributes
    sparse = parse_vision_output(
        '{"description":"Silver Ford truck pulling out.","tags":["silver","ford","truck"],'
        '"attributes":{"vehicle_color":"silver","vehicle_make":"Ford","vehicle_type":"pickup truck"}}'
    )
    assert sparse.description == "Silver Ford truck pulling out."
    assert sparse.attributes == {
        "vehicle_color": "silver",
        "vehicle_make": "Ford",
        "vehicle_type": "pickup truck",
    }

    no_attrs = parse_vision_output('{"description":"Brown dog running.","tags":["dog"]}')
    assert no_attrs.attributes == {}

    empty_attrs = parse_vision_output(
        '{"description":"Brown dog running.","tags":["dog"],"attributes":{"vehicle_color":""}}'
    )
    assert empty_attrs.attributes == {}
    assert empty_attrs.subjects is None
    assert empty_attrs.animals is None
    assert empty_attrs.vehicle_interaction is None

    # Structured subjects, animals, and vehicle_interaction are parsed and validated
    structured = parse_vision_output(
        '{"description":"Deer crosses driveway.","tags":["deer"],'
        '"subjects":["animal","invalid","ANIMAL"],"animals":["Deer","  "],'
        '"vehicle_interaction":"none"}'
    )
    assert structured.subjects == ["animal"]
    assert structured.animals == ["deer"]
    assert structured.vehicle_interaction == "none"

    empty_scene = parse_vision_output(
        '{"description":"Quiet driveway.","tags":[],"subjects":[],"animals":[],"vehicle_interaction":"invalid"}'
    )
    assert empty_scene.subjects == []
    assert empty_scene.animals == []
    assert empty_scene.vehicle_interaction is None

    # Non-empty invalid subjects (e.g. ["deer"]) degrade to None instead of empty-scene []
    invalid_subjects = parse_vision_output(
        '{"description":"Deer on driveway.","tags":["deer"],"subjects":["deer"]}'
    )
    assert invalid_subjects.subjects is None


# ---------------------------------------------------------------------------
# make_frame_strip
# ---------------------------------------------------------------------------


def test_make_frame_strip_layout_and_badges():
    f1 = _jpeg((1280, 720), (220, 40, 40))  # red
    f2 = _jpeg((1280, 720), (40, 220, 40))  # green
    f3 = _jpeg((1280, 720), (40, 40, 220))  # blue

    strip_bytes = make_frame_strip([f1, f2, f3], tile_width=448, gap=2)
    with Image.open(BytesIO(strip_bytes)) as img:
        img.load()
        assert img.mode == "RGB"
        # 3 tiles of 448x252 + two 2px separators = 1348 x 252
        assert img.size == (448 * 3 + 4, 252)
        arr = np.asarray(img)
        # Center of each panel preserves its source frame color
        assert arr[126, 224, 0] > 180 and arr[126, 224, 1] < 80
        assert arr[126, 450 + 224, 1] > 180 and arr[126, 450 + 224, 0] < 80
        assert arr[126, 900 + 224, 2] > 180 and arr[126, 900 + 224, 0] < 80
        # Top-left corner of each panel has a dark/white badge contrasting with background
        badge_patch = arr[2:24, 2:34]
        assert int(badge_patch.min()) < 40 and int(badge_patch.max()) > 200

    # Small frames are not upscaled
    tiny_strip = make_frame_strip([_jpeg((64, 36), (100, 100, 100)), _jpeg((64, 36), (150, 150, 150))], tile_width=512)
    with Image.open(BytesIO(tiny_strip)) as small:
        assert small.size == (64 * 2 + 2, 36)

    with pytest.raises(ValueError):
        make_frame_strip([])


# ---------------------------------------------------------------------------
# VisionClient.describe across separate, strip, and hybrid layouts
# ---------------------------------------------------------------------------


async def test_vision_client_frame_layouts(monkeypatch: pytest.MonkeyPatch):
    f1 = _jpeg((1280, 720), (220, 40, 40))
    f2 = _jpeg((1280, 720), (40, 220, 40))  # middle keyframe (green)
    f3 = _jpeg((1280, 720), (40, 40, 220))
    offsets = [2.0, 3.0, 4.0]

    captured: list[dict[str, Any]] = []

    async def fake_ollama(
        self: VisionClient,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        schema: Any = None,
        max_tokens: int | None = None,
    ) -> str:
        captured.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "b64_images": b64_images,
                "schema": schema,
            }
        )
        return '{"description":"White SUV pulling into the driveway.","tags":["white","suv"]}'

    monkeypatch.setattr(VisionClient, "_call_ollama", fake_ollama)

    # 1. separate (default): 3 individual full-res JPEGs
    c_sep = VisionClient(VisionConfig(max_frames=3, max_image_side=960, frame_layout="separate"))
    await c_sep.describe([f1, f2, f3], frame_offsets_s=offsets)
    assert len(captured[-1]["b64_images"]) == 3
    assert _decode_b64_image(captured[-1]["b64_images"][0]).size == (960, 540)
    assert "Frame 1 at t=0.0s, Frame 2 at t=+1.0s, Frame 3 at t=+2.0s" in captured[-1]["user_prompt"]

    # 2. strip: 1 horizontal composite JPEG at tile_width=min(512, max_image_side)
    c_strip = VisionClient(VisionConfig(max_frames=3, max_image_side=960, frame_layout="strip"))
    await c_strip.describe([f1, f2, f3], frame_offsets_s=offsets)
    assert len(captured[-1]["b64_images"]) == 1
    strip_img = _decode_b64_image(captured[-1]["b64_images"][0])
    assert strip_img.size == (512 * 3 + 4, 288)
    assert "F1 at t=0.0s, F2 at t=+1.0s, F3 at t=+2.0s" in captured[-1]["user_prompt"]

    # 3. hybrid: 2 images — Image 1 = 448px motion strip, Image 2 = sharp 960px middle keyframe
    c_hyb = VisionClient(VisionConfig(max_frames=3, max_image_side=960, frame_layout="hybrid"))
    await c_hyb.describe([f1, f2, f3], frame_offsets_s=offsets)
    assert len(captured[-1]["b64_images"]) == 2
    hyb_strip = _decode_b64_image(captured[-1]["b64_images"][0])
    hyb_key = _decode_b64_image(captured[-1]["b64_images"][1])
    assert hyb_strip.size == (448 * 3 + 4, 252)
    assert hyb_key.size == (960, 540)
    # Keyframe must be the middle (green) frame
    center_rgb = np.asarray(hyb_key)[270, 480]
    assert center_rgb[1] > 180 and center_rgb[0] < 80 and center_rgb[2] < 80
    assert "Image 1 is a horizontal strip" in captured[-1]["user_prompt"]
    assert "Image 2 is the high-resolution keyframe (F2)" in captured[-1]["user_prompt"]

    # 4. Single frame with hybrid/strip sends 1 single full-res image (no duplicate)
    await c_hyb.describe([f2])
    assert len(captured[-1]["b64_images"]) == 1
    assert _decode_b64_image(captured[-1]["b64_images"][0]).size == (960, 540)

    # 5. summary_only ignores hybrid/strip and sends 1 <=640px frame
    await c_hyb.describe([f1, f2, f3], summary_only=True)
    assert len(captured[-1]["b64_images"]) == 1
    assert _decode_b64_image(captured[-1]["b64_images"][0]).size == (640, 360)
