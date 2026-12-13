"""Tests for VLM prompts, output parsing, frame layouts, and provider requests."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp import ServerDisconnectedError, web
from aiohttp.test_utils import TestServer
from PIL import Image

from keystone.app import KeystoneRuntime
from keystone.config import (
    CameraVisionOverride,
    Config,
    SavedVisionConfig,
    VisionConfig,
    load_config,
)
from keystone.ram_tags import RamTagVocabulary
from keystone.taxonomy import (
    AMBIGUOUS_VEHICLE_MAKES,
    PROTECT_VEHICLE_MAKES,
    VEHICLE_MAKE_ALIASES,
    VEHICLE_MAKES,
)
from keystone.vlm import (
    _JSON_SCHEMA,
    _SUMMARY_JSON_SCHEMA,
    _SUMMARY_SYSTEM_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    NAME_RULES,
    VisionClient,
    _openai_chat_urls,
    build_vehicles_line,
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
    vision = load_config(yml).vision
    assert vision.frame_layout == "hybrid"
    assert vision.extra_body == {}

    monkeypatch.setenv("KEYSTONE_VISION_FRAME_LAYOUT", "strip")
    assert load_config(yml).vision.frame_layout == "strip"

    with pytest.raises(ValueError, match="vision.frame_layout"):
        normalize_frame_layout("collage")


def test_vision_allowed_cameras_config_and_env(tmp_path, monkeypatch):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        'vision:\n  allowed_cameras: [" AA-bb ", "", "aa:BB", 123456]\n', encoding="utf-8",
    )
    vision = load_config(yml, use_env=False).vision
    assert vision.allowed_cameras == ["AA-bb", "123456"]
    assert vision.allows_camera("  aa:BB ")
    assert vision.allows_camera("123456")
    assert not vision.allows_camera("other")
    assert not vision.allows_camera(None)
    assert not vision.allows_camera("  ")

    yml.write_text('vision:\n  allowed_cameras: " Cam-one, CamTwo, camone "\n', encoding="utf-8")
    assert load_config(yml, use_env=False).vision.allowed_cameras == ["Cam-one", "CamTwo"]
    monkeypatch.setenv("KEYSTONE_VISION_ALLOWED_CAMERAS", " Cam-three,,CAM:Four,cam-three ")
    assert load_config(yml).vision.allowed_cameras == ["Cam-three", "CAM:Four"]


@pytest.mark.parametrize("value", ["true", "123456", "[false]", "[1.5]", "[null]", "{camera: true}"])
def test_vision_allowed_cameras_rejects_invalid_entries(tmp_path, value):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(f"vision:\n  allowed_cameras: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"vision\.allowed_cameras"):
        load_config(yml, use_env=False)


def test_vision_allowed_cameras_defaults_and_separator_only_ids(tmp_path):
    yml = tmp_path / "cfg.yaml"
    yml.write_text("vision:\n  allowed_cameras: null\n", encoding="utf-8")
    vision = load_config(yml, use_env=False).vision
    assert vision.allowed_cameras == []
    assert vision.allows_camera(None)
    assert vision.allows_camera("any")

    yml.write_text('vision:\n  allowed_cameras: ["-:-"]\n', encoding="utf-8")
    vision = load_config(yml, use_env=False).vision
    assert not vision.allows_camera(" -:- ")
    assert not vision.allows_camera("")
    assert not vision.allows_camera("any")


def test_vision_extra_body_config(tmp_path: Path):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\n"
        "device:\n  advertise_ip: 192.0.2.10\n"
        "vision:\n  provider: openai-compatible\n  extra_body:\n"
        "    chat_template_kwargs: {enable_thinking: false}\n"
        "    reasoning_effort: none\n"
        "    response_format: null\n",
        encoding="utf-8",
    )
    assert load_config(yml).vision.extra_body == {
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "response_format": None,
    }


def test_vision_openai_request_options_config_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    defaults = VisionConfig()
    assert defaults.multimodal_content_order == "text-first"
    assert defaults.structured_output == "json_object"

    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        "device:\n  advertise_ip: 192.0.2.10\n"
        "vision:\n  multimodal_content_order: ' IMAGE-FIRST '\n"
        "  structured_output: ' JSON_SCHEMA '\n",
        encoding="utf-8",
    )
    vision = load_config(yml, use_env=False).vision
    assert vision.multimodal_content_order == "image-first"
    assert vision.structured_output == "json_schema"

    monkeypatch.setenv("KEYSTONE_VISION_MULTIMODAL_CONTENT_ORDER", " TEXT-FIRST ")
    monkeypatch.setenv("KEYSTONE_VISION_STRUCTURED_OUTPUT", " NONE ")
    vision = load_config(yml).vision
    assert vision.multimodal_content_order == "text-first"
    assert vision.structured_output == "none"


@pytest.mark.parametrize(
    ("option", "value"), [("multimodal_content_order", "sideways"), ("structured_output", "yaml")]
)
def test_vision_invalid_openai_request_option(tmp_path: Path, option: str, value: str):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"device:\n  advertise_ip: 192.0.2.10\nvision:\n  {option}: {value}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=rf"vision\.{option}"):
        load_config(yml, use_env=False)


def test_vision_language_config_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        "device:\n  advertise_ip: 192.0.2.10\nvision:\n  language: French\n",
        encoding="utf-8",
    )
    assert load_config(yml, use_env=False).vision.language == "French"

    monkeypatch.setenv("KEYSTONE_VISION_LANGUAGE", "Spanish")
    assert load_config(yml).vision.language == "Spanish"

    yml.write_text(
        "device:\n  advertise_ip: 192.0.2.10\nvision:\n  language: no\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="vision.language must be text"):
        load_config(yml, use_env=False)


@pytest.mark.parametrize("value", ["[]", "false", "0", "'invalid'", "null"])
def test_vision_extra_body_requires_mapping(tmp_path: Path, value: str):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(f"vision:\n  extra_body: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"vision\.extra_body must be a mapping"):
        load_config(yml)


# ---------------------------------------------------------------------------
# Compact system prompt & schema compatibility
# ---------------------------------------------------------------------------


def test_vehicle_motion_and_occupant_guidance():
    assert "If a vehicle changes position, describe its motion" in DEFAULT_SYSTEM_PROMPT
    assert "Say parked only if stationary across all frames" in DEFAULT_SYSTEM_PROMPT
    assert "Do not guess parked vs moving from a single still" in _SUMMARY_SYSTEM_PROMPT
    for prompt in (DEFAULT_SYSTEM_PROMPT, _SUMMARY_SYSTEM_PROMPT):
        assert "Mention occupants only if visible" in prompt
        assert 'empty, unoccupied, or say "no occupants"' in prompt
        assert "Never infer absence through windows or panels" in prompt
    assert "occupant (visible in/entering/exiting)" in DEFAULT_SYSTEM_PROMPT
    assert set(_JSON_SCHEMA["properties"]["vehicle_interaction"]["enum"]) == {"occupant", "passing", "none"}


def test_compact_prompt_rules_and_schema_compatibility():
    # Preserves NAME_RULES verbatim and core accuracy/motion rules
    assert NAME_RULES.strip() in DEFAULT_SYSTEM_PROMPT
    assert NAME_RULES.strip() in _SUMMARY_SYSTEM_PROMPT
    assert all("Alex" not in prompt for prompt in (NAME_RULES, DEFAULT_SYSTEM_PROMPT, _SUMMARY_SYSTEM_PROMPT))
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

    # Car makes appear in the prompt only as a rule, never as examples a small model can copy.
    assert not any(make in DEFAULT_SYSTEM_PROMPT for make in ("Tesla", "Toyota", "Ford"))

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


@pytest.mark.parametrize(
    ("description", "tags", "make", "kept_tags", "kept_make"),
    [
        # Issue #143: no make in the sentence, so the make tags and attribute are dropped.
        ("A blue car drives past parked cars.", ["blue", "car", "ford", "blue ford"], "Toyota", ["blue", "car"], None),
        # Named makes, including possessives and multi-word values, survive.
        ("A red Tesla's door opens.", ["red", "tesla", "car"], "Tesla", ["red", "tesla", "car"], "Tesla"),
        ("Silver Ford pickup pulls out.", ["ford", "pickup"], "Ford F-150", ["ford", "pickup"], "Ford F-150"),
        # A short name in the sentence grounds the full name, and the reverse.
        ("A Chevy truck drives past.", ["chevy", "chevrolet"], "Chevrolet", ["chevy", "chevrolet"], "Chevrolet"),
        ("A white Volkswagen van parks.", ["vw", "volkswagen"], "VW", ["vw", "volkswagen"], "VW"),
        # Only makes need support: other tags and unlisted words are left alone.
        ("A van parks.", ["white", "delivery", "ups"], None, ["white", "delivery", "ups"], None),
        # Every make Protect can tag is checked, with or without a vehicle_make.
        ("A black sedan waits.", ["sedan", "cadillac"], "Cadillac", ["sedan"], None),
        ("A blue car passes.", ["car", "cadillac"], None, ["car"], None),
        # Protect writes two-word makes as one word.
        ("A green Land Rover parks.", ["landrover"], "Land Rover", ["landrover"], "Land Rover"),
        ("A green SUV parks.", ["suv", "landrover"], "Land Rover", ["suv"], None),
        # A make that is also a word must be written as a name; the word alone is no make.
        ("A jaguar walks beside a blue car.", ["jaguar", "car"], "Jaguar", ["jaguar", "car"], None),
        ("A mini van and a smart car park.", ["van"], "Smart", ["van"], None),
        ("A green Jaguar sedan parks.", ["jaguar", "sedan"], "Jaguar", ["jaguar", "sedan"], "Jaguar"),
        ("A white RAM 1500 pickup idles.", ["ram", "pickup"], "Ram", ["ram", "pickup"], "Ram"),
        # An unrecognised make must be named in full, not share a word or two.
        ("A brick wall runs beside a blue car.", ["car", "great wall"], "Great Wall", ["car"], None),
        ("A blue car passes.", ["car"], "not a blue car", ["car"], None),
        ("A Great Wall pickup parks.", ["great wall"], "Great Wall", ["great wall"], "Great Wall"),
        # Accents fold, so "Škoda" names "Skoda" and the reverse.
        ("A white Škoda parks.", ["skoda"], "Skoda", ["skoda"], "Skoda"),
        ("A Citroen van parks.", ["citroën"], "Citroën", ["citroën"], "Citroën"),
        # A body type shared with the sentence doesn't support the make in front of it.
        ("A silver SUV passes.", ["suv"], "Ford SUV", ["suv"], None),
        ("A silver SUV passes.", ["suv"], "Polestar SUV", ["suv"], None),
    ],
)
def test_parse_drops_vehicle_makes_the_description_does_not_name(description, tags, make, kept_tags, kept_make):
    attributes = {"vehicle_color": "blue"} | ({"vehicle_make": make} if make else {})
    result = parse_vision_output(json.dumps({"description": description, "tags": tags, "attributes": attributes}))

    assert result.tags == kept_tags
    assert result.attributes.get("vehicle_make") == kept_make
    assert result.attributes["vehicle_color"] == "blue"


@pytest.mark.parametrize(
    ("description", "english", "kept_tags", "kept_make"),
    [
        # A localized description has no English words to check makes against; neither has an empty one.
        ("青い車が通り過ぎる。", False, ["ford", "car"], "Ford"),
        ("", True, ["ford", "car"], "Ford"),
        # Checked as English, it names no make.
        ("青い車が通り過ぎる。", True, ["car"], None),
    ],
)
def test_parse_keeps_makes_it_cannot_check(description, english, kept_tags, kept_make):
    answer = {"description": description, "tags": ["ford", "car"], "attributes": {"vehicle_make": "Ford"}}
    result = parse_vision_output(json.dumps(answer), description_is_english=english)

    assert result.tags == kept_tags
    assert result.attributes.get("vehicle_make") == kept_make


def test_parse_keeps_make_words_but_not_vehicle_make_without_a_vehicle():
    answer = {"description": "A ram grazes.", "tags": ["ram", "sheep"], "subjects": ["animal"]}
    result = parse_vision_output(json.dumps(answer | {"attributes": {"vehicle_make": "Ram"}}))

    # "ram" is a sheep here, and a vehicle_make on its own is no evidence of a vehicle.
    assert result.tags == ["ram", "sheep"]
    assert "vehicle_make" not in result.attributes

    # Unambiguous make tags are still dropped on non-vehicle scenes when unnamed in the caption,
    # while ambiguous words like "ram" on a sheep caption remain untouched.
    dog_answer = {
        "description": "A dog plays in the yard.",
        "tags": ["dog", "ford", "blue ford", "cadillac"],
        "subjects": ["animal"],
    }
    assert parse_vision_output(json.dumps(dog_answer)).tags == ["dog"]
    sheep_answer = {"description": "A sheep grazes.", "tags": ["ram", "sheep"], "subjects": ["animal"]}
    assert parse_vision_output(json.dumps(sheep_answer)).tags == ["ram", "sheep"]


def test_protect_vehicle_makes_are_protect_tags():
    vocab = RamTagVocabulary().tags
    assert not PROTECT_VEHICLE_MAKES - (VEHICLE_MAKES | VEHICLE_MAKE_ALIASES) - vocab
    assert AMBIGUOUS_VEHICLE_MAKES <= PROTECT_VEHICLE_MAKES


async def test_describe_keeps_makes_beside_a_localized_description(monkeypatch: pytest.MonkeyPatch):
    async def fake_ollama(self: VisionClient, *_args: Any, **_kwargs: Any) -> str:
        return json.dumps(
            {"description": "白いトヨタが駐車する。", "tags": ["toyota"], "attributes": {"vehicle_make": "Toyota"}}
        )

    monkeypatch.setattr(VisionClient, "_call_ollama", fake_ollama)
    result = await VisionClient(VisionConfig(language="Japanese")).describe([_jpeg((32, 32), (0, 0, 0))])

    assert result.tags == ["toyota"]
    assert result.attributes["vehicle_make"] == "Toyota"


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        '<think>{"description":"This is the draft."}</think>',
        "<think>First line.\nSecond line.</think>\n",
        "<THINK>First block.</ThInK><think>Another block.</think>\n",
    ],
)
@pytest.mark.parametrize("fenced", [False, True])
def test_parse_vision_output_with_optional_thinking(prefix: str, fenced: bool):
    answer = '{"description":"Dog crosses the driveway.","tags":["Dog"]}'
    if fenced:
        answer = f"```json\n{answer}\n```"
    result = parse_vision_output(prefix + answer)
    assert result.description == "Dog crosses the driveway."
    assert result.tags == ["dog"]


def test_parse_vision_output_plain_text_after_thinking():
    result = parse_vision_output("<think>Check the frames.</think>\nDog crosses\n the driveway.")
    assert result.description == "Dog crosses the driveway."
    assert result.tags == []


def test_parse_vision_output_preserves_literal_think_in_valid_json():
    result = parse_vision_output('{"description":"A sign reads <think>.","tags":["sign"]}')
    assert result.description == "A sign reads <think>."
    assert result.tags == ["sign"]


@pytest.mark.parametrize(
    "output",
    [
        " ",
        '<think>Partial thought.\n{"description":"Unfinished draft."}',
        "<think>Only reasoning.</think>\n",
        "```\n<think>Truncated inside a fence.",
    ],
)
def test_parse_vision_output_requires_content_after_stripping_thinking(output: str):
    with pytest.raises(ValueError, match="^Vision model returned empty output$"):
        parse_vision_output(output)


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
        endpoint: Any = None,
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


_DEFAULT_ANSWER = "<think>Check the frames.</think>Dog crosses the driveway."
Reply = int | dict[str, Any] | tuple[int, dict[str, Any]] | None


@contextlib.asynccontextmanager
async def _vision_server(
    provider: str, route: str, base_path: str, default_reply: dict[str, Any]
) -> AsyncIterator[tuple[VisionClient, list[Reply], list[dict[str, Any]]]]:
    # Queued replies: an HTTP status, a JSON body, (status, body), or None to disconnect.
    replies: list[Reply] = []
    payloads: list[dict[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        payloads.append(await request.json())
        reply = replies.pop(0) if replies else 200
        if reply is None:
            transport = request.transport
            assert transport is not None
            transport.close()
            return web.Response()
        if reply == 200:
            reply = default_reply
        if isinstance(reply, dict):
            return web.json_response(reply)
        if isinstance(reply, tuple):
            return web.json_response(reply[1], status=reply[0])
        return web.Response(status=reply, text="Request rejected")

    app = web.Application()
    app.router.add_post(route, handler)
    async with TestServer(app) as server:
        client = VisionClient(VisionConfig(provider=provider, base_url=str(server.make_url(base_path))))
        try:
            yield client, replies, payloads
        finally:
            await client.close()


_SERVERS = {
    "openai": (
        "openai-compatible",
        "/v1/chat/completions",
        "/v1",
        {"choices": [{"message": {"content": _DEFAULT_ANSWER}}]},
    ),
    "ollama": (
        "ollama",
        "/api/chat",
        "",
        {"message": {"content": _DEFAULT_ANSWER}, "done": True, "done_reason": "stop"},
    ),
    "anthropic": (
        "anthropic",
        "/v1/messages",
        "",
        {"content": [{"type": "text", "text": "Dog crosses the driveway."}], "stop_reason": "end_turn"},
    ),
}


@pytest.fixture
async def openai_server() -> AsyncIterator[tuple[VisionClient, list[Reply], list[dict[str, Any]]]]:
    async with _vision_server(*_SERVERS["openai"]) as server:
        yield server


@pytest.fixture
async def vision_server(request) -> AsyncIterator[tuple[VisionClient, list[Reply], list[dict[str, Any]]]]:
    async with _vision_server(*_SERVERS[request.param]) as server:
        yield server


@pytest.mark.parametrize("vision_server", ["openai", "ollama"], indirect=True)
async def test_vision_retries_post_after_disconnect(vision_server):
    client, replies, payloads = vision_server
    replies.append(None)

    result = await client.describe([_jpeg((32, 32), (0, 0, 0))])

    assert result.description == "Dog crosses the driveway."
    assert len(payloads) == 2


async def test_vision_raises_after_second_disconnect(openai_server):
    client, replies, payloads = openai_server
    replies.extend([None, None])

    with pytest.raises(ServerDisconnectedError):
        await client.describe([_jpeg((32, 32), (0, 0, 0))])

    assert len(payloads) == 2


@pytest.mark.parametrize(
    ("vehicles", "expected"),
    [
        (None, ""),
        ([], ""),
        (["  ", "\t"], ""),
        (
            ["  White   pickup ", " \t ", "Delivery\nvan"],
            "Known vehicles: White pickup; Delivery van. Use the label naturally for that vehicle only; "
            "do not name any person unless listed under 'Known people'.",
        ),
    ],
)
def test_build_vehicles_line(vehicles, expected):
    assert build_vehicles_line(vehicles) == expected


@pytest.mark.parametrize("vision_server", ["ollama"], indirect=True)
@pytest.mark.parametrize("summary_only", [False, True], ids=["caption", "summary"])
@pytest.mark.parametrize("people", [None, ["Maya (identified by face recognition)"]], ids=["vehicle-only", "mixed"])
async def test_vision_keeps_vehicle_labels_separate_from_people(vision_server, summary_only, people):
    client, _, payloads = vision_server
    await client.describe(
        [_jpeg((32, 32), (0, 0, 0))],
        summary_only=summary_only,
        people=people,
        vehicles=["White pickup (vehicle identified by license plate ABC123)"],
        focus_objects=["person"],
        hint="Loading bay",
    )

    lines = payloads[0]["messages"][1]["content"].splitlines()
    vehicle_line = (
        "Known vehicles: White pickup (vehicle identified by license plate ABC123). "
        "Use the label naturally for that vehicle only; do not name any person unless listed under 'Known people'."
    )
    assert [line for line in lines if line.startswith("Known vehicles:")] == [vehicle_line]
    vehicle_index = lines.index(vehicle_line)
    assert vehicle_index < lines.index("Context: Loading bay")
    assert lines[vehicle_index + 1].startswith("Check the frames for a possible person")
    people_lines = [line for line in lines if line.startswith("Known people:")]
    if people:
        assert people_lines == [
            "Known people: Maya (identified by face recognition). Use the name naturally as the subject "
            "(e.g. 'NAME walks to the door') for that person; do not name anyone else."
        ]
        assert lines[vehicle_index - 1] == people_lines[0]
    else:
        assert people_lines == []


@pytest.mark.parametrize("provider", ["ollama", "openai", "openai-compatible", "anthropic"])
async def test_vision_allowed_cameras_applies_before_image_preparation_and_request(provider):
    from keystone.vlm import CameraNotAllowedError

    server_key = "openai" if provider == "openai-compatible" else provider
    _, route, base_path, reply = _SERVERS[server_key]
    async with _vision_server(provider, route, base_path, reply) as (client, _, payloads):
        client.config.allowed_cameras = ["AA-BB"]
        with pytest.raises(CameraNotAllowedError):
            await client.describe([b"invalid jpeg"], camera_id="denied")
        with pytest.raises(CameraNotAllowedError):
            await client.describe([b"invalid jpeg"])
        with pytest.raises(ValueError, match="At least one image"):
            await client.describe([])
        assert payloads == []

        images = [_jpeg((32, 32), (0, 0, 0))]
        assert (await client.describe(images, camera_id=" aa:bb ")).description == "Dog crosses the driveway."
        client.config.allowed_cameras = []
        assert (await client.describe(images)).description == "Dog crosses the driveway."
        assert len(payloads) == 2


@pytest.mark.parametrize(
    ("custom_prompt", "summary_only", "base_prompt"),
    [
        pytest.param("", False, DEFAULT_SYSTEM_PROMPT, id="default"),
        pytest.param("  Custom camera instructions.  ", False, "Custom camera instructions.", id="custom"),
        pytest.param("Custom camera instructions.", True, _SUMMARY_SYSTEM_PROMPT, id="summary"),
    ],
)
@pytest.mark.parametrize(
    ("language", "localized"),
    [("", False), ("English", False), ("en", False), ("  ENGLISH\t", False), ("  French ", True)],
)
async def test_description_language_prompts(
    openai_server, custom_prompt, summary_only, base_prompt, language, localized,
):
    client, _, payloads = openai_server
    client.config.language = language
    client.config.custom_prompt = custom_prompt
    await client.describe([_jpeg((32, 32), (0, 0, 0))], hint="Loading bay", summary_only=summary_only)

    suffix = ""
    if localized:
        suffix = "\nWrite the description value in French."
        if not summary_only:
            suffix += (
                " Keep JSON keys, tags, subjects, animals, vehicle_interaction, "
                "and attribute values in lowercase English."
            )
    assert payloads[0]["messages"][0]["content"] == base_prompt + suffix
    user_text = payloads[0]["messages"][1]["content"][0]["text"]
    _, context, instruction = user_text.partition("\nContext: Loading bay")
    assert context
    if localized and not summary_only:
        assert "in French" in instruction and "lowercase English" in instruction
    else:
        assert instruction == ""


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://api.openai.com", "https://api.openai.com/v1/chat/completions"),
        ("http://192.0.2.10:1234/", "http://192.0.2.10:1234/v1/chat/completions"),
        ("https://example.org/v1", "https://example.org/v1/chat/completions"),
        ("https://example.org/v1/", "https://example.org/v1/chat/completions"),
        ("https://example.org/v2", "https://example.org/v2/chat/completions"),
        ("https://example.org/v4/", "https://example.org/v4/chat/completions"),
        ("https://example.org/api/openai", "https://example.org/api/openai/chat/completions"),
        ("https://example.org/proxy/v1", "https://example.org/proxy/v1/chat/completions"),
        ("https://example.org/chat/completions", "https://example.org/chat/completions"),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        (
            "https://example.org/api/openai/?api-version=2#fragment",
            "https://example.org/api/openai/chat/completions?api-version=2",
        ),
        (
            "https://example.org/api/openai/chat/completions/?api-version=2",
            "https://example.org/api/openai/chat/completions?api-version=2",
        ),
    ],
)
def test_openai_chat_url(base_url: str, expected: str):
    url, _ = _openai_chat_urls(base_url)
    assert url == expected


@pytest.mark.parametrize("provider", ["openai", "openai-compatible"])
@pytest.mark.parametrize("summary_only", [False, True])
async def test_openai_describe_uses_custom_api_path(provider, summary_only):
    _, _, _, reply = _SERVERS["openai"]
    async with _vision_server(
        provider, "/v1beta/openai/chat/completions", "/v1beta/openai/", reply
    ) as (client, _, payloads):
        result = await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=summary_only)

    assert result.description == "Dog crosses the driveway."
    assert len(payloads) == 1


@pytest.mark.parametrize(
    ("status", "legacy_status"), [(404, 200), (404, 404), (429, 200), (500, 200)]
)
async def test_openai_legacy_proxy_path_fallback(status, legacy_status):
    primary = "/proxy/chat/completions"
    legacy = "/proxy/v1/chat/completions"
    requests: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        requests.append(request.path_qs)
        response_status = status if request.path == primary else legacy_status
        if response_status == 200:
            return web.json_response(_SERVERS["openai"][-1])
        return web.Response(status=response_status, text=request.path)

    app = web.Application()
    app.router.add_post(primary, handler)
    app.router.add_post(legacy, handler)
    async with TestServer(app) as server:
        client = VisionClient(
            VisionConfig(
                provider="openai-compatible",
                base_url=str(server.make_url("/proxy?api-version=2")),
            )
        )
        images = [_jpeg((32, 32), (0, 0, 0))]
        try:
            if status == 404 and legacy_status == 200:
                assert (await client.describe(images)).description == "Dog crosses the driveway."
                await client.describe(images, summary_only=True)
                expected_paths = [primary, legacy, legacy]
            else:
                with pytest.raises(RuntimeError, match=f"HTTP {status}: {primary}"):
                    await client.describe(images)
                expected_paths = [primary, legacy] if status == 404 else [primary]
            assert requests == [f"{path}?api-version=2" for path in expected_paths]
        finally:
            await client.close()


@pytest.mark.parametrize("frame_count", [1, 3])
async def test_openai_image_first_preserves_frames_and_prompts(openai_server, frame_count):
    client, _, payloads = openai_server
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    images = [_jpeg((32, 32), color) for color in colors[:frame_count]]
    context = {
        "frame_offsets_s": [0.0, 1.25, 2.5][:frame_count],
        "hint": "Front door. Related sighting at Side Gate.",
        "people": ["Alex (identified by face recognition)"],
    }

    await client.describe(images, **context)
    client.config.multimodal_content_order = "image-first"
    await client.describe(images, **context)

    default, image_first = payloads
    assert image_first["messages"][0] == default["messages"][0]
    default_content = default["messages"][1]["content"]
    content = image_first["messages"][1]["content"]
    assert [part["type"] for part in content] == ["image_url"] * frame_count + ["text"]
    assert content == default_content[1:] + default_content[:1]
    assert image_first["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    ("summary_only", "schema"), [(False, _JSON_SCHEMA), (True, _SUMMARY_JSON_SCHEMA)]
)
async def test_openai_json_schema_matches_caption_type(openai_server, summary_only, schema):
    client, _, payloads = openai_server
    client.config.structured_output = "json_schema"

    await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=summary_only)

    (request,) = payloads
    assert request["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "keystone_caption", "schema": schema},
    }


@pytest.mark.parametrize(
    ("mode", "extra_body", "expected"),
    [
        ("none", {}, None),
        ("json_schema", {"response_format": None}, None),
        ("json_schema", {"response_format": {"type": "text"}}, {"type": "text"}),
        ("none", {"response_format": {"type": "json_object"}}, {"type": "json_object"}),
    ],
)
async def test_openai_structured_output_and_extra_body_precedence(openai_server, mode, extra_body, expected):
    client, _, payloads = openai_server
    client.config.structured_output = mode
    client.config.extra_body = extra_body

    await client.describe([_jpeg((32, 32), (0, 0, 0))])

    (request,) = payloads
    if expected is None:
        assert "response_format" not in request
    else:
        assert request["response_format"] == expected


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("provider", ["openai", "openai-compatible"])
@pytest.mark.parametrize("structured_output", ["json_object", "json_schema"])
async def test_openai_retries_and_caches_response_format_rejection(
    openai_server, caplog, status, provider, structured_output
):
    client, statuses, payloads = openai_server
    client.config.provider = provider
    client.config.structured_output = structured_output
    statuses.append(status)
    images = [_jpeg((32, 32), (0, 0, 0))]

    assert (await client.describe(images)).description == "Dog crosses the driveway."
    assert (await client.describe(images)).description == "Dog crosses the driveway."
    await client.describe(images, summary_only=True)

    first, retry, next_request, summary = payloads
    response_format = first.pop("response_format")
    assert response_format["type"] == structured_output
    if structured_output == "json_schema":
        assert response_format["json_schema"]["schema"] == _JSON_SCHEMA
        # The event schema's rejection says nothing about the summary schema.
        assert summary["response_format"]["json_schema"]["schema"] == _SUMMARY_JSON_SCHEMA
    else:
        assert response_format == {"type": "json_object"}
        assert "response_format" not in summary
    assert first == retry == next_request
    assert caplog.messages.count(
        f"OpenAI-compatible HTTP {status}; retrying without response_format"
    ) == 1


@pytest.mark.parametrize("status", [404, 429, 500])
async def test_openai_does_not_retry_other_statuses(openai_server, status):
    client, statuses, payloads = openai_server
    statuses.append(status)

    with pytest.raises(RuntimeError, match=f"OpenAI-compatible HTTP {status}: Request rejected"):
        await client._call_openai("System", "User", ["aW1hZ2U="])
    (request,) = payloads
    assert request["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("status", [401, 403])
async def test_vision_auth_failure_and_recovery(tmp_path, monkeypatch, status):
    monkeypatch.setenv("CAPTION_KEY", "example-token")
    monkeypatch.delenv("KEYSTONE_VISION_API_KEY", raising=False)
    path = tmp_path / "config.yaml"
    path.write_text(
        f"state_dir: {tmp_path}\n"
        "vision:\n  provider: openai-compatible\n  api_key: ${CAPTION_KEY}\n"
    )
    cfg = load_config(path)
    headers = []

    async def handler(request):
        headers.append(request.headers.get("Authorization"))
        if len(headers) == 1:
            return web.Response(status=status, text="rejected example-token")
        return web.json_response(_completion({"content": "A dog."}))

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    async with TestServer(app) as server:
        cfg.vision.base_url = str(server.make_url("/v1"))
        runtime = KeystoneRuntime(cfg)
        try:
            images = [_jpeg((32, 32), (0, 0, 0))]
            with pytest.raises(RuntimeError, match="check vision.api_key") as exc:
                await runtime.vision.describe(images)
            vision = runtime.get_status()["vision"]
            assert vision["ready"] is False
            assert vision["lastError"] == str(exc.value)
            assert "example-token" not in str(vision)
            assert cfg.vision.api_key == "${CAPTION_KEY}"
            await runtime.vision.describe(images)
            vision = runtime.get_status()["vision"]
            assert vision["ready"] is True
            assert vision["lastError"] is None
            assert headers == ["Bearer example-token"] * 2
        finally:
            await runtime.vision.close()
            runtime.history.close()


@pytest.mark.parametrize("vision_server", ["ollama"], indirect=True)
async def test_ollama_proxy_auth_failure_and_recovery(vision_server):
    client, replies, _ = vision_server
    replies.append(401)
    images = [_jpeg((32, 32), (0, 0, 0))]
    with pytest.raises(RuntimeError, match="Ollama HTTP 401") as exc:
        await client.describe(images)
    assert client.auth_error == str(exc.value)
    await client.describe(images)
    assert client.auth_error is None


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_vision_api_key_reference_fails_at_startup(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("CAPTION_KEY", raising=False)
    else:
        monkeypatch.setenv("CAPTION_KEY", value)
    with pytest.raises(ValueError, match=r"vision.api_key.*CAPTION_KEY"):
        VisionClient(VisionConfig(provider="openai-compatible", api_key="${CAPTION_KEY}"))


async def test_openai_raises_if_response_format_retry_is_rejected(openai_server):
    client, statuses, payloads = openai_server
    statuses.extend([400, 422, 200])

    with pytest.raises(RuntimeError, match="OpenAI-compatible HTTP 422: Request rejected"):
        await client._call_openai("System", "User", ["aW1hZ2U="])
    # A failed retry must not permanently disable response_format for later jobs.
    await client._call_openai("System", "User", ["aW1hZ2U="])
    first, retry, next_request = payloads
    assert "response_format" in first
    assert "response_format" not in retry
    assert next_request["response_format"] == {"type": "json_object"}


async def test_openai_merges_extra_body_and_protects_model_and_messages(openai_server):
    client, _, payloads = openai_server
    client.config.model = "vision-model"
    client.config.extra_body = {
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "temperature": 0.25,
        "model": "other-model",
        "messages": [],
        "max_tokens": 999,
        "stream": True,
        "response_format": {"type": "text"},
    }

    await client._call_openai("System", "User", ["aW1hZ2U="], max_tokens=100)

    (request,) = payloads
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert request["reasoning_effort"] == "none"
    assert request["temperature"] == 0.25
    assert request["response_format"] == {"type": "text"}
    assert request["model"] == "vision-model"
    assert request["max_tokens"] == 100
    assert "stream" not in request
    assert request["messages"] == [
        {"role": "system", "content": "System"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "User"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aW1hZ2U="}},
            ],
        },
    ]


async def test_openai_null_response_format_omits_field_without_retrying(openai_server):
    client, statuses, payloads = openai_server
    client.config.extra_body = {"response_format": None}
    statuses.append(400)

    with pytest.raises(RuntimeError, match="OpenAI-compatible HTTP 400: Request rejected"):
        await client._call_openai("System", "User", ["aW1hZ2U="])
    (request,) = payloads
    assert "response_format" not in request


def _completion(message: dict[str, Any], finish_reason: str = "stop", **extra: Any) -> dict[str, Any]:
    return {"choices": [{"message": message, "finish_reason": finish_reason}], **extra}


_REASONING_TRUNCATIONS = {
    "reasoning_content": _completion({"content": "", "reasoning_content": "The dog"}, "length"),
    "reasoning": _completion({"content": None, "reasoning": "The dog"}, "length"),
    "reasoning_tokens": _completion(
        {"content": ""},
        "length",
        usage={"completion_tokens": 220, "completion_tokens_details": {"reasoning_tokens": 220}},
    ),
    "thinking_part": _completion(
        {"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "The dog"}]}]},
        "length",
    ),
    "unclosed_think_tag": _completion({"content": "<think>The dog"}, "length"),
}


@pytest.mark.parametrize("truncation", list(_REASONING_TRUNCATIONS))
async def test_openai_retries_reasoning_truncation_with_reasoning_budget(
    openai_server, caplog, truncation
):
    client, replies, payloads = openai_server
    replies.append(_REASONING_TRUNCATIONS[truncation])
    images = [_jpeg((32, 32), (0, 0, 0))]

    assert (await client.describe(images)).description == "Dog crosses the driveway."
    assert (await client.describe(images, summary_only=True)).description == "Dog crosses the driveway."
    client.config.model = "other-model"
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [payload["max_tokens"] for payload in payloads] == [220, 2048, 2048, 220]
    assert caplog.messages.count(
        "Vision model qwen3.5:9b spent max_tokens=220 on reasoning; retrying with 2048"
    ) == 1


async def test_openai_raises_clear_error_when_reasoning_exhausts_retry_budget(openai_server):
    client, replies, payloads = openai_server
    replies.extend([_REASONING_TRUNCATIONS["reasoning_content"]] * 2)

    with pytest.raises(RuntimeError, match="spent its max_tokens=2048 budget on reasoning"):
        await client.describe([_jpeg((32, 32), (0, 0, 0))])
    assert [payload["max_tokens"] for payload in payloads] == [220, 2048]


@pytest.mark.parametrize("summary_only", [True, False])
async def test_reasoning_first_uses_configured_budget_on_first_image(openai_server, summary_only):
    client, _, payloads = openai_server
    client.config.reasoning_first = True
    client.config.reasoning_max_tokens = 6144
    await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=summary_only)
    assert [p["max_tokens"] for p in payloads] == [6144]


async def test_openai_reasoning_retry_can_be_disabled(openai_server):
    client, replies, payloads = openai_server
    client.config.reasoning_max_tokens = 0
    replies.append(_REASONING_TRUNCATIONS["reasoning_content"])

    with pytest.raises(RuntimeError, match="spent its max_tokens=220 budget on reasoning"):
        await client.describe([_jpeg((32, 32), (0, 0, 0))])
    assert len(payloads) == 1


async def test_openai_does_not_retry_length_without_reasoning(openai_server):
    client, replies, payloads = openai_server
    replies.append(_completion({"content": "Dog crosses the"}, "length"))

    assert (await client.describe([_jpeg((32, 32), (0, 0, 0))])).description == "Dog crosses the"
    assert len(payloads) == 1


async def test_openai_keeps_complete_answer_despite_reasoning_length(openai_server):
    client, replies, payloads = openai_server
    replies.append(
        _completion({"content": '{"description":"Dog crosses."}', "reasoning_content": "A dog"}, "length")
    )

    assert (await client.describe([_jpeg((32, 32), (0, 0, 0))])).description == "Dog crosses."
    assert len(payloads) == 1


async def test_openai_rejected_reasoning_retry_keeps_original_budget(openai_server):
    client, replies, payloads = openai_server
    # The retry is rejected with and without response_format.
    replies.extend([_REASONING_TRUNCATIONS["reasoning_content"], 400, 400])
    images = [_jpeg((32, 32), (0, 0, 0))]

    with pytest.raises(RuntimeError, match="HTTP 400"):
        await client.describe(images)
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [payload["max_tokens"] for payload in payloads] == [220, 2048, 2048, 220]


async def test_openai_raises_when_reasoning_retry_cuts_off_json(openai_server):
    client, replies, payloads = openai_server
    replies.extend(
        [
            _REASONING_TRUNCATIONS["reasoning_content"],
            _completion({"content": '{"description":"Dog cr', "reasoning_content": "The dog"}, "length"),
        ]
    )
    images = [_jpeg((32, 32), (0, 0, 0))]

    with pytest.raises(RuntimeError, match="spent its max_tokens=2048 budget on reasoning"):
        await client.describe(images)
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [payload["max_tokens"] for payload in payloads] == [220, 2048, 2048]


async def test_openai_raises_when_answer_cuts_off_json_without_reasoning(openai_server):
    client, replies, payloads = openai_server
    replies.append(_completion({"content": '```json\n{"description":"Dog cr'}, "length"))

    with pytest.raises(RuntimeError, match="max_tokens=220 budget before finishing its answer"):
        await client.describe([_jpeg((32, 32), (0, 0, 0))])
    assert len(payloads) == 1


async def test_openai_reads_text_parts_and_skips_thinking_parts(openai_server):
    client, replies, payloads = openai_server
    replies.append(
        _completion(
            {
                "content": [
                    {"type": "thinking", "thinking": [{"type": "text", "text": "A dog?"}]},
                    {"type": "text", "text": "Dog crosses "},
                    {"type": "text", "text": "the driveway."},
                ]
            }
        )
    )

    assert (await client.describe([_jpeg((32, 32), (0, 0, 0))])).description == "Dog crosses the driveway."
    assert len(payloads) == 1


def _budget(payload: dict[str, Any]) -> int:
    for key in ("max_tokens", "max_completion_tokens"):
        if key in payload:
            return payload[key]
    return payload["options"]["num_predict"]


def _rejected(param: str, message: str) -> tuple[int, dict[str, Any]]:
    return 400, {"error": {"message": message, "type": "invalid_request_error", "param": param}}


_MAX_TOKENS_REJECTED = _rejected(
    "max_tokens",
    "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
)
_TEMPERATURE_REJECTED = _rejected(
    "temperature", "Unsupported value: 'temperature' does not support 0 with this model."
)


async def test_openai_adopts_parameters_reasoning_models_require(openai_server, caplog):
    client, replies, payloads = openai_server
    replies.extend([_MAX_TOKENS_REJECTED, _TEMPERATURE_REJECTED])
    images = [_jpeg((32, 32), (0, 0, 0))]

    assert (await client.describe(images)).description == "Dog crosses the driveway."
    assert (await client.describe(images)).description == "Dog crosses the driveway."
    client.config.model = "other-model"
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [sorted(set(p) & {"max_tokens", "max_completion_tokens", "temperature"}) for p in payloads] == [
        ["max_tokens", "temperature"],
        ["max_completion_tokens", "temperature"],
        ["max_completion_tokens"],
        ["max_completion_tokens"],
        ["max_tokens", "temperature"],
    ]
    assert all(p["response_format"] == {"type": "json_object"} for p in payloads)
    assert caplog.messages.count("OpenAI-compatible HTTP 400; retrying with max_completion_tokens") == 1
    assert caplog.messages.count("OpenAI-compatible HTTP 400; retrying with the default temperature") == 1


async def test_openai_reasoning_retry_reapplies_learned_fixes(openai_server):
    client, replies, payloads = openai_server
    replies.extend(
        [_MAX_TOKENS_REJECTED, _TEMPERATURE_REJECTED, 400, _REASONING_TRUNCATIONS["reasoning_tokens"]]
    )

    assert (await client.describe([_jpeg((32, 32), (0, 0, 0))])).description == "Dog crosses the driveway."

    assert [(_budget(p), sorted(set(p) - {"model", "messages"})) for p in payloads] == [
        (220, ["max_tokens", "response_format", "temperature"]),
        (220, ["max_completion_tokens", "response_format", "temperature"]),
        (220, ["max_completion_tokens", "response_format"]),
        (220, ["max_completion_tokens"]),
        (2048, ["max_completion_tokens"]),
    ]


@pytest.mark.parametrize(
    ("vision_server", "cut_off"),
    [
        ("openai", lambda text: _completion({"content": text}, "length")),
        ("ollama", lambda text: {"message": {"content": text}, "done": True, "done_reason": "length"}),
        ("anthropic", lambda text: {"content": [{"type": "text", "text": text}], "stop_reason": "max_tokens"}),
    ],
    ids=["openai", "ollama", "anthropic"],
    indirect=["vision_server"],
)
async def test_cut_off_json_raises_and_cut_off_text_is_kept(vision_server, cut_off):
    client, replies, payloads = vision_server
    replies.extend([cut_off('{"description":"Dog cr'), cut_off("Dog crosses the")])
    images = [_jpeg((32, 32), (0, 0, 0))]

    with pytest.raises(RuntimeError, match="max_tokens=220 budget before finishing its answer"):
        await client.describe(images)
    assert (await client.describe(images)).description == "Dog crosses the"
    assert len(payloads) == 2


@pytest.mark.parametrize(
    ("vision_server", "reply"),
    [
        ("ollama", {"message": {"content": "", "thinking": "The dog"}, "done_reason": "length"}),
        ("ollama", {"message": {"content": "<think>The dog"}, "done_reason": "length"}),
        ("anthropic", {"content": [{"type": "thinking", "thinking": "The dog"}], "stop_reason": "max_tokens"}),
    ],
    ids=["ollama-thinking", "ollama-think-tag", "anthropic-thinking"],
    indirect=["vision_server"],
)
async def test_reasoning_cut_off_retries_on_every_provider(vision_server, reply):
    client, replies, payloads = vision_server
    replies.append(reply)
    images = [_jpeg((32, 32), (0, 0, 0))]

    assert (await client.describe(images)).description == "Dog crosses the driveway."
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    assert [_budget(p) for p in payloads] == [220, 2048, 2048]


# ---------------------------------------------------------------------------
# Split vision providers: a separate backend for on-demand AI Summaries
# ---------------------------------------------------------------------------


def _summary_config_yaml(tmp_path: Path, vision_lines: str) -> Path:
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\ndevice:\n  advertise_ip: 192.0.2.10\nvision:\n{vision_lines}",
        encoding="utf-8",
    )
    return yml


def test_vision_summary_defaults_to_main_provider():
    vision = VisionConfig()
    assert vision.summary_provider == ""
    assert vision.summary_base_url == ""
    assert vision.summary_model == ""
    assert vision.summary_api_key == ""
    assert vision.summary_extra_body == {}
    assert not vision.summary_configured

    caption = vision.endpoint(summary_only=False)
    summary = vision.endpoint(summary_only=True)
    assert (caption.provider, caption.base_url, caption.model) == (
        vision.provider,
        vision.base_url,
        vision.model,
    )
    assert (summary.provider, summary.base_url, summary.model) == (
        vision.provider,
        vision.base_url,
        vision.model,
    )
    assert not summary.summary
    assert summary.extra_body == {}


def test_vision_summary_partial_override_inherits_main_settings():
    vision = VisionConfig(
        provider="ollama",
        base_url="http://127.0.0.1:11434",
        model="qwen3.5:9b",
        summary_model="gemma4:12b-mlx",
    )
    assert vision.summary_configured
    summary = vision.endpoint(summary_only=True)
    assert summary.provider == "ollama"
    assert summary.base_url == "http://127.0.0.1:11434"
    assert summary.model == "gemma4:12b-mlx"
    assert summary.summary
    caption = vision.endpoint(summary_only=False)
    assert caption.model == "qwen3.5:9b"
    assert not caption.summary


def test_vision_summary_config_yaml_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yml = _summary_config_yaml(
        tmp_path,
        "  provider: ollama\n"
        "  base_url: http://127.0.0.1:11434\n"
        "  model: qwen3.5:9b\n"
        "  summary_provider: openai-compatible\n"
        "  summary_base_url: http://192.0.2.20:1234/v1\n"
        "  summary_model: muse-glimmer\n",
    )
    vision = load_config(yml, use_env=False).vision
    assert vision.summary_provider == "openai-compatible"
    assert vision.summary_base_url == "http://192.0.2.20:1234/v1"
    assert vision.summary_model == "muse-glimmer"
    assert vision.endpoint(summary_only=True).model == "muse-glimmer"

    monkeypatch.setenv("KEYSTONE_VISION_SUMMARY_PROVIDER", "ollama")
    monkeypatch.setenv("KEYSTONE_VISION_SUMMARY_MODEL", "gemma4:12b-mlx")
    vision = load_config(yml).vision
    assert vision.summary_provider == "ollama"
    assert vision.summary_model == "gemma4:12b-mlx"
    assert vision.summary_base_url == "http://192.0.2.20:1234/v1"


def test_vision_summary_extra_body_config(tmp_path: Path):
    yml = _summary_config_yaml(
        tmp_path,
        "  provider: openai-compatible\n"
        "  summary_extra_body:\n"
        "    chat_template_kwargs: {enable_thinking: false}\n"
        "    reasoning_effort: none\n",
    )
    vision = load_config(yml, use_env=False).vision
    assert vision.summary_extra_body == {
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
    }
    assert vision.extra_body == {}
    assert vision.summary_configured


def test_vision_summary_extra_body_requires_mapping(tmp_path: Path):
    yml = _summary_config_yaml(tmp_path, '  summary_extra_body: "not-a-mapping"\n')
    with pytest.raises(ValueError, match="summary_extra_body must be a mapping"):
        load_config(yml, use_env=False)


def test_vision_summary_requires_base_url_when_provider_differs(tmp_path: Path):
    yml = _summary_config_yaml(
        tmp_path,
        "  provider: ollama\n  summary_provider: openai-compatible\n  summary_model: muse-glimmer\n",
    )
    with pytest.raises(ValueError, match="summary_base_url is required"):
        load_config(yml, use_env=False)

    yml = _summary_config_yaml(
        tmp_path,
        "  provider: ollama\n"
        "  summary_provider: openai-compatible\n"
        "  summary_base_url: http://192.0.2.20:1234/v1\n"
        "  summary_model: muse-glimmer\n",
    )
    assert load_config(yml, use_env=False).vision.summary_configured


@pytest.mark.parametrize("provider", ["disabled", "openvino", "bogus"])
def test_vision_summary_rejects_invalid_provider(tmp_path: Path, provider: str):
    yml = _summary_config_yaml(
        tmp_path,
        f"  summary_provider: {provider}\n"
        "  summary_base_url: http://192.0.2.20:1234/v1\n"
        "  summary_model: some-model\n",
    )
    with pytest.raises(ValueError, match="summary_provider"):
        load_config(yml, use_env=False)


def test_vision_summary_rejected_when_main_provider_disabled(tmp_path: Path):
    yml = _summary_config_yaml(tmp_path, "  provider: disabled\n  summary_model: gemma4:12b-mlx\n")
    with pytest.raises(ValueError, match="have no effect when vision.provider is disabled"):
        load_config(yml, use_env=False)


def test_vision_summary_rejected_when_main_is_openvino_without_remote(tmp_path: Path):
    yml = _summary_config_yaml(
        tmp_path, "  provider: openvino\n  summary_model: qwen3-vl-4b\n"
    )
    with pytest.raises(ValueError, match="cannot override the built-in openvino"):
        load_config(yml, use_env=False)


def test_vision_summary_api_key_reference_and_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KEYSTONE_TEST_MAIN_KEY", "test-main-key")
    monkeypatch.setenv("KEYSTONE_TEST_SUMMARY_KEY", "test-summary-key")
    vision = VisionConfig(
        api_key="${KEYSTONE_TEST_MAIN_KEY}", summary_api_key="${KEYSTONE_TEST_SUMMARY_KEY}"
    )
    assert vision.resolved_summary_api_key() == "test-summary-key"
    assert vision.resolved_api_key() == "test-main-key"

    fallback = VisionConfig(api_key="${KEYSTONE_TEST_MAIN_KEY}")
    assert fallback.resolved_summary_api_key() == "test-main-key"

    monkeypatch.delenv("KEYSTONE_TEST_SUMMARY_KEY")
    missing = VisionConfig(summary_api_key="${KEYSTONE_TEST_SUMMARY_KEY}")
    with pytest.raises(ValueError, match="summary_api_key references unset"):
        missing.resolved_summary_api_key()


async def test_complete_reasoning_retry_tracks_models_separately():
    client = VisionClient(
        VisionConfig(provider="openai-compatible", base_url="http://127.0.0.1:9")
    )

    def _send_factory():
        calls = {"n": 0}

        async def send(_budget: int):
            calls["n"] += 1
            if calls["n"] == 1:
                return "", "reasoning"
            return "done", None

        return send

    # Each model gets its own first attempt at the small budget plus one retry;
    # a reasoning retry for one model must not poison the other model's budget.
    assert await client._complete(_send_factory(), 10, "model-a") == "done"
    assert await client._complete(_send_factory(), 10, "model-b") == "done"


@contextlib.asynccontextmanager
async def _paired_servers(route: str, base_path: str, reply: dict[str, Any]):
    main_payloads: list[dict[str, Any]] = []
    summary_payloads: list[dict[str, Any]] = []

    def _handler(payloads: list[dict[str, Any]]):
        async def handle(request: web.Request) -> web.Response:
            payloads.append(await request.json())
            return web.json_response(reply)

        return handle

    main_app = web.Application()
    main_app.router.add_post(route, _handler(main_payloads))
    summary_app = web.Application()
    summary_app.router.add_post(route, _handler(summary_payloads))
    async with TestServer(main_app) as main_server, TestServer(summary_app) as summary_server:
        yield (
            str(main_server.make_url(base_path)),
            str(summary_server.make_url(base_path)),
            main_payloads,
            summary_payloads,
        )


async def test_describe_routes_summaries_to_summary_provider():
    reply = {"choices": [{"message": {"content": '{"description": "Dog crosses the driveway."}'}}]}
    async with _paired_servers("/v1/chat/completions", "/v1", reply) as servers:
        main_url, summary_url, main_payloads, summary_payloads = servers
        client = VisionClient(
            VisionConfig(
                provider="openai-compatible",
                base_url=main_url,
                model="main-model",
                summary_provider="openai-compatible",
                summary_base_url=summary_url,
                summary_model="summary-model",
                summary_extra_body={"reasoning_effort": "none"},
            )
        )
        try:
            await client.describe([_jpeg((32, 32), (0, 0, 0))])
            await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=True)
        finally:
            await client.close()

    (caption_request,) = main_payloads
    (summary_request,) = summary_payloads
    assert caption_request["model"] == "main-model"
    assert "reasoning_effort" not in caption_request
    assert summary_request["model"] == "summary-model"
    assert summary_request["reasoning_effort"] == "none"


async def test_describe_without_summary_config_uses_main_provider_for_summaries():
    reply = {"choices": [{"message": {"content": '{"description": "Dog crosses the driveway."}'}}]}
    async with _paired_servers("/v1/chat/completions", "/v1", reply) as servers:
        main_url, summary_url, main_payloads, summary_payloads = servers
        client = VisionClient(
            VisionConfig(provider="openai-compatible", base_url=main_url, model="main-model")
        )
        try:
            await client.describe([_jpeg((32, 32), (0, 0, 0))])
            await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=True)
        finally:
            await client.close()

    assert len(main_payloads) == 2
    assert summary_payloads == []
    assert all(request["model"] == "main-model" for request in main_payloads)


async def test_describe_routes_ollama_summaries_to_summary_model_and_keeps_think_off():
    reply = {
        "message": {"content": '{"description": "Dog crosses the driveway."}'},
        "done": True,
        "done_reason": "stop",
    }
    async with _paired_servers("/api/chat", "", reply) as servers:
        main_url, summary_url, main_payloads, summary_payloads = servers
        client = VisionClient(
            VisionConfig(
                provider="ollama",
                base_url=main_url,
                model="main-model",
                summary_provider="ollama",
                summary_base_url=summary_url,
                summary_model="summary-model",
            )
        )
        try:
            await client.describe([_jpeg((32, 32), (0, 0, 0))])
            await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=True)
        finally:
            await client.close()

    (caption_request,) = main_payloads
    (summary_request,) = summary_payloads
    assert caption_request["model"] == "main-model"
    assert caption_request["think"] is False
    assert summary_request["model"] == "summary-model"
    assert summary_request["think"] is False


async def test_summary_extra_body_does_not_override_model_or_messages():
    reply = {"choices": [{"message": {"content": '{"description": "Dog crosses the driveway."}'}}]}
    async with _paired_servers("/v1/chat/completions", "/v1", reply) as servers:
        main_url, summary_url, main_payloads, summary_payloads = servers
        client = VisionClient(
            VisionConfig(
                provider="openai-compatible",
                base_url=main_url,
                model="main-model",
                summary_provider="openai-compatible",
                summary_base_url=summary_url,
                summary_model="summary-model",
                summary_extra_body={
                    "model": "wrong-model",
                    "messages": [],
                    "reasoning_effort": "none",
                },
            )
        )
        try:
            await client.describe([_jpeg((32, 32), (0, 0, 0))], summary_only=True)
        finally:
            await client.close()

    assert main_payloads == []
    (summary_request,) = summary_payloads
    assert summary_request["model"] == "summary-model"
    assert summary_request["reasoning_effort"] == "none"
    assert [message["role"] for message in summary_request["messages"]] == ["system", "user"]


# ---------------------------------------------------------------------------
# Per-camera provider overrides: saved configs + per-camera routing
# ---------------------------------------------------------------------------


def _per_camera_yaml(tmp_path: Path, vision_lines: str) -> Path:
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\ndevice:\n  advertise_ip: 192.0.2.10\nvision:\n{vision_lines}",
        encoding="utf-8",
    )
    return yml


def _stacked_vision() -> VisionConfig:
    """Main ollama + summary openai-compatible + one saved config + one override."""
    return VisionConfig(
        provider="ollama",
        base_url="http://127.0.0.1:11434",
        model="qwen3.5:9b",
        api_key="main-key",
        extra_body={"shared": "main", "main_only": True},
        reasoning_first=False,
        reasoning_max_tokens=2048,
        max_tokens=220,
        timeout_seconds=75.0,
        summary_provider="openai-compatible",
        summary_base_url="http://192.0.2.20:1234/v1",
        summary_model="muse-glimmer",
        summary_api_key="summary-key",
        summary_extra_body={"shared": "summary", "summary_only": True},
        saved_configs=[
            SavedVisionConfig(
                id="printer",
                provider="anthropic",
                base_url="http://192.0.2.30/v1",
                model="claude-vision",
                api_key="saved-key",
                extra_body={"shared": "saved", "saved_only": True},
                reasoning_first=True,
                reasoning_max_tokens=4096,
                max_tokens=300,
                timeout_seconds=30.0,
            )
        ],
        camera_overrides={
            "cam-printer": CameraVisionOverride(
                config="printer",
                max_tokens=400,
                extra_body={"saved_only": False, "override_only": True},
            )
        },
    )


def test_per_camera_defaults_no_overrides():
    vision = VisionConfig()
    assert vision.saved_configs == []
    assert vision.camera_overrides == {}
    for summary_only in (False, True):
        endpoint = vision.endpoint(summary_only=summary_only, camera_id="any-camera")
        plain = vision.endpoint(summary_only=summary_only)
        assert endpoint == plain
        assert not endpoint.camera_override
        assert endpoint.camera_config_id is None
        assert endpoint.reasoning_first == vision.reasoning_first
        assert endpoint.reasoning_max_tokens == vision.reasoning_max_tokens
        assert endpoint.max_tokens == vision.max_tokens
        assert endpoint.timeout_seconds == vision.timeout_seconds
        assert not vision.summary_configured


def test_per_camera_config_yaml_and_parsing(tmp_path: Path):
    yml = _per_camera_yaml(
        tmp_path,
        "  provider: ollama\n"
        "  base_url: http://127.0.0.1:11434\n"
        "  model: qwen3.5:9b\n"
        "  saved_configs:\n"
        "    - id: local-fast\n"
        "      provider: ollama\n"
        "      base_url: http://127.0.0.1:11434\n"
        "      model: gemma4:12b-mlx\n"
        "      reasoning_max_tokens: 1024\n"
        "    - id: glimmer\n"
        "      provider: openai-compatible\n"
        "      base_url: http://192.0.2.20:1234/v1\n"
        "      model: muse-glimmer\n"
        "  camera_overrides:\n"
        "    cam-printer: glimmer\n"
        "    cam-entrance:\n"
        "      config: local-fast\n"
        "      max_tokens: 300\n",
    )
    vision = load_config(yml, use_env=False).vision
    assert [saved.id for saved in vision.saved_configs] == ["local-fast", "glimmer"]
    assert isinstance(vision.saved_configs[0], SavedVisionConfig)
    assert vision.saved_configs[0].reasoning_max_tokens == 1024
    assert vision.saved_configs[0].reasoning_first is None
    printer = vision.camera_overrides["cam-printer"]
    assert isinstance(printer, CameraVisionOverride)
    assert printer.config == "glimmer"
    assert printer.max_tokens is None
    assert vision.camera_overrides["cam-entrance"].config == "local-fast"
    assert vision.camera_overrides["cam-entrance"].max_tokens == 300
    # Camera ids match ignoring case, colons and hyphens, like allowed_cameras.
    assert vision.override_for_camera("CAM:PRINTER") is printer
    assert vision.override_for_camera("cam:entrance") is not None
    assert vision.override_for_camera("cam-other") is None
    assert vision.override_for_camera(None) is None
    assert vision.override_for_camera("  ") is None


def test_per_camera_resolution_precedence(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KEYSTONE_TEST_SAVED_KEY", "resolved-saved-key")
    vision = _stacked_vision()
    vision.saved_configs[0].api_key = "${KEYSTONE_TEST_SAVED_KEY}"

    caption = vision.endpoint(summary_only=False, camera_id="cam-printer")
    assert caption.provider == "anthropic"
    assert caption.base_url == "http://192.0.2.30/v1"
    assert caption.model == "claude-vision"
    assert caption.api_key == "resolved-saved-key"
    assert not caption.summary
    assert caption.camera_override
    assert caption.camera_config_id == "printer"
    # Per-camera param > saved config > main.
    assert caption.reasoning_first is True
    assert caption.reasoning_max_tokens == 4096
    assert caption.max_tokens == 400
    assert caption.timeout_seconds == 30.0

    summary = vision.endpoint(summary_only=True, camera_id="cam-printer")
    assert summary.provider == "anthropic"
    assert summary.model == "claude-vision"
    assert summary.summary
    assert summary.max_tokens == 400

    # A camera without an override keeps the workload route exactly.
    other_caption = vision.endpoint(summary_only=False, camera_id="cam-other")
    assert (other_caption.provider, other_caption.base_url, other_caption.model) == (
        "ollama",
        "http://127.0.0.1:11434",
        "qwen3.5:9b",
    )
    assert other_caption.api_key == "main-key"
    assert other_caption.max_tokens == 220
    other_summary = vision.endpoint(summary_only=True, camera_id="cam-other")
    assert (other_summary.provider, other_summary.model) == ("openai-compatible", "muse-glimmer")
    assert other_summary.api_key == "summary-key"

    # No camera id at all also keeps the workload route, even with overrides set.
    assert vision.endpoint(summary_only=False) == other_caption
    assert vision.endpoint(summary_only=True) == other_summary


def test_per_camera_saved_config_partial_inherits_workload():
    vision = VisionConfig(
        provider="ollama",
        base_url="http://127.0.0.1:11434",
        model="qwen3.5:9b",
        summary_provider="openai-compatible",
        summary_base_url="http://192.0.2.20:1234/v1",
        summary_model="muse-glimmer",
        saved_configs=[SavedVisionConfig(id="alt-model", model="gemma4:12b-mlx")],
        camera_overrides={"cam-x": CameraVisionOverride(config="alt-model")},
    )
    caption = vision.endpoint(summary_only=False, camera_id="cam-x")
    assert caption.provider == "ollama"
    assert caption.base_url == "http://127.0.0.1:11434"
    assert caption.model == "gemma4:12b-mlx"
    summary = vision.endpoint(summary_only=True, camera_id="cam-x")
    assert summary.provider == "openai-compatible"
    assert summary.base_url == "http://192.0.2.20:1234/v1"
    assert summary.model == "gemma4:12b-mlx"


def test_per_camera_params_only_override_keeps_workload_backend():
    vision = VisionConfig(
        provider="ollama",
        base_url="http://127.0.0.1:11434",
        model="qwen3.5:9b",
        summary_model="gemma4:12b-mlx",
        camera_overrides={
            "cam-printer": CameraVisionOverride(reasoning_first=True, max_tokens=300)
        },
    )
    caption = vision.endpoint(summary_only=False, camera_id="cam-printer")
    assert caption.provider == "ollama"
    assert caption.model == "qwen3.5:9b"
    assert caption.camera_override
    assert caption.camera_config_id is None
    assert caption.reasoning_first is True
    assert caption.max_tokens == 300
    assert caption.reasoning_max_tokens == vision.reasoning_max_tokens
    summary = vision.endpoint(summary_only=True, camera_id="cam-printer")
    assert summary.model == "gemma4:12b-mlx"
    assert summary.reasoning_first is True


def test_per_camera_extra_body_merges_layers():
    vision = _stacked_vision()
    caption = vision.endpoint(summary_only=False, camera_id="cam-printer")
    assert caption.extra_body == {
        "shared": "saved",
        "main_only": True,
        "saved_only": False,
        "override_only": True,
    }
    summary = vision.endpoint(summary_only=True, camera_id="cam-printer")
    # Summary workload starts from summary_extra_body (no main merge), then
    # saved and per-camera layers merge over it.
    assert summary.extra_body == {
        "shared": "saved",
        "summary_only": True,
        "saved_only": False,
        "override_only": True,
    }
    # Resolution must not mutate the configured dicts.
    assert vision.extra_body == {"shared": "main", "main_only": True}
    assert vision.summary_extra_body == {"shared": "summary", "summary_only": True}
    assert vision.saved_configs[0].extra_body == {"shared": "saved", "saved_only": True}


def test_per_camera_backwards_compat_without_overrides():
    vision = VisionConfig(
        provider="openai-compatible",
        base_url="http://192.0.2.20:1234/v1",
        model="main-model",
        api_key="main-key",
        extra_body={"effort": "main"},
        summary_provider="ollama",
        summary_base_url="http://127.0.0.1:11434",
        summary_model="summary-model",
        summary_api_key="summary-key",
        summary_extra_body={"effort": "summary"},
    )
    caption = vision.endpoint(summary_only=False)
    summary = vision.endpoint(summary_only=True)
    assert caption.extra_body == {"effort": "main"}
    assert summary.extra_body == {"effort": "summary"}
    assert caption.api_key == "main-key"
    assert summary.api_key == "summary-key"
    assert caption.reasoning_first is False
    assert caption.max_tokens == vision.max_tokens
    assert summary.timeout_seconds == vision.timeout_seconds


def test_per_camera_endpoint_unknown_config_id_raises():
    vision = VisionConfig(camera_overrides={"cam-x": {"config": "nope"}})
    with pytest.raises(ValueError, match="unknown saved config id"):
        vision.endpoint(summary_only=False, camera_id="cam-x")


@pytest.mark.parametrize(
    ("vision_lines", "match"),
    [
        (
            "  saved_configs:\n    - id: only\n      provider: ollama\n"
            "  camera_overrides:\n    cam-x:\n      config: missing\n",
            "unknown saved config id",
        ),
        (
            "  saved_configs:\n"
            "    - id: dup\n      provider: ollama\n"
            "    - id: dup\n      provider: ollama\n",
            "duplicate id",
        ),
        (
            "  saved_configs:\n    - id: bad id\n      provider: ollama\n",
            "must be a slug",
        ),
        (
            "  saved_configs:\n    - id: bad\n      provider: openvino\n",
            "must be one of",
        ),
        (
            "  saved_configs:\n    - id: bad\n      provider: disabled\n",
            "must be one of",
        ),
        (
            "  saved_configs:\n    - id: bad\n      provider: bogus\n",
            "must be one of",
        ),
        (
            "  saved_configs:\n    - id: remote\n      provider: openai-compatible\n"
            "  camera_overrides:\n    cam-x: remote\n",
            "base_url is required",
        ),
        (
            "  saved_configs:\n    - id: ok\n      provider: ollama\n"
            "  camera_overrides:\n    'AA:BB': ok\n    'aa-bb': ok\n",
            "duplicate camera id",
        ),
        (
            "  saved_configs:\n    - id: ok\n      provider: ollama\n      surprise: 1\n",
            "unknown key",
        ),
        (
            "  saved_configs:\n    - id: ok\n      provider: ollama\n"
            "  camera_overrides:\n    cam-x:\n      config: ok\n      surprise: 1\n",
            "unknown key",
        ),
        (
            "  saved_configs:\n    - id: ok\n      provider: ollama\n      extra_body: nope\n",
            "must be a mapping",
        ),
        (
            "  provider: disabled\n"
            "  saved_configs:\n    - id: ok\n      provider: ollama\n"
            "      base_url: http://127.0.0.1:11434\n"
            "  camera_overrides:\n    cam-x: ok\n",
            "have no effect when vision.provider is disabled",
        ),
        (
            "  saved_configs:\n    - id: ok\n      provider: ollama\n      max_tokens: 0\n",
            "must be positive",
        ),
        (
            "  saved_configs:\n    - id: ok\n      provider: ollama\n"
            "      reasoning_max_tokens: -1\n",
            "must be at least 0",
        ),
        (
            "  saved_configs:\n    - id: ok\n      provider: ollama\n      timeout_seconds: 0\n",
            "must be positive",
        ),
        (
            "  saved_configs:\n    - id: ok\n      provider: ollama\n"
            "      reasoning_first: maybe\n",
            "must be a boolean",
        ),
        (
            "  saved_configs:\n    - id: ok\n      provider: ollama\n"
            "  camera_overrides:\n    cam-x:\n      config: ok\n      max_tokens: many\n",
            "must be an integer",
        ),
    ],
)
def test_per_camera_validation_failures(tmp_path: Path, vision_lines: str, match: str):
    yml = _per_camera_yaml(tmp_path, vision_lines)
    with pytest.raises(ValueError, match=match):
        load_config(yml, use_env=False)


def test_per_camera_api_key_reference_unset_raises_without_leak(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("KEYSTONE_TEST_MISSING_KEY", raising=False)
    vision = VisionConfig(
        saved_configs=[
            SavedVisionConfig(
                id="keyed",
                provider="openai-compatible",
                base_url="http://192.0.2.20:1234/v1",
                model="m",
                api_key="${KEYSTONE_TEST_MISSING_KEY}",
            )
        ],
        camera_overrides={"cam-x": CameraVisionOverride(config="keyed")},
    )
    with pytest.raises(ValueError, match="references unset") as excinfo:
        vision.endpoint(summary_only=False, camera_id="cam-x")
    assert "KEYSTONE_TEST_MISSING_KEY" in str(excinfo.value)


def test_per_camera_secret_never_in_repr_or_errors():
    secret = "sk-test-SECRETVALUE-123"
    vision = VisionConfig(
        saved_configs=[
            SavedVisionConfig(
                id="keyed",
                provider="openai-compatible",
                base_url="http://192.0.2.20:1234/v1",
                model="m",
                api_key=secret,
            )
        ],
        camera_overrides={"cam-x": CameraVisionOverride(config="keyed")},
    )
    assert secret not in repr(vision.saved_configs[0])
    assert secret not in repr(vision)
    endpoint = vision.endpoint(summary_only=False, camera_id="cam-x")
    assert endpoint.api_key == secret
    assert secret not in repr(endpoint)
    # A validation error on another camera must not echo the key either.
    bad = VisionConfig(
        saved_configs=[SavedVisionConfig(id="keyed", provider="ollama", api_key=secret)],
        camera_overrides={"cam-x": {"config": "missing"}},
    )
    with pytest.raises(ValueError) as excinfo:
        bad.endpoint(summary_only=False, camera_id="cam-x")
    assert secret not in str(excinfo.value)


def test_per_camera_key_resolved_lazily_at_client_init(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KEYSTONE_TEST_MISSING_KEY", raising=False)
    vision = VisionConfig(
        provider="ollama",
        saved_configs=[
            SavedVisionConfig(
                id="keyed",
                provider="openai-compatible",
                base_url="http://192.0.2.20:1234/v1",
                model="m",
                api_key="${KEYSTONE_TEST_MISSING_KEY}",
            )
        ],
        camera_overrides={"cam-x": CameraVisionOverride(config="keyed")},
    )
    # Client construction does not resolve per-camera keys; first use does.
    VisionClient(vision)
    with pytest.raises(ValueError, match="references unset"):
        vision.endpoint(summary_only=False, camera_id="cam-x")


def _warning_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


def test_per_camera_summary_reasoning_guard_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.WARNING)
    yml = _per_camera_yaml(
        tmp_path,
        "  provider: openai-compatible\n"
        "  base_url: http://192.0.2.20:1234/v1\n"
        "  model: main-model\n"
        "  reasoning_first: true\n"
        "  summary_model: summary-model\n",
    )
    load_config(yml, use_env=False)
    assert any("15-second" in message for message in _warning_messages(caplog))


def test_per_camera_summary_reasoning_guard_camera_route(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.WARNING)
    yml = _per_camera_yaml(
        tmp_path,
        "  provider: ollama\n"
        "  base_url: http://127.0.0.1:11434\n"
        "  model: qwen3.5:9b\n"
        "  saved_configs:\n"
        "    - id: thinker\n"
        "      provider: openai-compatible\n"
        "      base_url: http://192.0.2.20:1234/v1\n"
        "      model: thinker-model\n"
        "      reasoning_first: true\n"
        "  camera_overrides:\n"
        "    cam-printer: thinker\n",
    )
    load_config(yml, use_env=False)
    messages = _warning_messages(caplog)
    assert any("cam-printer" in message and "15-second" in message for message in messages)


@pytest.mark.parametrize(
    "extra_body_lines",
    [
        "      extra_body:\n        reasoning_effort: none\n",
        "      extra_body:\n        chat_template_kwargs: {enable_thinking: false}\n",
        "",
    ],
)
def test_per_camera_summary_reasoning_guard_quiet_when_off(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, extra_body_lines: str
):
    caplog.set_level(logging.WARNING)
    yml = _per_camera_yaml(
        tmp_path,
        "  provider: openai-compatible\n"
        "  base_url: http://192.0.2.20:1234/v1\n"
        "  model: main-model\n"
        "  reasoning_max_tokens: 2048\n"
        "  saved_configs:\n"
        "    - id: calm\n"
        "      provider: openai-compatible\n"
        "      base_url: http://192.0.2.20:1234/v1\n"
        "      model: calm-model\n"
        f"{extra_body_lines}"
        "  camera_overrides:\n"
        "    cam-x: calm\n",
    )
    load_config(yml, use_env=False)
    assert not any("15-second" in message for message in _warning_messages(caplog))


def test_per_camera_summary_reasoning_guard_extra_body_effort(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.WARNING)
    yml = _per_camera_yaml(
        tmp_path,
        "  provider: ollama\n"
        "  base_url: http://127.0.0.1:11434\n"
        "  model: qwen3.5:9b\n"
        "  saved_configs:\n"
        "    - id: effortful\n"
        "      provider: openai-compatible\n"
        "      base_url: http://192.0.2.20:1234/v1\n"
        "      model: effort-model\n"
        "      extra_body:\n"
        "        reasoning_effort: high\n"
        "  camera_overrides:\n"
        "    cam-x: effortful\n",
    )
    load_config(yml, use_env=False)
    assert any("15-second" in message for message in _warning_messages(caplog))


@contextlib.asynccontextmanager
async def _camera_servers(main_reply: dict[str, Any], openai_reply: dict[str, Any]):
    """Three fake backends: main (Ollama /api/chat), saved + summary (OpenAI)."""
    main_payloads: list[dict[str, Any]] = []
    saved_payloads: list[dict[str, Any]] = []
    summary_payloads: list[dict[str, Any]] = []

    def _handler(payloads: list[dict[str, Any]], reply: dict[str, Any]):
        async def handle(request: web.Request) -> web.Response:
            payloads.append(
                {
                    "json": await request.json(),
                    "auth": request.headers.get("Authorization"),
                }
            )
            return web.json_response(reply)

        return handle

    main_app = web.Application()
    main_app.router.add_post("/api/chat", _handler(main_payloads, main_reply))
    saved_app = web.Application()
    saved_app.router.add_post("/v1/chat/completions", _handler(saved_payloads, openai_reply))
    summary_app = web.Application()
    summary_app.router.add_post("/v1/chat/completions", _handler(summary_payloads, openai_reply))
    async with (
        TestServer(main_app) as main_server,
        TestServer(saved_app) as saved_server,
        TestServer(summary_app) as summary_server,
    ):
        yield (
            str(main_server.make_url("")),
            str(saved_server.make_url("/v1")),
            str(summary_server.make_url("/v1")),
            main_payloads,
            saved_payloads,
            summary_payloads,
        )


async def test_describe_routes_per_camera_override_to_saved_backend():
    main_reply = {
        "message": {"content": '{"description": "Dog crosses the driveway."}'},
        "done": True,
        "done_reason": "stop",
    }
    openai_reply = {"choices": [{"message": {"content": '{"description": "Dog crosses the driveway."}'}}]}
    async with _camera_servers(main_reply, openai_reply) as servers:
        main_url, saved_url, summary_url = servers[0], servers[1], servers[2]
        main_payloads, saved_payloads, summary_payloads = servers[3], servers[4], servers[5]
        client = VisionClient(
            VisionConfig(
                provider="ollama",
                base_url=main_url,
                model="main-model",
                extra_body={"shared": "main"},
                summary_provider="openai-compatible",
                summary_base_url=summary_url,
                summary_model="summary-model",
                summary_extra_body={"shared": "summary"},
                saved_configs=[
                    SavedVisionConfig(
                        id="printer",
                        provider="openai-compatible",
                        base_url=saved_url,
                        model="saved-model",
                        api_key="saved-key",
                        extra_body={"shared": "saved", "reasoning_effort": "none"},
                        max_tokens=300,
                    )
                ],
                camera_overrides={
                    "cam-printer": CameraVisionOverride(
                        config="printer", max_tokens=400, extra_body={"camera": True}
                    ),
                    "Cam:Printer-01": CameraVisionOverride(config="printer"),
                },
            )
        )
        try:
            await client.describe([_jpeg((32, 32), (0, 0, 0))], camera_id="cam-other")
            await client.describe([_jpeg((32, 32), (0, 0, 0))], camera_id="cam-printer")
            await client.describe(
                [_jpeg((32, 32), (0, 0, 0))], camera_id="cam-other", summary_only=True
            )
            await client.describe(
                [_jpeg((32, 32), (0, 0, 0))], camera_id="cam-printer", summary_only=True
            )
            # Normalised id: "Cam:Printer-01" override matches "camprinter01".
            await client.describe([_jpeg((32, 32), (0, 0, 0))], camera_id="camprinter01")
        finally:
            await client.close()

    assert len(main_payloads) == 1
    assert main_payloads[0]["json"]["model"] == "main-model"
    assert main_payloads[0]["json"]["think"] is False
    assert len(summary_payloads) == 1
    assert summary_payloads[0]["json"]["model"] == "summary-model"
    assert len(saved_payloads) == 3
    for saved in saved_payloads:
        assert saved["json"]["model"] == "saved-model"
        assert saved["auth"] == "Bearer saved-key"
        assert saved["json"]["reasoning_effort"] == "none"
    # Per-camera max_tokens wins for captions; summaries cap at 100.
    assert saved_payloads[0]["json"]["max_tokens"] == 400
    assert saved_payloads[0]["json"]["camera"] is True
    assert saved_payloads[1]["json"]["max_tokens"] == 100
    assert saved_payloads[2]["json"]["max_tokens"] == 300


async def test_describe_per_camera_reasoning_budgets_stay_separate():
    replies = [
        {"message": {"content": "", "thinking": "The dog"}, "done_reason": "length"},
        {
            "message": {"content": '{"description": "Dog crosses the driveway."}'},
            "done": True,
            "done_reason": "stop",
        },
        {"message": {"content": "", "thinking": "The dog"}, "done_reason": "length"},
        {
            "message": {"content": '{"description": "Dog crosses the driveway."}'},
            "done": True,
            "done_reason": "stop",
        },
    ]
    payloads: list[dict[str, Any]] = []

    async def handle(request: web.Request) -> web.Response:
        payloads.append(await request.json())
        return web.json_response(replies.pop(0))

    app = web.Application()
    app.router.add_post("/api/chat", handle)
    async with TestServer(app) as server:
        url = str(server.make_url(""))
        client = VisionClient(
            VisionConfig(
                provider="ollama",
                base_url=url,
                model="main-model",
                reasoning_max_tokens=2048,
                saved_configs=[
                    SavedVisionConfig(
                        id="printer",
                        provider="ollama",
                        base_url=url,
                        model="saved-model",
                        reasoning_max_tokens=512,
                    )
                ],
                camera_overrides={"cam-printer": CameraVisionOverride(config="printer")},
            )
        )
        try:
            await client.describe([_jpeg((32, 32), (0, 0, 0))], camera_id="cam-other")
            await client.describe([_jpeg((32, 32), (0, 0, 0))], camera_id="cam-printer")
        finally:
            await client.close()

    assert [p["model"] for p in payloads] == [
        "main-model",
        "main-model",
        "saved-model",
        "saved-model",
    ]
    assert [p["options"]["num_predict"] for p in payloads] == [220, 2048, 220, 512]


async def test_describe_per_camera_timeout():
    reply = {"choices": [{"message": {"content": '{"description": "Dog crosses the driveway."}'}}]}

    async def handle(request: web.Request) -> web.Response:
        await asyncio.sleep(1.0)
        return web.json_response(reply)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle)
    async with TestServer(app) as server:
        url = str(server.make_url("/v1"))
        client = VisionClient(
            VisionConfig(
                provider="openai-compatible",
                base_url=url,
                model="main-model",
                timeout_seconds=75.0,
                saved_configs=[
                    SavedVisionConfig(
                        id="quick",
                        provider="openai-compatible",
                        base_url=url,
                        model="quick-model",
                        timeout_seconds=0.1,
                    )
                ],
                camera_overrides={"cam-quick": CameraVisionOverride(config="quick")},
            )
        )
        try:
            with pytest.raises(Exception) as excinfo:
                await client.describe([_jpeg((32, 32), (0, 0, 0))], camera_id="cam-quick")
            assert "timeout" in type(excinfo.value).__name__.lower()
            result = await client.describe([_jpeg((32, 32), (0, 0, 0))], camera_id="cam-other")
            assert result.description == "Dog crosses the driveway."
        finally:
            await client.close()
