"""Tests for VLM prompts, output parsing, frame layouts, and provider requests."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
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
    vision = load_config(yml).vision
    assert vision.frame_layout == "hybrid"
    assert vision.extra_body == {}

    monkeypatch.setenv("KEYSTONE_VISION_FRAME_LAYOUT", "strip")
    assert load_config(yml).vision.frame_layout == "strip"

    with pytest.raises(ValueError, match="vision.frame_layout"):
        normalize_frame_layout("collage")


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


@pytest.mark.parametrize("value", ["[]", "false", "0", "'invalid'", "null"])
def test_vision_extra_body_requires_mapping(tmp_path: Path, value: str):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(f"vision:\n  extra_body: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"vision\.extra_body must be a mapping"):
        load_config(yml)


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


@pytest.fixture
async def openai_server() -> AsyncIterator[
    tuple[VisionClient, list[int | dict[str, Any]], list[dict[str, Any]]]
]:
    # Queued replies: an HTTP error status, or a completion body to return with 200.
    replies: list[int | dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []

    async def completions(request: web.Request) -> web.Response:
        payloads.append(await request.json())
        status = replies.pop(0) if replies else 200
        if isinstance(status, dict):
            return web.json_response(status)
        if status != 200:
            return web.Response(status=status, text="Request rejected")
        content = "<think>Check the frames.</think>Dog crosses the driveway."
        return web.json_response({"choices": [{"message": {"content": content}}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completions)
    async with TestServer(app) as server:
        client = VisionClient(
            VisionConfig(provider="openai-compatible", base_url=str(server.make_url("/v1")))
        )
        try:
            yield client, replies, payloads
        finally:
            await client.close()


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("provider", ["openai", "openai-compatible"])
async def test_openai_retries_and_caches_response_format_rejection(openai_server, caplog, status, provider):
    client, statuses, payloads = openai_server
    client.config.provider = provider
    statuses.append(status)
    images = [_jpeg((32, 32), (0, 0, 0))]

    assert (await client.describe(images)).description == "Dog crosses the driveway."
    assert (await client.describe(images)).description == "Dog crosses the driveway."

    first, retry, next_request = payloads
    assert first.pop("response_format") == {"type": "json_object"}
    assert first == retry == next_request
    assert caplog.messages.count(
        f"OpenAI-compatible HTTP {status}; retrying without response_format"
    ) == 1


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500])
async def test_openai_does_not_retry_other_statuses(openai_server, status):
    client, statuses, payloads = openai_server
    statuses.append(status)

    with pytest.raises(RuntimeError, match=f"OpenAI-compatible HTTP {status}: Request rejected"):
        await client._call_openai("System", "User", ["aW1hZ2U="])
    (request,) = payloads
    assert request["response_format"] == {"type": "json_object"}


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
        "OpenAI-compatible model qwen3.5:9b spent max_tokens=220 on reasoning; retrying with 2048"
    ) == 1


async def test_openai_raises_clear_error_when_reasoning_exhausts_retry_budget(openai_server):
    client, replies, payloads = openai_server
    replies.extend([_REASONING_TRUNCATIONS["reasoning_content"]] * 2)

    with pytest.raises(RuntimeError, match="spent its max_tokens=2048 budget on reasoning"):
        await client.describe([_jpeg((32, 32), (0, 0, 0))])
    assert [payload["max_tokens"] for payload in payloads] == [220, 2048]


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

    assert [payload["max_tokens"] for payload in payloads] == [220, 2048, 220]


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
