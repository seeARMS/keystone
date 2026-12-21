import asyncio
import base64
import io
import shutil
import subprocess
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone_perception import BoundingBox, PerceptionService, media_ops
from keystone_perception.server import ServerSettings, create_app
from keystone_perception.vlm import VisionClient, VisionConfig


def jpeg():
    output = io.BytesIO()
    Image.new("RGB", (320, 160)).save(output, "JPEG")
    return output.getvalue()


IMAGE = base64.b64encode(jpeg()).decode()
VIDEO = {"video_base64": "YQ==", "timestamp_sec": 0}
PERSON = BoundingBox("person", 0.25, 0.25, 0.75, 0.75, 0.9)
HINT = {"x": 0, "y": 0, "w": 0.25, "h": 0.25}


@pytest.fixture
async def client():
    detector = AsyncMock()
    detector.detect.side_effect = lambda frames: [[PERSON] for _ in frames]
    vision = VisionClient(VisionConfig())
    service = PerceptionService(vision, detectors={"yolox": Mock(return_value=detector)})
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as http:
        yield http, detector, vision


async def test_diff(client):
    http, detector, _ = client
    body = {"current_image_base64": IMAGE}
    first = await (await http.post("/v1/detect-diff", json=body)).json()
    assert first["active_subjects"][0]["kind"] == "person"
    assert first["static_subjects"] == [] and first["duration_ms"] >= 0
    body["baseline_image_base64"] = IMAGE
    result = await (await http.post("/v1/detect-diff", json=body)).json()
    assert result["static_subjects"] == first["active_subjects"]
    detector.detect.assert_awaited_with([jpeg(), jpeg()])


@pytest.mark.parametrize(
    "path,body",
    [
        ("detect-diff", {}),
        ("detect-diff", {"current_image_base64": "YQ=="}),
        ("detect-diff", {"current_image_base64": IMAGE, "iou_threshold": 0.96}),
        (
            "detect-diff",
            {"current_image_base64": IMAGE, "baseline_media_url": "http://media.internal.example/"},
        ),
        ("detect-diff", {"current_media_url": "http://media.internal@example.com/"}),
        ("extract-frame", {**VIDEO, "media_url": "file:///clip"}),
        ("extract-frame", {**VIDEO, "timestamp_sec": 601}),
        ("extract-frame", {**VIDEO, "max_width": 160.1}),
        ("extract-frame", {**VIDEO, "crop_padding": 0.51}),
        ("extract-frame", {**VIDEO, "subject_kind": []}),
        ("extract-frame", {**VIDEO, "return_subject_crop": 1}),
        ("extract-frame", {**VIDEO, "hint_box": {**HINT, "h": 0}}),
        ("extract-frame", {**VIDEO, "max_crops": 0}),
        ("extract-frame", {**VIDEO, "max_crops": 5}),
        ("extract-frame", {**VIDEO, "max_crops": 2.5}),
        ("extract-frame", {**VIDEO, "max_crops": True}),
        ("extract-frame", {**VIDEO, "max_crops": 2, "exclude_regions": {}}),
        ("extract-frame", {**VIDEO, "max_crops": 2, "exclude_regions": [{**HINT, "w": 0}]}),
        ("extract-frame", {**VIDEO, "max_crops": 2, "exclude_regions": [HINT] * 9}),
    ],
)
async def test_invalid_media(client, path, body):
    assert (await client[0].post("/v1/" + path, json=body)).status == 400


@pytest.mark.parametrize("limit", [media_ops.IMAGE_LIMIT, media_ops.VIDEO_LIMIT])
def test_limit(limit):
    with pytest.raises(ValueError):
        media_ops.decode_media(base64.b64encode(bytes(limit + 1)).decode(), limit)


async def test_internal_url():
    session = Mock()
    response = AsyncMock()
    session.get.return_value = response
    response.__aenter__.return_value.status = 302
    url = "http://media.internal/video"
    with pytest.raises(media_ops.web.HTTPBadGateway):
        await media_ops.read_media(session, {"media_url": url}, "", 32)
    session.get.assert_called_once_with(url, allow_redirects=False)


@pytest.mark.parametrize(
    "kind,expected", [("person", (240, 120)), ("package", (100, 50)), (None, (100, 50))]
)
async def test_crop(client, monkeypatch, kind, expected):
    run = AsyncMock(return_value=(0, jpeg()))
    monkeypatch.setattr(media_ops, "run_process", run)
    body = {**VIDEO, "hint_box": HINT, "return_subject_crop": True, "crop_padding": 0.25}
    if kind:
        body["subject_kind"] = kind
    result = await (await client[0].post("/v1/extract-frame", json=body)).json()
    args = run.await_args.args[0]
    assert args[args.index("-protocol_whitelist") + 1] == "file"
    assert ("thumbnail_region" in result) == bool(kind)
    assert result.get("thumbnail_region") == (
        {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5} if kind == "person" else None
    )
    assert result["image_base64"] == IMAGE
    assert (result["subject_crop_width"], result["subject_crop_height"]) == expected
    with Image.open(io.BytesIO(base64.b64decode(result["subject_crop_base64"]))) as crop:
        assert crop.size == expected and crop.format == "JPEG"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_real_clip(client, tmp_path):
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=320x160:duration=1",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )
    video_b64 = base64.b64encode(path.read_bytes()).decode()
    body = {"timestamp_sec": 0.1, "video_base64": video_b64, "max_width": 160}
    result = await (await client[0].post("/v1/extract-frame", json=body)).json()
    assert (result["width"], result["height"]) == (160, 80)
    assert "subject_crop_base64" not in result and "thumbnail_region" not in result

    crop_body = {
        **body,
        "return_subject_crop": True,
        "hint_box": {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5},
        "crop_padding": 0,
    }
    cropped = await (await client[0].post("/v1/extract-frame", json=crop_body)).json()
    assert (cropped["width"], cropped["height"]) == (160, 80)
    with Image.open(io.BytesIO(base64.b64decode(cropped["image_base64"]))) as wide:
        assert wide.size == (160, 80)
    # Crop is sliced at native 320x160 before downscaling the wide poster to 160x80.
    assert (cropped["subject_crop_width"], cropped["subject_crop_height"]) == (160, 80)
    with Image.open(io.BytesIO(base64.b64decode(cropped["subject_crop_base64"]))) as crop:
        assert crop.size == (160, 80) and crop.format == "JPEG"


def test_frame_result_caps_wide_poster_and_large_crop():
    output = io.BytesIO()
    Image.new("RGB", (2400, 1200)).save(output, "JPEG")
    large = output.getvalue()

    cropped = media_ops.frame_result(
        large, {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, 0, max_width=1280
    )
    assert (cropped["width"], cropped["height"]) == (1280, 640)
    assert (cropped["subject_crop_width"], cropped["subject_crop_height"]) == (1920, 960)

    wide_only = media_ops.frame_result(large, None, 0, max_width=1280)
    assert (wide_only["width"], wide_only["height"]) == (1280, 640)
    assert "subject_crop_base64" not in wide_only


async def test_native_extract_skipped_without_crop_source(client, monkeypatch):
    extract = AsyncMock(return_value=jpeg())
    monkeypatch.setattr(media_ops, "extract_jpeg_at", extract)
    body = {**VIDEO, "max_width": 640, "return_subject_crop": True}
    result = await (await client[0].post("/v1/extract-frame", json=body)).json()
    assert extract.await_args.args[3] == 640
    assert "subject_crop_base64" not in result


@pytest.mark.parametrize(
    "override",
    [
        {"prompt": ""},
        {"prompt": " "},
        {"prompt": "a" * 32001},
        {"prompt": 42},
        {"images": [{}] * 13},
        {"images": {}},
        {"images": [{"image_base64": "!"}]},
        {"images": [{"image_base64": IMAGE, "label": 2}]},
        {"schema": []},
        {"schema": None},
        {"max_tokens": 63},
        {"max_tokens": 8193},
        {"max_tokens": 64.5},
        {"temperature": True},
        {"temperature": 2.01},
        {"system_prompt": None},
        {"schema_name": 1},
    ],
)
async def test_invalid_json(client, override):
    assert (await client[0].post("/v1/vlm/json", json={"prompt": "test", **override})).status == 400


@pytest.mark.parametrize(
    "provider", ["ollama", "openai", "openai-compatible", "anthropic", "gemini", "workers-ai"]
)
async def test_json_providers(client, provider):
    http, _, vision = client
    vision.config.provider = provider
    vision.config.model = "gemma-test"
    vision.config.base_url = "https://example.com/v1"
    vision._api_key = "test"
    answer = '<think>thinking</think>\n```json\n{"ok":true}\n```'
    data = {
        "ollama": {"message": {"content": answer}, "prompt_eval_count": 5, "eval_count": 3},
        "anthropic": {
            "content": [{"type": "text", "text": answer}],
            "usage": {"input_tokens": 5, "output_tokens": 3},
        },
        "gemini": {
            "candidates": [{"content": {"parts": [{"text": answer}]}}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
        },
        "workers-ai": {
            "result": {"response": answer, "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
        },
    }.get(
        provider,
        {
            "choices": [{"message": {"content": answer}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        },
    )
    post = AsyncMock(return_value=data)
    vision._post_json = vision._post_openai = post
    body = {
        "prompt": "check",
        "schema": {"type": "object"},
        "images": [{"image_base64": IMAGE, "label": "Before"}],
        "temperature": 0.3,
        "max_tokens": 333,
    }
    result = await (await http.post("/v1/vlm/json", json=body)).json()
    assert result.pop("duration_ms") >= 0
    assert result == {
        "data": {"ok": True},
        "model": vision.config.model,
        "provider": provider,
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }
    payload = post.await_args.args[1 if provider.startswith("openai") else 2]
    assert "Image 1: Before" in str(payload)
    settings = payload.get("options", payload.get("generationConfig", payload))
    assert settings["temperature"] == 0.3 and 333 in settings.values()
    if provider.startswith("openai"):
        assert payload["response_format"]["json_schema"]["name"] == "daymark_response"
    if provider == "ollama":
        assert payload["format"] == body["schema"]

    del body["schema"]
    assert (await http.post("/v1/vlm/json", json=body)).status == 200
    payload = post.await_args.args[1 if provider.startswith("openai") else 2]
    if provider == "ollama":
        assert payload["format"] == "json"
    elif provider == "gemini":
        assert payload["generationConfig"]["responseMimeType"] == "application/json"
        assert "responseJsonSchema" not in payload["generationConfig"]
    else:
        assert "response_format" not in payload


@pytest.mark.parametrize("failure", [RuntimeError("private"), {"message": {"content": "bad"}}])
async def test_upstream(client, failure):
    http, _, vision = client
    vision._post_json = AsyncMock(side_effect=[failure])
    response = await http.post("/v1/vlm/json", json={"prompt": "check"})
    assert response.status == 502 and "private" not in await response.text()


async def test_unconfigured_models(client):
    http, _, vision = client
    vision.config.provider = "workers-ai"
    assert (await http.post("/v1/vlm/json", json={"prompt": "count"})).status == 503
    service = PerceptionService(vision)
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as empty:
        response = await empty.post("/v1/detect-diff", json={"current_image_base64": IMAGE})
        assert response.status == 503


async def test_grounding_miss_keeps_null_region(client, monkeypatch):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    extract = AsyncMock(return_value=jpeg())
    monkeypatch.setattr(media_ops, "extract_jpeg_at", extract)
    monkeypatch.setattr(media_ops, "media_duration", AsyncMock(return_value=3))
    body = {**VIDEO, "subject_kind": "animal", "return_subject_crop": True}
    result = await (await http.post("/v1/extract-frame", json=body)).json()
    assert extract.await_count == 2
    assert result["thumbnail_region"] is None and "subject_crop_base64" not in result
    body["hint_box"] = HINT
    result = await (await http.post("/v1/extract-frame", json=body)).json()
    assert result["thumbnail_region"] is None and result["subject_crop_width"] == 92


@pytest.mark.parametrize("status", [401, 403])
async def test_json_recovers_after_auth_error(client, status):
    http, _, vision = client
    attempts = 0

    async def upstream(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return web.Response(status=status)
        return web.json_response({"message": {"content": '["<think>literal</think>"]'}})

    app = web.Application()
    app.router.add_post("/api/chat", upstream)
    async with TestServer(app) as server:
        vision.config.base_url = str(server.make_url("/"))
        assert (await http.post("/v1/vlm/json", json={"prompt": "test"})).status == 502
        assert vision.auth_error
        response = await http.post("/v1/vlm/json", json={"prompt": "test"})
        assert (await response.json())["data"] == ["<think>literal</think>"]
        assert not vision.auth_error


async def test_truncated_jpeg_rejected_before_inference(client):
    http, detector, vision = client
    vision._post_json = AsyncMock()
    truncated = base64.b64encode(jpeg()[:-32]).decode()
    for path, body in [
        ("/v1/detect-diff", {"current_image_base64": truncated}),
        ("/v1/vlm/json", {"prompt": "test", "images": [{"image_base64": truncated}]}),
    ]:
        assert (await http.post(path, json=body)).status == 400
    detector.detect.assert_not_awaited()
    vision._post_json.assert_not_awaited()


async def test_bounded_frame_extraction(client, monkeypatch):
    active = peak = 0

    async def run(command):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1
        return 0, jpeg()

    monkeypatch.setattr(media_ops, "run_process", run)
    replies = await asyncio.gather(*(client[0].post("/v1/extract-frame", json=VIDEO) for _ in range(6)))
    assert all(reply.status == 200 for reply in replies)
    assert peak == 2


def _make_moving_clip(path, duration=4):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x202020:size=640x360:duration={duration}:rate=10",
            "-f",
            "lavfi",
            "-i",
            f"color=c=white:size=60x60:duration={duration}:rate=10",
            "-filter_complex",
            "overlay=x='40+t*110':y=150",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_motion_clip(client, tmp_path):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    path = tmp_path / "moving.mp4"
    _make_moving_clip(path, duration=4)
    body = {
        "timestamp_sec": 2.0,
        "video_base64": base64.b64encode(path.read_bytes()).decode(),
        "max_width": 320,
        "return_subject_crop": True,
        "max_crops": 3,
    }
    res = await http.post("/v1/extract-frame", json=body)
    assert res.status == 200
    data = await res.json()
    assert data["crop_source"] == "motion"
    assert 1 <= len(data["subject_crops"]) <= 3
    assert data["thumbnail_region"] is not None
    assert data["subject_crop_base64"]
    timestamps = [item["timestamp_sec"] for item in data["subject_crops"]]
    assert timestamps == sorted(timestamps)
    for item in data["subject_crops"]:
        assert item["source"] == "motion"
        assert item["width"] >= 260 and item["height"] >= 260
        with Image.open(io.BytesIO(base64.b64decode(item["image_base64"]))) as crop:
            assert crop.size == (item["width"], item["height"]) and crop.format == "JPEG"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_stationary_falls_back_to_detector(client, tmp_path):
    http, detector, _ = client
    path = tmp_path / "still.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x202020:size=640x360:duration=2:rate=5",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )
    body = {
        "timestamp_sec": 1.0,
        "video_base64": base64.b64encode(path.read_bytes()).decode(),
        "max_crops": 3,
    }
    data = await (await http.post("/v1/extract-frame", json=body)).json()
    assert data["crop_source"] == "detector"
    assert len(data["subject_crops"]) == 1
    assert data["subject_crops"][0]["source"] == "detector"
    assert data["thumbnail_region"] == {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}

    # With no detector hits and no hint, returns empty crops cleanly.
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    empty = await (await http.post("/v1/extract-frame", json=body)).json()
    assert empty["crop_source"] == "none"
    assert empty["subject_crops"] == []
    assert empty["thumbnail_region"] is None
    assert "subject_crop_base64" not in empty


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_succeeds_when_detector_unavailable(tmp_path):
    vision = VisionClient(VisionConfig())
    service = PerceptionService(vision)  # No detectors configured
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as http:
        path = tmp_path / "moving.mp4"
        _make_moving_clip(path, duration=3)
        body = {
            "timestamp_sec": 1.0,
            "video_base64": base64.b64encode(path.read_bytes()).decode(),
            "max_crops": 2,
        }
        res = await http.post("/v1/extract-frame", json=body)
        assert res.status == 200
        data = await res.json()
        assert data["crop_source"] == "motion"
        assert len(data["subject_crops"]) >= 1


def _encode(path, *args):
    subprocess.run(["ffmpeg", "-loglevel", "error", *args, "-c:v", "mpeg4", str(path)], check=True)


def _bright_pixels(item):
    """Pixels of the white test subject in a crop (none in a blank crop)."""
    with Image.open(io.BytesIO(base64.b64decode(item["image_base64"]))) as crop:
        return int((np.asarray(crop.convert("L")) > 200).sum())


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_is_cut_from_the_frame_the_motion_came_from(client, tmp_path):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    path = tmp_path / "transient.mp4"
    # A white square visible in a single source frame (1.6 s) of a 5 fps clip.
    _encode(
        path,
        "-f", "lavfi", "-i", "color=c=0x202020:size=640x360:duration=4:rate=5",
        "-f", "lavfi", "-i", "color=c=white:size=80x80:duration=4:rate=5",
        "-filter_complex", "overlay=x=280:y=140:enable='eq(n,8)'",
    )
    body = {
        "timestamp_sec": 0.0,
        "video_base64": base64.b64encode(path.read_bytes()).decode(),
        "max_width": 640,
        "max_crops": 1,
    }
    data = await (await http.post("/v1/extract-frame", json=body)).json()
    assert data["crop_source"] == "motion"
    (item,) = data["subject_crops"]
    assert 1.2 <= item["timestamp_sec"] <= 2.0
    assert _bright_pixels(item) >= 400
    # The wide image is the same frame: the square is there, at the reported box.
    box = data["thumbnail_region"]
    with Image.open(io.BytesIO(base64.b64decode(data["image_base64"]))) as wide:
        gray = np.asarray(wide.convert("L"))
    h, w = gray.shape
    cx, cy = int((box["x"] + box["w"] / 2) * w), int((box["y"] + box["h"] / 2) * h)
    assert gray[cy, cx] > 200


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_multi_crop_scans_the_tail_of_long_clips(client, tmp_path):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    path = tmp_path / "long.mp4"
    _encode(
        path,
        "-f", "lavfi", "-i", "color=c=0x202020:size=320x180:duration=60:rate=2",
        "-f", "lavfi", "-i", "color=c=white:size=30x30:duration=60:rate=2",
        "-filter_complex", "overlay=x='20+(t-52)*30':y=70:enable='gte(t,52)'",
    )
    body = {
        "timestamp_sec": 10.0,
        "video_base64": base64.b64encode(path.read_bytes()).decode(),
        "max_crops": 2,
    }
    data = await (await http.post("/v1/extract-frame", json=body)).json()
    assert data["crop_source"] == "motion"
    assert data["subject_crops"]
    for item in data["subject_crops"]:
        assert item["timestamp_sec"] >= 51
        assert _bright_pixels(item) >= 400
