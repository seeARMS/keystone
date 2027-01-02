import base64
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import call

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from keystone.config import NotifierConfig
from keystone.notifier import EventNotifier

EVENT_START_MS = 1_765_199_940_123
NOTIFICATION_MS = 1_765_200_000_125


@pytest.fixture
async def notifications(monkeypatch, mqtt_client):
    bodies = []

    async def receive(request):
        assert request.content_type == "application/json"
        bodies.append(await request.read())
        return web.Response(status=204)

    app = web.Application(client_max_size=65_536)
    app.router.add_post("/hook", receive)
    async with TestServer(app) as server:
        notifier = EventNotifier(NotifierConfig(webhook_url=str(server.make_url("/hook")), mqtt_host="192.0.2.30"))
        monkeypatch.setattr("keystone.notifier.time", SimpleNamespace(time=lambda: NOTIFICATION_MS / 1000))
        try:
            yield notifier, bodies, mqtt_client.publish
        finally:
            await notifier.close()


def noisy_jpeg(size: tuple[int, int]) -> bytes:
    output = BytesIO()
    Image.effect_noise(size, 100).save(output, "JPEG", quality=95)
    return output.getvalue()


@pytest.mark.parametrize("start_ms", [EVENT_START_MS, None, 0])
async def test_payload_preserves_notification_time_and_includes_event_time(notifications, start_ms):
    notifier, bodies, mqtt = notifications
    await notifier.notify(
        camera_id="cam1",
        camera_name="Front Door",
        event_id="evt1",
        description="",
        tags=[],
        attributes={},
        event_timestamp_ms=start_ms,
    )

    [body] = bodies
    payload = json.loads(body)
    assert payload["cameraId"] == "cam1"
    assert payload["cameraName"] == "Front Door"
    assert payload["timestamp"] == NOTIFICATION_MS
    assert payload["eventTimestampMs"] == (start_ms or NOTIFICATION_MS)
    mqtt.assert_awaited_once_with("keystone/events/cam1", json.dumps(payload), retain=False)


async def test_payload_carries_structured_perception_only_when_given(notifications):
    notifier, bodies, _ = notifications
    perception = {"schema_version": "1", "caption": "A fox crosses.", "subjects": ["animal"]}
    common = {"camera_id": "cam1", "camera_name": "Yard", "event_id": "evt1", "description": "A fox crosses.",
              "tags": ["fox"], "attributes": {}}
    await notifier.notify(**common, perception=perception)
    await notifier.notify(**common)
    first, second = (json.loads(body) for body in bodies)
    assert first["perception"] == perception
    assert "perception" not in second


@pytest.mark.parametrize("large_metadata", [False, True])
async def test_webhook_thumbnail_resizing_and_wire_size_guard(notifications, large_metadata):
    notifier, bodies, mqtt = notifications
    frame = noisy_jpeg((1280, 720))
    description = "🌲" * 4700 if large_metadata else "Motion in the yard."

    await notifier.notify(
        camera_id="cam1",
        camera_name="Front Door",
        event_id="evt1",
        description=description,
        tags=[],
        attributes={},
        thumbnail_jpeg=frame,
    )

    [body] = bodies
    assert len(body) <= 56 * 1024
    payload = json.loads(body)
    assert payload["description"] == description
    if large_metadata:
        assert "thumbnail" not in payload
    else:
        header, encoded = payload.pop("thumbnail").split(",", 1)
        assert header == "data:image/jpeg;base64"
        jpeg = base64.b64decode(encoded, validate=True)
        assert len(jpeg) <= 32 * 1024
        with Image.open(BytesIO(jpeg)) as thumbnail:
            assert thumbnail.format == "JPEG"
            assert max(thumbnail.size) <= 640
            thumbnail.load()
    mqtt.assert_awaited_once_with("keystone/events/cam1", json.dumps(payload), retain=False)


@pytest.mark.parametrize("frame_kind", ["missing", "corrupt", "oversized"])
async def test_webhook_omits_unusable_thumbnail(notifications, frame_kind):
    notifier, bodies, mqtt = notifications
    frame = {"missing": None, "corrupt": b"not an image"}.get(frame_kind)
    if frame_kind == "oversized":
        frame = noisy_jpeg((384, 384))

    await notifier.notify(
        camera_id="cam1",
        camera_name="Front Door",
        event_id="evt1",
        description="Motion in the yard.",
        tags=[],
        attributes={},
        thumbnail_jpeg=frame,
    )

    [body] = bodies
    payload = json.loads(body)
    assert "thumbnail" not in payload
    mqtt.assert_awaited_once_with("keystone/events/cam1", json.dumps(payload), retain=False)


@pytest.mark.parametrize("has_frame", [True, False])
async def test_mqtt_snapshot_follows_caption_on_same_connection(notifications, mqtt_client, has_frame):
    notifier, bodies, mqtt = notifications
    notifier.config.mqtt_topic_prefix = "home/cameras///"
    notifier.config.mqtt_snapshot = True
    frame = noisy_jpeg((1280, 720)) if has_frame else None
    await notifier.notify(
        camera_id="cam1",
        camera_name="Front Door",
        event_id="evt1",
        description="Motion in the yard.",
        tags=[],
        attributes={},
        thumbnail_jpeg=frame,
    )

    [body] = bodies
    payload = json.loads(body)
    topic = "home/cameras/events/cam1"
    payload.pop("thumbnail", None)
    expected = [call(topic, json.dumps(payload), retain=False)]
    if has_frame:
        expected.append(call(f"{topic}/snapshot", frame, retain=False))
    assert mqtt.await_args_list == expected
    mqtt_client.__aenter__.assert_awaited_once()


async def test_mqtt_snapshot_failure_keeps_caption(notifications, caplog):
    notifier, bodies, mqtt = notifications
    notifier.config.mqtt_snapshot = True
    mqtt.side_effect = [None, OSError("broker rejected image")]
    await notifier.notify(
        camera_id="cam1", camera_name="Front Door", event_id="evt1",
        description="", tags=[], attributes={}, thumbnail_jpeg=noisy_jpeg((32, 32)),
    )
    assert len(bodies) == 1
    assert mqtt.await_count == 2
    assert "MQTT notification failed: broker rejected image" in caplog.text
