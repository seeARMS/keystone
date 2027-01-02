"""Optional rich event notifications via HTTP webhook and/or MQTT."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from typing import Any

import aiohttp
from keystone_perception.crops import prepare_image_jpeg

from .brand import APP_SLUG, USER_AGENT
from .config import NotifierConfig

LOG = logging.getLogger(__name__)

_MAX_WEBHOOK_BYTES_WITH_THUMBNAIL = 56 * 1024
_MAX_WEBHOOK_JPEG_BYTES = 32 * 1024


def _webhook_thumbnail(frame_jpeg: bytes) -> str | None:
    try:
        for max_side in (640, 384):
            jpeg = prepare_image_jpeg(frame_jpeg, max_side=max_side, quality=70)
            if len(jpeg) <= _MAX_WEBHOOK_JPEG_BYTES:
                return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    except Exception:
        LOG.debug("Unable to encode webhook thumbnail", exc_info=True)
    return None


class EventNotifier:
    """Publishes captions to webhooks and MQTT, with optional MQTT snapshots and transcripts."""

    def __init__(self, config: NotifierConfig) -> None:
        self.config = config
        self._session: aiohttp.ClientSession | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.config.webhook_url or self.config.mqtt_host)

    @property
    def transcript_enabled(self) -> bool:
        return bool(self.config.mqtt_host and self.config.mqtt_transcript is True)

    @property
    def wants_thumbnail(self) -> bool:
        return bool(self.config.webhook_url or (self.config.mqtt_host and self.config.mqtt_snapshot is True))

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def notify(
        self,
        *,
        camera_id: str,
        camera_name: str,
        event_id: str,
        description: str,
        tags: list[str],
        attributes: dict[str, Any],
        identities: list[dict[str, Any]] | None = None,
        event_timestamp_ms: int | None = None,
        thumbnail_jpeg: bytes | None = None,
        perception: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        timestamp = int(time.time() * 1000)
        payload = {
            "source": APP_SLUG,
            "timestamp": timestamp,
            "eventTimestampMs": event_timestamp_ms or timestamp,
            "cameraId": camera_id,
            "cameraName": camera_name,
            "eventId": event_id,
            "description": description,
            "tags": tags,
            "attributes": attributes,
            # Verified identities: [{"name", "source": face|protect|propagated, "similarity", ...}]
            "identities": identities or [],
            "people": [str(i.get("name")) for i in identities or [] if i.get("name")],
        }
        if perception is not None:
            # Structured keystone_perception PerceptionResult (schema_version "1").
            payload["perception"] = perception
        if self.config.webhook_url:
            await self._send_webhook(payload, thumbnail_jpeg=thumbnail_jpeg)
        if self.config.mqtt_host:
            snapshot = thumbnail_jpeg if self.config.mqtt_snapshot is True else None
            await self._send_mqtt(camera_id, payload, snapshot=snapshot)

    async def notify_transcript(
        self,
        *,
        camera_id: str,
        camera_name: str,
        event_id: str,
        timestamp_ms: int,
        transcript: str,
    ) -> None:
        if not self.transcript_enabled or not transcript:
            return
        payload = {
            "source": APP_SLUG,
            "timestamp": timestamp_ms,
            "cameraId": camera_id,
            "cameraName": camera_name,
            "eventId": event_id,
            "transcript": transcript,
        }
        await self._send_mqtt(camera_id, payload, suffix="/transcript")

    async def _send_webhook(self, payload: dict[str, Any], *, thumbnail_jpeg: bytes | None) -> None:
        try:
            body = aiohttp.JsonPayload(payload)
            if thumbnail_jpeg and (body.size or 0) < _MAX_WEBHOOK_BYTES_WITH_THUMBNAIL:
                thumbnail = await asyncio.to_thread(_webhook_thumbnail, thumbnail_jpeg)
                if thumbnail:
                    with_thumbnail = aiohttp.JsonPayload({**payload, "thumbnail": thumbnail})
                    if (with_thumbnail.size or 0) <= _MAX_WEBHOOK_BYTES_WITH_THUMBNAIL:
                        body = with_thumbnail
            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=10),
                    headers={"User-Agent": USER_AGENT},
                )
            async with self._session.post(
                self.config.webhook_url,
                data=body,
                headers=self.config.webhook_headers,
            ) as resp:
                if resp.status >= 300:
                    LOG.warning("Webhook returned HTTP %d", resp.status)
        except Exception as exc:
            LOG.warning("Webhook notification failed: %s", exc)

    async def _send_mqtt(
        self,
        camera_id: str,
        payload: dict[str, Any],
        *,
        suffix: str = "",
        snapshot: bytes | None = None,
    ) -> None:
        try:
            import aiomqtt  # type: ignore[import-not-found]
        except ImportError:
            LOG.warning("MQTT configured but aiomqtt is not installed (`pip install -e \".[mqtt]\"`)")
            return
        try:
            topic = f"{self.config.mqtt_topic_prefix.rstrip('/')}/events/{camera_id}"
            async with aiomqtt.Client(
                hostname=self.config.mqtt_host,
                port=self.config.mqtt_port,
                username=self.config.mqtt_username or None,
                password=self.config.mqtt_password or None,
            ) as client:
                await client.publish(f"{topic}{suffix}", json.dumps(payload), retain=False)
                if snapshot:
                    await client.publish(f"{topic}/snapshot", snapshot, retain=False)
        except Exception as exc:
            LOG.warning("MQTT notification failed: %s", exc)
