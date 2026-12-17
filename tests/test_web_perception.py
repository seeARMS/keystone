import secrets
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from keystone_perception import PerceptionService
from keystone_perception.vlm import VisionClient, VisionConfig

from keystone.event_clips import EventClips
from keystone.web_ui import create_status_app

PATHS = ["/v1/detect-diff", "/v1/extract-frame", "/v1/vlm/json"]


@pytest.mark.parametrize("path", PATHS)
async def test_perception_auth(path):
    token = secrets.token_urlsafe()
    clips = EventClips(token, "ffmpeg")
    headers = {"Authorization": f"Bearer {token}"}
    app = create_status_app(dict, list, event_clips=clips, allowed_clients=["192.0.2.1"])
    async with TestClient(TestServer(app)) as http:
        assert (await http.post(path, headers=headers, json={})).status == 403
    app = create_status_app(dict, list, event_clips=clips)
    async with TestClient(TestServer(app)) as http:
        for auth in ("", "Bearer wrong"):
            response = await http.post(path, headers={"Authorization": auth}, json={})
            assert response.status == 401 and response.headers["WWW-Authenticate"] == "Bearer"
        assert (await http.post(path, headers=headers, json={})).status == 503
        assert (await http.get("/healthz")).status == 200


async def test_dashboard_uses_live_client():
    vision = VisionClient(VisionConfig())
    vision._post_json = AsyncMock(return_value={"message": {"content": "[1,2]"}})
    service = PerceptionService(vision)
    app = create_status_app(dict, list, perception=service)
    async with TestClient(TestServer(app)) as http:
        for path in PATHS:
            assert (await http.post(path, json={})).status == 400
        response = await http.post("/v1/vlm/json", json={"prompt": "Count"})
        assert (await response.json())["data"] == [1, 2]
        vision.config.provider = "disabled"
        assert (await http.post("/v1/vlm/json", json={"prompt": "Count"})).status == 503
    assert service.session.closed
