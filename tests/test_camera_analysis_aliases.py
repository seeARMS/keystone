"""Regression tests for the analysis-stream review findings."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_aiport import _analyzer_camera

from keystone.config import load_config

MAC = "02:11:22:33:44:AA"
CAMERA_ID = "camera-id-a"
OTHER_ID = "camera-id-b"


def _configure_cameras(svc, tmp_path, cameras):
    path = tmp_path / "cameras.yaml"
    path.write_text(json.dumps({"cameras": cameras}))
    svc.config.cameras = load_config(path).cameras


def _map_cameras(svc):
    svc._update_camera_names([
        {"id": CAMERA_ID, "mac": MAC},
        {"id": OTHER_ID, "mac": "02:11:22:33:44:BB"},
    ])


async def _pair(svc, cam, monkeypatch, *, onvif=True):
    cam.relay = SimpleNamespace(start=Mock())
    monkeypatch.setattr(svc, "_ensure_analyzer", Mock())
    monkeypatch.setattr(svc, "_start_motion_listener", Mock())
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    monkeypatch.setattr(svc, "_manage_analysis_stream", AsyncMock())
    svc.config.aiport.substream_discovery = False
    result = await svc._handle_onvif_stream_control({
        "deviceID": cam.device_id, "streamUrl": cam.stream_url,
    }, onvif=onvif)
    assert result["status"] == "started"
    if cam.analysis_task:
        await cam.analysis_task


@pytest.mark.parametrize(("cameras", "expected"), [
    ({MAC: {"analysis_stream": "substream"}}, ("substream", "retry")),
    ({CAMERA_ID: {"analysis_stream": "substream"}}, ("substream", "retry")),
    ({CAMERA_ID: {"analysis_stream": "profile:profile_2"}}, ("profile:profile_2", "retry")),
    ({CAMERA_ID: {"analysis_fallback": "main"}}, ("follow", "main")),
    ({MAC: {"analysis_stream": "profile:mac"}, CAMERA_ID: {"analysis_stream": "substream",
       "analysis_fallback": "main"}}, ("profile:mac", "main")),
    ({MAC: {"name": "Front", "hint": "Door"}, CAMERA_ID: {"analysis_stream": "substream",
       "analysis_fallback": "main"}}, ("substream", "main")),
    ({MAC: {"analysis_stream": "follow"}, CAMERA_ID: {"analysis_stream": "substream"}},
     ("follow", "retry")),
    ({MAC: {"analysis_fallback": "retry"}, CAMERA_ID: {"analysis_fallback": "main"}},
     ("follow", "retry")),
    ({"02-11-22-33-44-aa": {"analysis_stream": "substream"}}, ("substream", "retry")),
    ({OTHER_ID: {"analysis_stream": "substream", "analysis_fallback": "main"}}, ("follow", "retry")),
    ({MAC: {"name": "Front"}}, ("follow", "retry")),
])
async def test_review_camera_alias_precedence(tmp_path, monkeypatch, cameras, expected):
    svc, cam = _analyzer_camera(tmp_path, device_id="0211223344AA")
    _configure_cameras(svc, tmp_path, cameras)
    _map_cameras(svc)
    await _pair(svc, cam, monkeypatch)
    assert (cam.analysis_stream, cam.analysis_fallback) == expected


@pytest.mark.parametrize("onvif", [True, False])
async def test_review_camera_alias_without_mapping_or_ui(tmp_path, monkeypatch, onvif):
    svc, cam = _analyzer_camera(tmp_path, device_id="0211223344AA")
    _configure_cameras(svc, tmp_path, {CAMERA_ID: {"analysis_stream": "substream"}})
    if not onvif:
        _map_cameras(svc)
    await _pair(svc, cam, monkeypatch, onvif=onvif)
    assert (cam.analysis_stream, cam.analysis_fallback) == ("follow", "retry")


async def test_review_camera_alias_loaded_after_pairing(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path, device_id="0211223344AA")
    _configure_cameras(svc, tmp_path, {CAMERA_ID: {"analysis_stream": "substream", "analysis_fallback": "main"}})
    await _pair(svc, cam, monkeypatch)
    assert cam.analysis_stream == "follow"
    await svc._refresh_protect_camera_names([{"id": CAMERA_ID, "mac": MAC}])
    assert (cam.analysis_stream, cam.analysis_fallback) == ("substream", "main")
    assert cam.analysis_task is not None
    await cam.analysis_task
    task = cam.analysis_task
    await svc._refresh_protect_camera_names([{"id": CAMERA_ID, "mac": MAC}])
    assert cam.analysis_task is task
    await svc._refresh_protect_camera_names([])
    assert (cam.analysis_stream, cam.analysis_fallback) == ("substream", "main")
    assert cam.analysis_task is task
