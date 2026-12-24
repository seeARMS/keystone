from unittest.mock import AsyncMock

import aiohttp

from keystone.config import ControllerConfig
from keystone.discovery import build_discovery_response
from keystone.floodlight import Floodlight, FloodlightDeviceConfig
from keystone.ucp4 import StreamDecoder, decode_message, make_request


def test_light_discovery_uses_sku():
    response = build_discovery_response(
        {"mac": "020000000001", "type": "UFP-SFL", "sku": "UFP-SFL"},
        ip="192.0.2.20", hostname="Light", adopted=False,
    )
    fields = {}
    offset = 4
    while offset < len(response):
        tag = response[offset]
        length = int.from_bytes(response[offset + 1:offset + 3], "big")
        offset += 3
        fields[tag] = response[offset:offset + length]
        offset += length
    assert fields[21] == b"UFP-SFL"
    assert 16 not in fields
    assert fields[15] == b"\x00\x01\x1f\x90"


def test_stream_decoder_split_and_joined():
    _, wire = make_request("getInfo", {})
    decoder = StreamDecoder()
    assert list(decoder.feed(wire[:10])) == []
    assert list(decoder.feed(wire[10:] + wire)) == [decode_message(wire)] * 2


async def test_light_commands_and_identity(tmp_path):
    config = FloodlightDeviceConfig("Light", "192.0.2.20", "192.0.2.20", tmp_path, ControllerConfig())
    light = Floodlight(config)
    assert Floodlight(config).mac == light.mac
    setter = AsyncMock(return_value=True)
    assert await light.apply(setter, {"isLedForceOn": True, "ledDuration": 5000})
    setter.assert_awaited_once_with(True, 5000)
    assert not await light.apply(setter, {"isLedForceOn": True, "ledDuration": -1})
    assert await light.apply(setter, {"mode": "motion"})


async def test_floodlight_ucp4_accessory_exchange(tmp_path):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    light = Floodlight(FloodlightDeviceConfig("Light", "127.0.0.1", "127.0.0.1", tmp_path, ControllerConfig()))
    setter = AsyncMock(return_value=True)

    async def connect(request):
        ws = web.WebSocketResponse(protocols=("ucp4",))
        await ws.prepare(request)
        await light.serve(ws, setter)
        return ws

    app = web.Application()
    app.router.add_get("/", connect)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        async with session.ws_connect(server.make_url("/"), protocols=("ucp4",)) as ws:
            request_id, wire = make_request("getInfo", {})
            await ws.send_bytes(wire[:12])
            await ws.send_bytes(wire[12:])
            response = decode_message(await ws.receive_bytes(timeout=2))
            assert response.header["id"] == request_id
            assert response.header["errorCode"] == 0
            assert response.body["version"] == light.version

            request_id, wire = make_request("changeLightSettings", {"isLedForceOn": True, "ledDuration": 2000})
            await ws.send_bytes(wire)
            response = decode_message(await ws.receive_bytes(timeout=2))
            assert response.header["id"] == request_id
            assert response.header["errorCode"] == 0
            setter.assert_awaited_once_with(True, 2000)
            light.report(True)
            event = decode_message(await ws.receive_bytes(timeout=2))
            assert event.header["name"] == "lightEvent"
            assert event.body == {"state": "on"}


def test_floodlight_configuration_flag(tmp_path):
    from keystone.config import load_config

    path = tmp_path / "config.yaml"
    path.write_text(
        'aiport:\n  enabled: true\n  advertise_ip: 192.0.2.20\n'
        'floodlight:\n  enabled: true\n  bind_host: 192.0.2.23\n'
        '  cameras:\n    "02:00:00:00:00:01":\n      advertise_ip: 192.0.2.24\n'
    )
    cfg = load_config(path, use_env=False)
    assert cfg.floodlight.enabled is True
    assert cfg.floodlight.addresses("", cfg.effective_aiport_advertise_ip) == ("192.0.2.23", "192.0.2.23")
    assert cfg.floodlight.addresses("020000000001", cfg.effective_aiport_advertise_ip) == ("192.0.2.24", "192.0.2.24")


def test_floodlight_address_defaults():
    from keystone.config import FloodlightConfig

    assert FloodlightConfig().addresses("", "192.0.2.20") == ("192.0.2.20", "192.0.2.20")
    assert FloodlightConfig(bind_host="0.0.0.0").addresses("", "192.0.2.20") == ("0.0.0.0", "192.0.2.20")
    assert FloodlightConfig(advertise_ip="192.0.2.24").addresses("", "192.0.2.20") == ("192.0.2.24", "192.0.2.24")


async def test_automatic_accessory_requires_camera_relay(tmp_path, monkeypatch):
    import asyncio

    from keystone import onvif_floodlight
    from keystone.config import Config
    from keystone.onvif_events import _ProtocolError

    cfg = Config()
    cfg.state_dir = tmp_path
    cfg.device.enabled = False
    cfg.aiport.advertise_ip = "192.0.2.23"
    occupied = set()
    probed = asyncio.Event()

    async def resolve(_url):
        probed.set()
        raise _ProtocolError("No relay")

    relay = AsyncMock()
    relay.resolve.side_effect = resolve
    monkeypatch.setattr(onvif_floodlight, "Relay", lambda *_: relay)
    task = asyncio.create_task(onvif_floodlight.run_floodlight(
        cfg, "020000000001", "Camera", "rtsp://192.0.2.20/high",
        "unused", lambda: None, occupied, lambda: True,
    ))
    try:
        await asyncio.wait_for(probed.wait(), 2)
        assert not (tmp_path / "floodlights").exists()
        assert not occupied
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_automatic_accessory_releases_ip_on_camera_retirement(tmp_path, monkeypatch):
    import asyncio
    from unittest.mock import Mock

    from keystone import onvif_floodlight
    from keystone.config import Config

    cfg = Config()
    cfg.state_dir = tmp_path
    cfg.device.enabled = False
    cfg.floodlight.bind_host = "0.0.0.0"
    cfg.floodlight.advertise_ip = "192.0.2.23"
    occupied = set()
    connected = asyncio.Event()

    async def run(set_light, _pin, _discovery_provider):
        assert await set_light(True, 1000)
        connected.set()
        await asyncio.Future()

    relay = Mock(resolve=AsyncMock(), set=AsyncMock(return_value=True), monitor=AsyncMock())
    light = Mock(run=run)
    monkeypatch.setattr(onvif_floodlight, "Relay", lambda *_: relay)
    factory = Mock(return_value=light)
    monkeypatch.setattr(onvif_floodlight, "Floodlight", factory)
    task = asyncio.create_task(onvif_floodlight.run_floodlight(
        cfg, "020000000001", "Camera", "rtsp://192.0.2.20/high",
        "unused", lambda: None, occupied, lambda: True,
    ))
    try:
        await asyncio.wait_for(connected.wait(), 2)
        assert occupied == {("0.0.0.0", "192.0.2.23")}
        settings = factory.call_args.args[0]
        assert settings.bind_host == "0.0.0.0"
        assert settings.advertise_ip == "192.0.2.23"
        relay.set.assert_awaited_once_with("rtsp://192.0.2.20/high", True, 1000)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not occupied
