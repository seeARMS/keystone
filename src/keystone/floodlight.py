"""Protect floodlight accessory using Keystone's UCP4 transport."""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import aiohttp
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from yarl import URL

from .auth import is_controller_peer, resolve_controller_ips
from .config import ControllerConfig, generate_unicast_mac, normalize_mac
from .discovery import DiscoveryTarget
from .tls import (
    PinnedTCPConnector,
    build_client_ssl_context,
    build_server_ssl_context,
    cert_fingerprint_sha256,
    ensure_device_certificate,
)
from .ucp4 import StreamDecoder, UCP4Error, encode_message, make_response, now_ms

LOG = logging.getLogger(__name__)
MODEL = "UFP-SFL"
FIRMWARE = "1.13.6"


@dataclass
class FloodlightDeviceConfig:
    name: str
    bind_host: str
    advertise_ip: str
    state_dir: Path
    controller: ControllerConfig


def _fingerprint(path: Path) -> str:
    certificate = x509.load_pem_x509_certificate(path.read_bytes())
    return cert_fingerprint_sha256(certificate.public_bytes(serialization.Encoding.DER))


def _version_key(version: str):
    if not re.fullmatch(r"(?:0|[1-9][0-9]{0,5})(?:\.(?:0|[1-9][0-9]{0,5})){2}", version):
        raise ValueError("Invalid firmware version")
    return tuple(map(int, version.split(".")))


class Floodlight:
    def __init__(self, config: FloodlightDeviceConfig):
        self.config = config
        self.controller = config.controller
        state = config.state_dir
        state.mkdir(parents=True, exist_ok=True)
        mac_path = state / "floodlight-mac"
        if not mac_path.exists():
            mac_path.write_text(generate_unicast_mac() + "\n")
        self.mac = normalize_mac(mac_path.read_text())
        self.marker = state / f"floodlight-{self.mac}.adopted"
        self.version_file = state / f"floodlight-{self.mac}.version"
        self.version = FIRMWARE
        if self.version_file.exists():
            self.version = max(FIRMWARE, self.version_file.read_text().strip(), key=_version_key)
        self.cert, self.key = state / "device.crt", state / "device.key"
        if not (self.cert.is_file() and self.key.is_file()):
            if self.marker.exists():
                raise ValueError("Existing adoption requires the original floodlight certificate")
            self.cert, self.key = ensure_device_certificate(state, self.mac, config.advertise_ip)
        self.fingerprint = _fingerprint(self.cert)
        self.changed = asyncio.Event()
        self.state = None
        self.started = time.monotonic()

    def report(self, on: bool | None):
        state = None if on is None else ("on" if on else "off")
        if self.state != state:
            self.state = state
            self.changed.set()

    async def events(self, ws):
        while True:
            await self.changed.wait()
            self.changed.clear()
            if self.state is None:
                continue
            await ws.send_bytes(encode_message(
                {"type": "event", "name": "lightEvent", "timestamp": now_ms(), "id": str(uuid.uuid4())},
                {"state": self.state},
            ))

    async def apply(self, set_light, body):
        if "isLedForceOn" not in body:
            return "mode" in body
        on, duration = body["isLedForceOn"], body.get("ledDuration", 0)
        if type(on) is not bool or type(duration) is not int or not 0 <= duration < 2**31:
            return False
        return await set_light(on, duration)

    def update_firmware(self, body):
        uri = body.get("uri")
        if not isinstance(uri, str):
            raise ValueError("Missing firmware URI")
        (version,) = parse_qs(urlsplit(uri).query, max_num_fields=32).get("version", [])
        if _version_key(version) < _version_key(self.version):
            raise ValueError("Firmware downgrade")
        if version == self.version:
            return False
        self.version_file.write_text(version + "\n")
        self.version = version
        return True

    async def serve(self, ws, set_light):
        if self.state is not None:
            self.changed.set()
        sender = asyncio.create_task(self.events(ws))
        decoder = StreamDecoder()
        try:
            async for frame in ws:
                if frame.type != aiohttp.WSMsgType.BINARY:
                    break
                for message in decoder.feed(frame.data):
                    header, body = message.header, message.body
                    if header.get("type") != "request" or not isinstance(header.get("id"), str):
                        continue
                    action = header.get("action")
                    reply, error, reconnect = {}, "", False
                    if action == "getInfo":
                        reply = {"version": self.version, "uptime": int(time.monotonic() - self.started),
                                 "featureFlags": {}}
                    elif action == "changeLightSettings":
                        if not await self.apply(set_light, body):
                            error = "Light settings rejected or not acknowledged"
                    elif action == "updateFirmware":
                        try:
                            reconnect = self.update_firmware(body)
                        except (ValueError, OSError):
                            error = "Invalid or unsaved light firmware version"
                    elif action not in ("networkStatus", "setInfo"):
                        error = "Unsupported light action"
                    await ws.send_bytes(make_response(header["id"], reply, error=error,
                                                      error_code=int(bool(error))))
                    if reconnect:
                        return
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    async def adopt(self, discovery):
        token_ready = asyncio.get_running_loop().create_future()
        accepted = False
        controller_ips = await asyncio.to_thread(resolve_controller_ips, self.controller.host)

        @web.middleware
        async def controller_only(request, handler):
            if not is_controller_peer(request.remote, self.controller.host,
                                      self.controller.trusted_peers, controller_ips=controller_ips):
                raise web.HTTPForbidden()
            return await handler(request)

        async def info(request):
            return web.json_response({"version": self.version, "adopted": False})

        async def adopt(request):
            nonlocal accepted
            try:
                token = (await request.json())["token"]
                if not isinstance(token, str) or not 0 < len(token) <= 4096 or not re.fullmatch(r"[!-~]+", token):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise web.HTTPBadRequest() from None
            if accepted:
                raise web.HTTPConflict()
            accepted = True
            response = web.json_response({})
            try:
                await response.prepare(request)
                await response.write_eof()
            finally:
                if not token_ready.done():
                    token_ready.set_result(token)
            return response

        app = web.Application(client_max_size=8192, middlewares=[controller_only])
        app.add_routes([web.post("/api/info", info), web.post("/api/adopt", adopt)])
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        target = DiscoveryTarget(
            self.mac, self.config.advertise_ip, self.config.name,
            lambda: {"mac": self.mac, "type": MODEL, "sku": MODEL, "version": self.version},
            lambda: self.marker.exists(), bind_source=True,
        )
        try:
            await web.TCPSite(runner, self.config.bind_host, 8080,
                              ssl_context=build_server_ssl_context(self.cert, self.key)).start()
            discovery.add_target(target)
            LOG.info("Waiting for Protect to adopt floodlight %s", self.mac)
            return await token_ready
        finally:
            discovery.remove_target(target)
            await runner.cleanup()

    async def run(self, set_light, expected_fingerprint, discovery_provider):
        controller = self.controller
        connector = PinnedTCPConnector(
            ssl_context=build_client_ssl_context(self.cert, self.key), expected_fingerprint=expected_fingerprint,
            local_addr=(self.config.advertise_ip, 0),
        )
        url = URL.build(scheme="wss", host=controller.host.strip("[]"), port=controller.control_port, path="/")
        token = None
        async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=15)) as session:
            while True:
                try:
                    if not self.marker.exists() and token is None:
                        discovery = discovery_provider()
                        if discovery is None:
                            await asyncio.sleep(5)
                            continue
                        token = await self.adopt(discovery)
                    headers = {"x-ident": self.mac, "x-mode": "0", "x-type": MODEL,
                               "x-version": self.version, "x-fingerprint": self.fingerprint,
                               "x-adopted": "false" if token else "true",
                               "x-guid": str(uuid.uuid4()), "x-ip": self.config.advertise_ip}
                    if token:
                        headers["x-token"] = token
                    async with session.ws_connect(url, headers=headers, protocols=("ucp4",)) as ws:
                        self.marker.touch(mode=0o600)
                        token = None
                        LOG.info("Connected Protect floodlight %s", self.mac)
                        await self.serve(ws, set_light)
                except aiohttp.WSServerHandshakeError as exc:
                    if token and exc.status in (401, 403):
                        token = None
                    LOG.warning("Protect floodlight handshake returned HTTP %d", exc.status)
                except (aiohttp.ClientError, OSError, TimeoutError, UCP4Error) as exc:
                    LOG.warning("Floodlight connection failed (%s)", type(exc).__name__)
                await asyncio.sleep(5)
