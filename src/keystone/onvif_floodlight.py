"""Expose a paired ONVIF camera's relay output as a Protect UCP4 floodlight."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from xml.sax.saxutils import escape, quoteattr

import aiohttp
from yarl import URL

from .config import Config, normalize_mac
from .floodlight import Floodlight, FloodlightDeviceConfig
from .onvif_discovery import discover_services
from .onvif_events import (
    DEVICEIO,
    EVENTS,
    RELAY_TOPIC,
    _children,
    _Client,
    _Endpoint,
    _ProtocolError,
    listen_motion,
)

LOG = logging.getLogger(__name__)


class Relay:
    def __init__(self, session: aiohttp.ClientSession, camera_id: str, configured_token: str):
        self.session = session
        self.camera_id = camera_id
        self.configured_token = configured_token
        self.stream = ""
        self.connection: tuple[_Client, URL, URL, str] | None = None
        self.lock = asyncio.Lock()

    async def resolve(self, stream_url: str):
        if not stream_url:
            raise _ProtocolError("Camera is not paired")
        if self.connection is not None and self.stream == stream_url:
            return self.connection
        stream = URL(stream_url)
        services = await discover_services(self.session, stream, self.camera_id)
        if DEVICEIO not in services or EVENTS not in services:
            raise _ProtocolError("Camera does not expose DeviceIO and Events")
        client = _Client(self.session, stream.user or "", stream.password or "", challenge=True)
        response = await client.call(_Endpoint(services[DEVICEIO]), "GetRelayOutputs")
        tokens = {item.getAttribute("token") for item in _children(response, "RelayOutputs", DEVICEIO)} - {""}
        token = self.configured_token or (next(iter(tokens)) if len(tokens) == 1 else "")
        if token not in tokens:
            raise _ProtocolError("Camera relay output unavailable or ambiguous")
        self.stream = stream_url
        self.connection = (client, services[DEVICEIO], services[EVENTS], token)
        return self.connection

    async def set(self, stream_url: str, on: bool, duration_ms: int) -> bool:
        if type(on) is not bool or type(duration_ms) is not int or not 0 <= duration_ms < 2**31:
            return False
        async with self.lock:
            try:
                client, endpoint, _, token = await self.resolve(stream_url)
                delay = duration_ms if on else 0
                mode = "Monostable" if delay else "Bistable"
                settings = (f'<rpc:RelayOutput token={quoteattr(token)}><tt:Properties><tt:Mode>{mode}</tt:Mode>'
                            f'<tt:DelayTime>PT{delay // 1000}.{delay % 1000:03d}S</tt:DelayTime><tt:IdleState>open</tt:IdleState>'
                            '</tt:Properties></rpc:RelayOutput>')
                await client.call(_Endpoint(endpoint), "SetRelayOutputSettings", settings)
                state = "active" if on else "inactive"
                await client.call(_Endpoint(endpoint), "SetRelayOutputState",
                                  f"<rpc:RelayOutputToken>{escape(token)}</rpc:RelayOutputToken><rpc:LogicalState>{state}</rpc:LogicalState>")
                return True
            except (aiohttp.ClientError, OSError, TimeoutError, _ProtocolError):
                self.connection = None
                LOG.warning("ONVIF floodlight command failed")
                return False

    async def monitor(self, get_stream: Callable[[], str], report: Callable[[bool | None], None]) -> None:
        task = None
        stream_url = ""
        try:
            while True:
                current = get_stream()
                if current != stream_url or task is None or task.done():
                    if task is not None:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        task = None
                    stream_url = current
                    if current:
                        try:
                            async with self.lock:
                                _, _, events, token = await self.resolve(current)
                            stream = URL(current)

                            async def on_state(active, _stamp, stream_at_subscription=current):
                                if get_stream() == stream_at_subscription:
                                    report(active)
                                return True

                            task = asyncio.create_task(listen_motion(
                                str(events), on_state, username=stream.user or "", password=stream.password or "",
                                source_token=token, property_topic=RELAY_TOPIC,
                            ))
                        except (aiohttp.ClientError, OSError, TimeoutError, _ProtocolError):
                            self.connection = None
                await asyncio.sleep(1)
        finally:
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


async def run_floodlight(config: Config, camera_id: str, name: str, stream_url: str,
                         expected_fingerprint: str, discovery_provider, occupied_addresses: set[tuple[str, str]],
                         active: Callable[[], bool]) -> None:
    """Advertise a light only after verifying the paired camera's ONVIF relay."""
    try:
        mac = normalize_mac(camera_id)
        stream = URL(stream_url)
        if stream.scheme not in ("rtsp", "rtsps") or not stream.host:
            return
    except ValueError:
        return

    settings = config.floodlight
    address = settings.addresses(mac, config.effective_aiport_advertise_ip)
    bind_host, advertise_ip = address

    def conflicts(other: tuple[str, str]) -> bool:
        other_bind, other_ip = other
        return (bind_host == other_bind or "0.0.0.0" in (bind_host, other_bind)
                or advertise_ip == other_ip)

    reserved = (settings.addresses(other_mac, config.effective_aiport_advertise_ip)
                for other_mac in settings.cameras if other_mac != mac)
    if (any(conflicts(other) for other in reserved)
            or (config.device.enabled and config.device.mgmt_port == 8080
                and (config.device.bind_host in ("0.0.0.0", "::", bind_host)
                     or bind_host == "0.0.0.0"))):
        LOG.warning("Floodlight for %s requires a dedicated floodlight address", mac)
        return

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=6), auto_decompress=False) as session:
        relay = Relay(session, mac, "")
        while active():
            try:
                await relay.resolve(stream_url)
            except (aiohttp.ClientError, OSError, TimeoutError, _ProtocolError):
                # An ordinary camera has no relay. Retry slowly for offline or reconfigured devices.
                await asyncio.sleep(60)
                continue
            if not active():
                return
            if any(conflicts(other) for other in occupied_addresses):
                LOG.warning("Floodlight for %s requires a distinct floodlight address", mac)
                await asyncio.sleep(60)
                continue
            occupied_addresses.add(address)
            monitor = None
            try:
                state_dir = config.state_dir / "floodlights" / mac
                light = Floodlight(FloodlightDeviceConfig(f"{name} Floodlight", bind_host, advertise_ip, state_dir, config.controller))

                async def set_light(on, duration_ms):
                    return active() and await relay.set(stream_url, on, duration_ms)

                monitor = asyncio.create_task(
                    relay.monitor(lambda: stream_url if active() else "", light.report),
                    name=f"keystone-relay-events-{mac}",
                )
                await light.run(set_light, expected_fingerprint, discovery_provider)
            except (OSError, ValueError) as exc:
                LOG.warning("Floodlight for %s could not start (%s)", mac, type(exc).__name__)
            finally:
                if monitor is not None:
                    monitor.cancel()
                    await asyncio.gather(monitor, return_exceptions=True)
                occupied_addresses.discard(address)
            await asyncio.sleep(60)
