"""Read-only Ubiquiti v1 UDP discovery responder (port 10001 / multicast 233.89.188.1)."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

LOG = logging.getLogger(__name__)

DISCOVERY_PORT = 10001
DISCOVERY_MCAST_GROUP = "233.89.188.1"
_HEADER = struct.Struct(">BBH")
_TLV = struct.Struct(">BH")


def _mac_bytes(mac: str) -> bytes:
    cleaned = mac.replace(":", "").replace("-", "").strip()
    if len(cleaned) != 12:
        raise ValueError(f"Invalid MAC: {mac!r}")
    return bytes.fromhex(cleaned)


def parse_discovery_query(wire: bytes, mac: str) -> int | None:
    """Return command (0 or 4) for valid v1 discovery queries, else None."""
    if len(wire) < 4 or len(wire) > 64:
        return None
    version, command, length = _HEADER.unpack_from(wire)
    if version != 1 or len(wire) != 4 + length:
        return None
    if command == 0 and length == 0:
        return 0
    if command == 4 and length == 6 and wire[4:] == _mac_bytes(mac):
        return 4
    return None


def build_discovery_response(
    info: dict[str, Any],
    *,
    ip: str,
    hostname: str,
    adopted: bool,
    command: int = 0,
) -> bytes:
    """Build a Ubiquiti v1 TLV discovery response packet for an AI Key."""
    mac = _mac_bytes(info["mac"])
    addr = ipaddress.IPv4Address(ip)
    uptime = max(0, min(int(info.get("uptime", 0)), 0xFFFFFFFF))
    sysid = int(str(info.get("sysid", "0xa5f0")), 16)
    platform = str(info.get("type", "UP-AI-KEY"))
    version = str(info.get("version", "2.2.8"))

    fields = [
        (0x02, mac + addr.packed),
        (0x01, mac),
        (0x0A, struct.pack(">I", uptime)),
        (0x0B, hostname.encode("utf-8")[:63]),
        (0x0C, platform.encode("utf-8")[:63]),
        (0x17, struct.pack(">I", int(not adopted))),
        (0x03, version.encode("utf-8")[:127]),
        (0x10, struct.pack("<H", sysid)),
    ]
    payload = b"".join(_TLV.pack(kind, len(val)) + val for kind, val in fields)
    return _HEADER.pack(1, command, len(payload)) + payload


@dataclass
class DiscoveryTarget:
    """Single virtual UniFi device advertised by the UDP 10001 discovery responder."""

    mac: str
    advertise_ip: str
    hostname: str
    info_provider: Callable[[], dict[str, Any]]
    adopted_provider: Callable[[], bool]


class DiscoveryProtocol(asyncio.DatagramProtocol):
    def __init__(self, targets: list[DiscoveryTarget]) -> None:
        self._targets = targets
        self._transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if self._transport is None:
            return
        for target in self._targets:
            cmd = parse_discovery_query(data, target.mac)
            if cmd is None:
                continue
            try:
                reply = build_discovery_response(
                    target.info_provider(),
                    ip=target.advertise_ip,
                    hostname=target.hostname,
                    adopted=target.adopted_provider(),
                    command=cmd,
                )
                self._transport.sendto(reply, addr)
                LOG.debug(
                    "Answered v1 discovery cmd=%d for %s (%s) from %s:%d",
                    cmd,
                    target.hostname,
                    target.mac,
                    addr[0],
                    addr[1],
                )
            except Exception as exc:
                LOG.debug("Failed to answer discovery query for %s: %s", target.mac, exc)


class DiscoveryService:
    """Async UDP 10001 discovery listener (unicast + optional multicast join)."""

    def __init__(
        self,
        *,
        port: int,
        targets: list[DiscoveryTarget] | None = None,
        mac: str = "",
        advertise_ip: str = "",
        hostname: str = "",
        info_provider: Callable[[], dict[str, Any]] | None = None,
        adopted_provider: Callable[[], bool] | None = None,
    ) -> None:
        self._port = port
        if targets is not None:
            self._targets = list(targets)
        else:
            assert info_provider is not None and adopted_provider is not None
            self._targets = [
                DiscoveryTarget(
                    mac=mac,
                    advertise_ip=advertise_ip,
                    hostname=hostname,
                    info_provider=info_provider,
                    adopted_provider=adopted_provider,
                )
            ]
        self._transport: asyncio.DatagramTransport | None = None

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        sock.bind(("0.0.0.0", self._port))
        self._join_multicast(sock)
        sock.setblocking(False)
        self._transport, _ = await loop.create_datagram_endpoint(
            lambda: DiscoveryProtocol(self._targets),
            sock=sock,
        )
        summary = ", ".join(f"{t.hostname}@{t.advertise_ip}({t.mac})" for t in self._targets)
        LOG.info("UDP discovery listening on 0.0.0.0:%d (advertising %s)", self._port, summary)

    def _join_multicast(self, sock: socket.socket) -> None:
        """Join Ubiquiti multicast discovery on advertised LAN interfaces, falling back to 0.0.0.0."""
        ifaces: list[str] = []
        for target in self._targets:
            try:
                addr = ipaddress.IPv4Address(target.advertise_ip)
            except ValueError:
                continue
            if not (addr.is_loopback or addr.is_unspecified or addr.is_multicast):
                ip_str = str(addr)
                if ip_str not in ifaces:
                    ifaces.append(ip_str)

        joined = False
        last_exc: OSError | None = None
        for iface in ifaces or ["0.0.0.0"]:
            try:
                mreq = socket.inet_aton(DISCOVERY_MCAST_GROUP) + socket.inet_aton(iface)
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                joined = True
            except OSError as exc:
                last_exc = exc
        if not joined and ifaces:
            try:
                mreq = socket.inet_aton(DISCOVERY_MCAST_GROUP) + socket.inet_aton("0.0.0.0")
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                joined = True
            except OSError as exc:
                last_exc = exc
        if not joined and last_exc is not None:
            LOG.warning(
                "Multicast join on %s skipped (%s); unicast UDP %d active",
                DISCOVERY_MCAST_GROUP,
                last_exc,
                self._port,
            )

    async def stop(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None
