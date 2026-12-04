"""Tests for the UDP discovery service unicast lifecycle."""

from __future__ import annotations

import asyncio

from keystone.discovery import DiscoveryService, DiscoveryTarget


class _FakeTransport:
    def __init__(self) -> None:
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.packet = asyncio.Event()

    def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
        self.sent.append((data, addr))
        self.packet.set()

    def close(self) -> None:
        pass


async def test_unicast_announce_loop_restarts_after_all_adopted():
    adopted = True
    target = DiscoveryTarget(
        mac="AA:BB:CC:DD:EE:FF",
        advertise_ip="192.0.2.10",
        hostname="keystone",
        info_provider=lambda: {"mac": "AA:BB:CC:DD:EE:FF"},
        adopted_provider=lambda: adopted,
    )
    svc = DiscoveryService(
        port=0,
        targets=[target],
        unicast_controller_host="192.0.2.1",
        unicast_controller_port=10001,
        unicast_interval_s=0.01,
    )
    transport = _FakeTransport()
    svc._transport = transport  # type: ignore[assignment]
    svc._unicast_task = asyncio.create_task(svc._unicast_announce_loop())
    try:
        await asyncio.wait_for(svc._unicast_task, timeout=1)
        assert svc._unicast_task.done()
        assert transport.sent == []

        adopted = False
        svc.ensure_unicast_announce_loop()
        task = svc._unicast_task
        assert task is not None and not task.done()
        await asyncio.wait_for(transport.packet.wait(), timeout=1)
        assert transport.sent
    finally:
        await svc.stop()
