"""Other Keystone dashboards on the network, summarized for the AI Key's status page.

Every instance announces its dashboard over mDNS. The AI Key also browses for the others,
adds the ``web.peers`` URLs, and polls each ``/api/status`` into a small summary.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from zeroconf import ServiceStateChange
from zeroconf.asyncio import AsyncServiceBrowser, AsyncServiceInfo, AsyncZeroconf

from .brand import APP_SLUG, APP_VERSION, USER_AGENT

LOG = logging.getLogger(__name__)

SERVICE_TYPE = f"_{APP_SLUG}._tcp.local."
POLL_INTERVAL_SECONDS = 10.0
FETCH_TIMEOUT_SECONDS = 3.0
RESOLVE_TIMEOUT_MS = 3000
FORBIDDEN_ERROR = "Forbidden: add this AI Key's IP to the peer's web.allowed_clients"


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def summarize_peer_status(status: dict[str, Any]) -> dict[str, Any]:
    """Reduce a peer's ``/api/status`` to what the AI Key dashboard shows."""
    aiport = status.get("aiport") if isinstance(status.get("aiport"), dict) else {}
    control = status.get("control") if isinstance(status.get("control"), dict) else {}
    paired = aiport.get("pairedCameras")
    cameras = [
        {
            "deviceId": str(cam.get("deviceId") or ""),
            "name": str(cam.get("name") or ""),
            "framesAnalyzed": _int(cam.get("framesAnalyzed")),
        }
        for cam in (paired if isinstance(paired, list) else [])
        if isinstance(cam, dict)
    ]
    return {
        "name": str(aiport.get("hostname") or ""),
        "role": "aikey" if control.get("enabled") else "aiport",
        "connected": bool(aiport.get("connected")),
        "pairedCameras": len(cameras),
        "framesAnalyzed": sum(cam["framesAnalyzed"] for cam in cameras),
        "cameras": cameras,
    }


def announce_address(bind_host: str, advertise_ip: str) -> str | None:
    """Address to announce the dashboard at, or None when it only listens on loopback."""
    try:
        bind = ip_address(bind_host.strip("[]"))
    except ValueError:
        bind = None
    if bind_host == "localhost" or (bind is not None and bind.is_loopback):
        return None
    if bind is not None and not bind.is_unspecified:
        return str(bind)  # Bound to one address: only that one serves the dashboard
    try:
        advertised = ip_address(advertise_ip)
    except ValueError:
        return None
    if advertised.is_unspecified or advertised.is_loopback:
        return None
    return str(advertised)


@dataclass(frozen=True)
class _Peer:
    url: str
    source: str  # "config" or "mdns"
    name: str = ""
    role: str | None = None


class PeerService:
    """Announces this dashboard and, on the AI Key, collects the other dashboards' status."""

    def __init__(
        self,
        *,
        role: str,
        name: str,
        mac: str,
        port: int,
        address: str | None,
        manual_peers: list[str],
        mdns: bool,
        poll_interval: float = POLL_INTERVAL_SECONDS,
        fetch_timeout: float = FETCH_TIMEOUT_SECONDS,
        zeroconf_factory: Callable[[], Any] = AsyncZeroconf,
        browser_factory: Callable[..., Any] = AsyncServiceBrowser,
    ) -> None:
        self.role = role
        self.name = name
        self.mac = mac
        self.port = port
        self.address = address
        self.mdns = mdns
        self.collects = role == "aikey"
        self._manual = [_Peer(url, "config") for url in manual_peers] if self.collects else []
        self._poll_interval = poll_interval
        self._fetch_timeout = fetch_timeout
        self._zeroconf_factory = zeroconf_factory
        self._browser_factory = browser_factory
        self._zc: Any = None
        self._info: AsyncServiceInfo | None = None
        self._browser: Any = None
        self._live: set[str] = set()  # mDNS names currently present
        self._discovered: dict[str, _Peer] = {}
        self._summaries: dict[str, dict[str, Any]] = {}
        self._session: aiohttp.ClientSession | None = None
        self._task: asyncio.Task | None = None
        self._resolving: set[asyncio.Task] = set()
        self._wake = asyncio.Event()

    async def start(self) -> None:
        if self.mdns and (self.address or self.collects):
            try:
                await self._start_mdns()
            except Exception as exc:  # Port 5353 taken, no multicast route, ...
                LOG.warning("mDNS unavailable, dashboard peers limited to web.peers: %s", exc)
                await self._stop_mdns()
        if self.collects:
            self._task = asyncio.create_task(self._poll_loop())

    async def _start_mdns(self) -> None:
        self._zc = self._zeroconf_factory()
        if self.address:
            self._info = AsyncServiceInfo(
                SERVICE_TYPE,
                f"{self.name}.{SERVICE_TYPE}",
                port=self.port,
                properties={
                    "role": self.role,
                    "name": self.name,
                    "mac": self.mac,
                    "version": APP_VERSION,
                },
                server=f"{APP_SLUG}-{self.mac.replace(':', '').lower()}.local.",
                parsed_addresses=[self.address],
            )
            await self._zc.async_register_service(self._info, allow_name_change=True)
            LOG.info("Announcing dashboard over mDNS at %s:%d", self.address, self.port)
        if self.collects:
            self._browser = self._browser_factory(
                self._zc.zeroconf, [SERVICE_TYPE], handlers=[self._on_service_change]
            )

    async def _stop_mdns(self) -> None:
        zc, info, browser = self._zc, self._info, self._browser
        self._zc = self._info = self._browser = None
        with contextlib.suppress(Exception):
            if browser is not None:
                await browser.async_cancel()
        with contextlib.suppress(Exception):
            if zc is not None and info is not None:
                await zc.async_unregister_service(info)
        with contextlib.suppress(Exception):
            if zc is not None:
                await zc.async_close()

    async def stop(self) -> None:
        tasks = [t for t in (self._task, *self._resolving) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._task = None
        self._resolving.clear()
        await self._stop_mdns()
        if self._session is not None:
            await self._session.close()
            self._session = None

    def _on_service_change(
        self, zeroconf: Any, service_type: str, name: str, state_change: ServiceStateChange
    ) -> None:
        if state_change is ServiceStateChange.Removed:
            self._live.discard(name)
            self._discovered.pop(name, None)
            return
        self._live.add(name)
        task = asyncio.create_task(self._resolve(service_type, name))
        self._resolving.add(task)
        task.add_done_callback(self._resolving.discard)

    async def _resolve(self, service_type: str, name: str) -> None:
        if self._zc is None:
            return
        info = await self._zc.async_get_service_info(service_type, name, RESOLVE_TIMEOUT_MS)
        if info is None or name not in self._live or not info.port:
            return
        props = {
            key.decode("utf-8", "replace"): value.decode("utf-8", "replace")
            for key, value in (info.properties or {}).items()
            if value is not None
        }
        if props.get("mac", "").lower() == self.mac.lower():
            return  # Our own announcement
        addresses = info.parsed_addresses()
        if not addresses:
            return
        host = next((a for a in addresses if ":" not in a), f"[{addresses[0]}]")
        self._discovered[name] = _Peer(
            f"http://{host}:{info.port}", "mdns", props.get("name", ""), props.get("role")
        )
        self._wake.set()

    def _peers(self) -> list[_Peer]:
        peers = list(self._manual)
        urls = {peer.url for peer in peers}
        for peer in sorted(self._discovered.values(), key=lambda p: (p.name, p.url)):
            if peer.url not in urls:
                urls.add(peer.url)
                peers.append(peer)
        return peers

    def status(self) -> list[dict[str, Any]]:
        return [self._summaries[p.url] for p in self._peers() if p.url in self._summaries]

    async def refresh(self) -> None:
        """Poll every peer once, in parallel."""
        peers = self._peers()
        if self._session is None:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self._fetch_timeout),
                headers={"User-Agent": USER_AGENT},
            )
        results = await asyncio.gather(*(self._fetch(peer) for peer in peers))
        self._summaries = {peer.url: result for peer, result in zip(peers, results, strict=True)}

    async def _fetch(self, peer: _Peer) -> dict[str, Any]:
        previous = self._summaries.get(peer.url, {})
        summary: dict[str, Any] = {
            "url": peer.url,
            "name": previous.get("name") or peer.name or urlsplit(peer.url).hostname or peer.url,
            "role": peer.role or previous.get("role"),
            "source": peer.source,
            "reachable": False,
            "error": None,
            "connected": False,
            "pairedCameras": 0,
            "framesAnalyzed": 0,
            "cameras": [],
        }
        assert self._session is not None
        try:
            async with self._session.get(f"{peer.url}/api/status", allow_redirects=False) as resp:
                if resp.status == 403:
                    summary["error"] = FORBIDDEN_ERROR
                elif resp.status != 200:
                    summary["error"] = f"HTTP {resp.status}"
                else:
                    data = await resp.json(content_type=None)
                    if not isinstance(data, dict):
                        raise ValueError("not a JSON object")
                    fresh = summarize_peer_status(data)
                    fresh["name"] = fresh["name"] or summary["name"]
                    summary.update(fresh, reachable=True)
        except TimeoutError:
            summary["error"] = "Timed out"
        except aiohttp.ClientError as exc:
            reason = getattr(getattr(exc, "os_error", None), "strerror", None)
            summary["error"] = f"Unreachable: {reason or type(exc).__name__}"
        except ValueError:
            summary["error"] = "Invalid status response"
        summary["updatedAt"] = int(time.time() * 1000)
        return summary

    async def _poll_loop(self) -> None:
        while True:
            try:
                await self.refresh()
            except Exception:
                LOG.exception("Dashboard peer poll failed")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), self._poll_interval)
            self._wake.clear()
