"""Other Keystone dashboards on the network, summarized for this instance's status page.

Every instance announces its dashboard over mDNS, browses for the others, adds the
``web.peers`` URLs, and polls each ``/api/status`` into a small summary.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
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
MAX_STATUS_BYTES = 1_000_000
MAX_MDNS_PEERS = 32
FORBIDDEN_ERROR = "Forbidden: add this instance's IP to the peer's web.allowed_clients"


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _mac_key(mac: Any) -> str:
    return re.sub(r"[^0-9a-f]", "", str(mac or "").lower())


def summarize_peer_status(status: dict[str, Any]) -> dict[str, Any]:
    """Reduce a peer's ``/api/status`` to what the dashboard shows."""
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
    # An AI Key without an AI Port of its own is connected when its control link is.
    connected = aiport.get("connected") if aiport.get("enabled") else control.get("connected")
    return {
        "name": str(aiport.get("hostname") or ""),
        "mac": str(status.get("mac") or ""),
        "role": "aikey" if control.get("enabled") else "aiport",
        "connected": bool(connected),
        "pairedCameras": len(cameras),
        "framesAnalyzed": sum(cam["framesAnalyzed"] for cam in cameras),
        "cameras": cameras,
    }


def announce_address(bind_host: str, advertise_ip: str) -> str | None:
    """Address to announce the dashboard at, or None when the LAN can't open it there.

    Announce only when the dashboard listens on every address or on the advertised one:
    a dashboard bound elsewhere, like the Home Assistant app's Ingress gateway, would show
    up as unreachable on every other dashboard.
    """
    try:
        advertised = ip_address(advertise_ip)
    except ValueError:
        return None
    if advertised.is_unspecified or advertised.is_loopback:
        return None
    try:
        bind = ip_address(bind_host.strip("[]"))
    except ValueError:
        return None
    if bind.is_unspecified or bind == advertised:
        return str(advertised)
    return None


def _usable_address(address: str) -> bool:
    """Whether another instance can be polled at an address it announced over mDNS."""
    try:
        ip = ip_address(address)
    except ValueError:
        return False
    return not (ip.is_loopback or ip.is_unspecified or ip.is_link_local or ip.is_multicast)


@dataclass(frozen=True)
class _Peer:
    url: str
    source: str  # "config" or "mdns"
    name: str = ""
    role: str | None = None
    mac: str = ""


class PeerService:
    """Announces this dashboard and collects the other dashboards' status."""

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
        self._mac_key = _mac_key(mac)
        self.port = port
        self.address = address
        self.mdns = mdns
        self._manual = [_Peer(url, "config") for url in manual_peers]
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
        if self.mdns:
            try:
                await self._start_mdns()
            except Exception as exc:  # Port 5353 taken, no multicast route, ...
                LOG.warning("mDNS unavailable, dashboard peers limited to web.peers: %s", exc)
                await self._stop_mdns()
        self._task = asyncio.create_task(self._poll_loop())

    async def _start_mdns(self) -> None:
        self._zc = self._zeroconf_factory()
        self._browser = self._browser_factory(
            self._zc.zeroconf, [SERVICE_TYPE], handlers=[self._on_service_change]
        )
        if self.address:
            try:
                await self._announce()
            except Exception as exc:  # Keep finding the others even if they can't find us
                self._info = None
                LOG.warning("Could not announce the dashboard over mDNS: %s", exc)

    async def _announce(self) -> None:
        assert self.address is not None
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
        await self._stop_mdns()  # First, so the browser starts no more resolves
        tasks = [t for t in (self._task, *self._resolving) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._task = None
        self._resolving.clear()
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

    def _full(self, name: str) -> bool:
        """No room for one more dashboard found over mDNS, so a flood can't grow the poll."""
        return name not in self._discovered and len(self._discovered) >= MAX_MDNS_PEERS

    async def _resolve(self, service_type: str, name: str) -> None:
        try:
            await self._add_discovered(service_type, name)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.warning("Could not resolve dashboard %s over mDNS", name, exc_info=True)

    async def _add_discovered(self, service_type: str, name: str) -> None:
        if self._zc is None:
            return
        if self._full(name):
            return
        info = await self._zc.async_get_service_info(service_type, name, RESOLVE_TIMEOUT_MS)
        if info is None or name not in self._live or not info.port:
            return
        props = {
            key.decode("utf-8", "replace"): value.decode("utf-8", "replace")
            for key, value in (info.properties or {}).items()
            if value is not None
        }
        mac = props.get("mac", "")
        if _mac_key(mac) == self._mac_key:
            return  # Our own announcement
        addresses = [a for a in info.parsed_addresses() if _usable_address(a)]
        if not addresses:
            return
        host = next((a for a in addresses if ":" not in a), f"[{addresses[0]}]")
        if self._full(name):  # Checked again: other resolves may have finished meanwhile
            return
        self._discovered[name] = _Peer(
            f"http://{host}:{info.port}", "mdns", props.get("name", ""), props.get("role"), mac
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
        """Each other instance once: not this one, and not twice under two URLs.

        Of the URLs that share a MAC, the first one that answers stands for the instance,
        so a stale web.peers entry or an announcement reusing the MAC can't hide it.
        """
        listed: list[dict[str, Any]] = []
        by_mac: dict[str, int] = {}
        for peer in self._peers():
            summary = self._summaries.get(peer.url)
            if summary is None:
                continue
            mac = _mac_key(summary.get("mac"))
            if mac and mac == self._mac_key:
                continue
            if not mac:
                listed.append(summary)
            elif mac not in by_mac:
                by_mac[mac] = len(listed)
                listed.append(summary)
            elif summary["reachable"] and not listed[by_mac[mac]]["reachable"]:
                listed[by_mac[mac]] = summary
        return listed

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
            "mac": peer.mac or previous.get("mac") or "",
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
                    body = bytearray()
                    async for chunk in resp.content.iter_chunked(64 * 1024):
                        body += chunk
                        if len(body) > MAX_STATUS_BYTES:
                            break
                    if len(body) > MAX_STATUS_BYTES:
                        summary["error"] = "Status response too large"
                    else:
                        data = json.loads(body)
                        if not isinstance(data, dict):
                            raise ValueError("not a JSON object")
                        fresh = summarize_peer_status(data)
                        fresh["name"] = fresh["name"] or summary["name"]
                        fresh["mac"] = fresh["mac"] or summary["mac"]
                        summary.update(fresh, reachable=True)
        except TimeoutError:
            summary["error"] = "Timed out"
        except aiohttp.ClientError as exc:
            reason = getattr(getattr(exc, "os_error", None), "strerror", None)
            summary["error"] = f"Unreachable: {reason or type(exc).__name__}"
        except ValueError:
            summary["error"] = "Invalid status response"
        except Exception:  # One odd peer must not hide the others
            LOG.warning("Dashboard peer %s status check failed", peer.url, exc_info=True)
            summary["error"] = "Status check failed"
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
