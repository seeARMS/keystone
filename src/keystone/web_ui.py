"""Operational status dashboard and JSON API for monitoring Keystone.

The dashboard itself is a React + shadcn/ui single-page app (source in ``web/``)
compiled to one self-contained HTML file, ``keystone/ui/index.html``. This module
serves that file with the current status embedded as a JSON seed, so the page
paints instantly and then refreshes itself from the JSON endpoints below.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import html
import json
import logging
import math
import re
import sqlite3
import time
from collections.abc import Callable, Iterable
from functools import lru_cache
from html.parser import HTMLParser
from importlib import resources
from ipaddress import ip_address
from typing import Any

from aiohttp import web
from aiohttp.typedefs import Handler

from .auth import AuthRateLimiter, normalize_ip
from .brand import APP_NAME
from .config import (
    ADDRESS_FIELDS,
    CREDENTIAL_FIELDS,
    Config,
    _merge_dict,
    merge_site_mappings,
    read_sites_overlay,
    sites_from_mapping,
    write_sites_overlay,
)
from .history import HistoryStore
from .history_query import HistoryQuery, query_history
from .metrics import CONTENT_TYPE as METRICS_CONTENT_TYPE
from .metrics import render_metrics
from .peer_networks import parse_peer_network

LOG = logging.getLogger(__name__)

_SAFE_THUMB_RE = re.compile(r"^data:image/(?:jpeg|png|webp);base64,[A-Za-z0-9+/=]+$")
_MAX_RENDER_THUMB_CHARS = 20_000
_MAX_SEED_ITEMS = 60

_SEED_PLACEHOLDER = "<!--keystone:initial-data-->"


_SCRIPT_TYPE_KEYWORDS = frozenset({"", "module", "importmap", "speculationrules"})
_JS_MIME_TYPES = frozenset(
    {
        "application/ecmascript",
        "application/javascript",
        "application/x-ecmascript",
        "application/x-javascript",
        "text/ecmascript",
        "text/javascript",
        "text/javascript1.0",
        "text/javascript1.1",
        "text/javascript1.2",
        "text/javascript1.3",
        "text/javascript1.4",
        "text/javascript1.5",
        "text/jscript",
        "text/livescript",
        "text/x-ecmascript",
        "text/x-javascript",
    }
)


class _InlineScriptExtractor(HTMLParser):
    """Extract executable inline ``<script>`` bodies using an HTML parser (not regex)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.bodies: list[str] = []
        self._chunks: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        # HTML5 first-attribute-wins semantics when an attribute name is repeated.
        attr_map: dict[str, str] = {}
        for k, v in attrs:
            attr_map.setdefault(k.lower(), (v or "").strip().lower())
        if "src" in attr_map:
            return
        raw_type = attr_map.get("type", "")
        media_type = raw_type.split(";", 1)[0].strip()
        if raw_type not in _SCRIPT_TYPE_KEYWORDS and media_type not in _JS_MIME_TYPES:
            return
        self._chunks = []

    def handle_data(self, data: str) -> None:
        if self._chunks is not None:
            self._chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._chunks is not None and tag.lower() == "script":
            body = "".join(self._chunks)
            if body:
                self.bodies.append(body)
            self._chunks = None


def _extract_inline_scripts(document: str) -> list[str]:
    parser = _InlineScriptExtractor()
    parser.feed(document)
    parser.close()
    return parser.bodies


def _safe_thumb_uri(raw: Any) -> str | None:
    if not isinstance(raw, str) or len(raw) > _MAX_RENDER_THUMB_CHARS:
        return None
    if _SAFE_THUMB_RE.match(raw):
        return raw
    return None


def _safe_json_for_script(data: Any) -> str:
    """JSON that cannot terminate the surrounding <script> element or open a comment."""
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


def _clean_items(items: Any) -> list[dict[str, Any]]:
    """Bound the seed size and drop any thumbnail that isn't a small raster data URI."""
    cleaned: list[dict[str, Any]] = []
    if not isinstance(items, list):
        return cleaned
    for raw in items[:_MAX_SEED_ITEMS]:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        if "thumbnail" in item:
            safe = _safe_thumb_uri(item.get("thumbnail"))
            if safe:
                item["thumbnail"] = safe
            else:
                item.pop("thumbnail", None)
        cleaned.append(item)
    return cleaned


_FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
</head>
<body style="font:14px/1.5 system-ui,sans-serif;max-width:40rem;margin:4rem auto;padding:0 1rem">
<h1 style="font-size:20px">{title}</h1>
<p>The dashboard bundle (<code>keystone/ui/index.html</code>) is missing from this install.
Build it with <code>cd web &amp;&amp; npm ci &amp;&amp; npm run build</code>.</p>
<p>The JSON API still works: <a href="api/status">/api/status</a>, <a href="api/events">/api/events</a>,
<a href="api/activity">/api/activity</a>.</p>
{seed}
</body>
</html>
"""


@lru_cache(maxsize=1)
def _load_template() -> str | None:
    try:
        return resources.files("keystone").joinpath("ui", "index.html").read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return None


@lru_cache(maxsize=1)
def _content_security_policy() -> str:
    """CSP that allows exactly the bundle's inline scripts (by hash) and nothing remote."""
    template = _load_template() or ""
    hashes = [
        f"'sha256-{base64.b64encode(hashlib.sha256(body.encode('utf-8')).digest()).decode('ascii')}'"
        for body in _extract_inline_scripts(template)
    ]
    script_src = " ".join(hashes) if hashes else "'none'"
    return (
        "default-src 'none'; "
        f"script-src {script_src}; "
        "style-src 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src data:; "
        "connect-src 'self'; "
        # Home Assistant Ingress frames the page from the same origin.
        "base-uri 'none'; form-action 'none'; frame-ancestors 'self'"
    )


def _render_dashboard(
    status: dict[str, Any],
    events: list[dict[str, Any]],
    activity: list[dict[str, Any]] | None = None,
    *,
    generated_at_ms: int | None = None,
    demo: dict[str, Any] | None = None,
) -> str:
    """Return the dashboard HTML with the current state embedded as a JSON seed.

    The same document works when served (it then polls ``/api/*`` every few
    seconds) and when saved to disk, where it renders as a static snapshot.
    ``demo`` (``{"link": url | None, "queue": [events]}``) marks sample data:
    the page then never polls, animates its counters, and releases the queued
    events one at a time.
    """
    status = status if isinstance(status, dict) else {}
    payload = {
        "generatedAt": int(generated_at_ms if generated_at_ms is not None else time.time() * 1000),
        "status": status,
        "events": _clean_items(events),
        "activity": _clean_items(activity if activity is not None else []),
    }
    if demo is not None:
        link = demo.get("link")
        payload["demo"] = {
            "link": link if isinstance(link, str) and link.startswith(("https://", "http://", "/")) else None,
            "queue": _clean_items(demo.get("queue") or []),
        }
    seed = (
        '<script id="keystone-initial-data" type="application/json">'
        f"{_safe_json_for_script(payload)}</script>"
    )

    template = _load_template()
    if template is None:
        title = html.escape(str(status.get("app") or APP_NAME))
        return _FALLBACK_HTML.format(title=title, seed=seed)
    if _SEED_PLACEHOLDER in template:
        return template.replace(_SEED_PLACEHOLDER, seed, 1)
    return template.replace("</body>", f"{seed}</body>", 1)


def create_status_app(
    status_provider: Callable[[], dict[str, Any]],
    events_provider: Callable[[], list[dict[str, Any]]] | None = None,
    activity_provider: Callable[[], list[dict[str, Any]]] | None = None,
    *,
    config: Config | None = None,
    history: HistoryStore | None = None,
    allowed_clients: Iterable[str] = (),
) -> web.Application:
    networks = [parse_peer_network(entry) for entry in allowed_clients]

    @web.middleware
    async def only_allowed_clients(request: web.Request, handler: Handler) -> web.StreamResponse:
        remote = normalize_ip(request.remote)
        allowed = remote is not None and any(ip_address(remote) in network for network in networks)
        # Liveness probes, such as the Linux installer's, may come from outside the list.
        if not allowed and request.path != "/healthz":
            raise web.HTTPForbidden(text="This client is not allowed to open the dashboard")
        return await handler(request)

    app = web.Application(middlewares=[only_allowed_clients] if networks else [])

    if history is None and events_provider is None:
        raise ValueError("A history store or events provider is required")

    def _uses_live_history() -> bool:
        if history is None or history.pending_writes:
            return True
        dropped = history.dropped_activity_times
        if not dropped:
            return False
        # Rejected records stay visible for as long as their live buffers retain them.
        return any(
            item.get("timestamp") in dropped
            for provider in (events_provider, activity_provider) if provider
            for item in provider()
        )

    async def _get_recent(
        archived: Callable[[], list[dict[str, Any]]] | None,
        live: Callable[[], list[dict[str, Any]]] | None,
    ) -> list[dict[str, Any]]:
        if archived and not _uses_live_history():
            try:
                return await asyncio.to_thread(archived)
            except (sqlite3.Error, OSError):
                pass
        if live:
            return live()
        raise web.HTTPServiceUnavailable(text="Activity history is unavailable")

    async def _get_events() -> list[dict[str, Any]]:
        return await _get_recent(history.latest_events if history else None, events_provider)

    async def _get_activity() -> list[dict[str, Any]]:
        return await _get_recent(
            history.latest_activity if history else None, activity_provider or events_provider
        )

    async def index(_request: web.Request) -> web.Response:
        events = await _get_events()
        activity = await _get_activity() if history is not None or activity_provider else None
        resp = web.Response(
            text=_render_dashboard(status_provider(), events, activity),
            content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": _content_security_policy(),
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
            },
        )
        resp.enable_compression()
        return resp

    async def api_status(_request: web.Request) -> web.Response:
        return web.json_response(status_provider())

    async def api_events(_request: web.Request) -> web.Response:
        return web.json_response({"events": await _get_events()})

    async def api_activity(_request: web.Request) -> web.Response:
        return web.json_response({"activity": await _get_activity()})

    async def api_history(request: web.Request) -> web.Response:
        assert history is not None
        try:
            query = HistoryQuery.parse(request.query)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if history.pending_writes:
            await asyncio.to_thread(history.retry_pending)
        if _uses_live_history():
            raise web.HTTPServiceUnavailable(text="Activity history is incomplete; showing live activity")
        try:
            result = await asyncio.to_thread(query_history, history, query)
        except (sqlite3.Error, OSError) as exc:
            raise web.HTTPServiceUnavailable(text="Activity history is unavailable") from exc
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def healthz(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def metrics(_request: web.Request) -> web.Response:
        return web.Response(
            text=render_metrics(status_provider()),
            headers={"Content-Type": METRICS_CONTENT_TYPE, "Cache-Control": "no-store"},
        )

    def _sites_snapshot(*, full: bool = False) -> list[dict[str, Any]]:
        if config is None:
            return []
        merged = read_sites_overlay(config.state_dir)
        for site in config.sites.values():
            entry = {
                "id": site.id,
                "enabled": site.enabled,
                "controller_host": site.controller_host,
                "controller_ips": list(site.controller_ips),
                "mask_prefix": site.mask_prefix,
                "aliases": list(site.aliases),
                "trusted_peers": list(site.trusted_peers),
            }
            merged[site.id] = entry | (merged.get(site.id) or {})
        # Per-site integration keys are credentials: they are never returned to a
        # browser, not even to an authorized reader (the overlay stores them for
        # the poller, the API does not echo them back).
        for entry in merged.values():
            entry.pop("api_key", None)
            entry.pop("api_fingerprint", None)
        if not full:
            # Console topology (hosts, IPs, adoption CIDRs) only for authorized
            # readers — LAN exposure must not leak the adoption guard.
            keep = ("id", "enabled", "mask_prefix")
            return [{k: v for k, v in merged[k].items() if k in keep} for k in sorted(merged)]
        return [merged[k] for k in sorted(merged)]

    async def api_sites(request: web.Request) -> web.Response:
        # The full view carries console hosts, IPs and adoption CIDRs, so it is
        # gated exactly like a write: loopback/TLS AND the admin token. Otherwise
        # the topology would cross the network in clear text on a plain read.
        full = _sites_write_allowed_from(request) and await _sites_token_ok(request)
        return web.json_response(
            {"sites": _sites_snapshot(full=full)},
            headers={"Cache-Control": "no-store"},
        )

    sites_write_lock = asyncio.Lock()
    sites_token_limiter = AuthRateLimiter()

    async def _sites_token_ok(request: web.Request) -> bool:
        """Rate-limited x-token check shared by GET(full)/PUT /api/sites.

        Only a PRESENT-but-wrong token counts as a failure: a tokenless read is
        the normal dashboard poll, and behind a shared proxy IP (Home Assistant
        ingress) recording those would lock out writes for everyone. A non-ASCII
        token must answer 401, not raise TypeError out of compare_digest.
        """
        got = str(request.headers.get("x-token") or "").strip()
        if not got:
            return False
        blocked = sites_token_limiter.check_blocked(request.remote)
        if blocked:
            raise web.HTTPTooManyRequests(
                text="Too many site token attempts",
                headers={"Retry-After": str(max(1, math.ceil(blocked)))},
            )
        expected = ((config.web.admin_token if config else "") or "").strip()
        ok = bool(expected) and hmac.compare_digest(
            got.encode("utf-8", "surrogatepass"), expected.encode("utf-8", "surrogatepass")
        )
        if ok:
            sites_token_limiter.record_success(request.remote)
        else:
            sites_token_limiter.record_failure(request.remote)
        return ok

    def _sites_write_allowed_from(request: web.Request) -> bool:
        """Site topology reads/writes require loopback or TLS.

        A same-host plain-HTTP reverse proxy appears as 127.0.0.1, so any request
        carrying a proxy marker header is treated as remote unless it arrived over
        TLS: HTTPS is required behind a proxy, or bind Keystone to loopback and
        reach it through an SSH tunnel instead.
        """
        if request.secure:
            return True
        if any(
            request.headers.get(h)
            for h in (
                "X-Forwarded-For",
                "Forwarded",
                "X-Real-IP",
                "Via",
                "X-Forwarded-Proto",
                "X-Forwarded-Host",
            )
        ):
            return False
        peer = normalize_ip(request.remote or "")
        return peer in {"127.0.0.1", "::1"}

    async def api_sites_write(request: web.Request) -> web.Response:
        if config is None or not config.web.admin_token:
            raise web.HTTPServiceUnavailable(
                text="Set web.admin_token to allow dashboard site edits"
            )
        if not _sites_write_allowed_from(request):
            raise web.HTTPForbidden(
                text="Site edits require a loopback connection or TLS"
            )
        if not await _sites_token_ok(request):
            raise web.HTTPUnauthorized(text="Missing or incorrect dashboard write token")
        try:
            payload = await request.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise web.HTTPBadRequest(text="Body must be a JSON object") from exc
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(text="Body must be a JSON object")
        sites_raw = payload.get("sites")
        if not isinstance(sites_raw, dict):
            raise web.HTTPBadRequest(text="'sites' must be an object keyed by site id")
        merged = read_sites_overlay(config.state_dir)
        for site_id, entry in sites_raw.items():
            if not isinstance(entry, dict):
                raise web.HTTPBadRequest(text=f"sites.{site_id} must be an object")
            # Credentials are never accepted from the browser: per-site keys and
            # pins belong in config.yaml, and accepting them here would both store
            # them in the overlay and echo them back through the site list.
            # Imported from config so this guard cannot drift from the fields
            # merge_site_mappings strips.
            for secret in CREDENTIAL_FIELDS:
                if secret in entry:
                    raise web.HTTPBadRequest(
                        text=f"sites.{site_id}.{secret} cannot be set from the dashboard; "
                        "configure it in config.yaml"
                    )
            # A site defined in config.yaml carries its credentials from there.
            # Repointing it at a different console through the dashboard would
            # send that key (and its pin) to a host the browser chose, and
            # widening trusted_peers would change who may adopt it.
            file_entry = config.sites_file_mapping.get(str(site_id).strip().lower()) or {}
            if any(file_entry.get(f) for f in CREDENTIAL_FIELDS):
                for field in ADDRESS_FIELDS:
                    if field in entry and entry[field] != file_entry.get(field):
                        raise web.HTTPBadRequest(
                            text=f"sites.{site_id}.{field} cannot be changed from the dashboard "
                            "while this site's credentials come from config.yaml; edit "
                            "config.yaml instead"
                        )
            # Merge the patch into the existing entry instead of replacing it: the
            # dashboard only knows id/enabled/mask_prefix, so a wholesale replace
            # would drop controller_host, controller_ips, aliases and trusted_peers.
            existing = merged.get(str(site_id))
            base_entry = dict(existing) if isinstance(existing, dict) else {}
            base_entry.update(entry)
            merged[str(site_id)] = base_entry
        candidate = Config()
        # Carry the LIVE primary host into validation: a bare Config() defaults
        # controller.host to 192.168.1.1, so a site pointing at the real primary
        # would slip past the primary-host guard and overwrite its pin.
        candidate.controller.host = config.controller.host
        _merge_dict(candidate, {"sites": merged})
        try:
            candidate.validate_sites()
        except ValueError as exc:
            raise web.HTTPBadRequest(text=f"Invalid sites: {exc}") from exc
        async with sites_write_lock:
            # Re-read and re-merge inside the lock so two concurrent PUTs
            # cannot each clobber the other's sites.
            current = read_sites_overlay(config.state_dir)
            final: dict[str, dict[str, Any]] = {
                str(k): dict(v) for k, v in current.items() if isinstance(v, dict)
            }
            # Patch semantics: the dashboard sends only the fields it owns
            # (usually just `enabled`), so merge into the stored entry rather
            # than replacing it and losing controller_host and friends.
            for site_id, patch in sites_raw.items():
                key = str(site_id)
                if patch is None:
                    final.pop(key, None)
                    continue
                base = dict(final.get(key) or {})
                base.update(patch)
                final[key] = base
            # config.yaml sites are not part of the overlay: keep them in the live
            # config so a dashboard save cannot drop them (their _site_connect
            # loops would otherwise end).
            live = merge_site_mappings(config.sites_file_mapping, final)
            recheck = Config()
            recheck.controller.host = config.controller.host  # live primary host, not the default
            _merge_dict(recheck, {"sites": live})
            try:
                recheck.validate_sites()
            except ValueError as exc:
                raise web.HTTPBadRequest(text=f"Invalid sites: {exc}") from exc
            await asyncio.to_thread(write_sites_overlay, config.state_dir, final)
            config.sites = sites_from_mapping(live)
        LOG.info("Dashboard updated sites (%d site(s) configured)", len(live))
        return web.json_response({"sites": _sites_snapshot()}, headers={"Cache-Control": "no-store"})

    app.router.add_get("/", index)
    app.router.add_get("/api/sites", api_sites)
    app.router.add_put("/api/sites", api_sites_write)
    app.router.add_get("/api/status", api_status)
    app.router.add_get("/api/events", api_events)
    app.router.add_get("/api/activity", api_activity)
    if history is not None:
        app.router.add_get("/api/history", api_history)
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/metrics", metrics)
    return app
