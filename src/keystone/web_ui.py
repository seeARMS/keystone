"""Operational status dashboard and JSON API for monitoring Keystone.

The dashboard itself is a React + shadcn/ui single-page app (source in ``web/``)
compiled to one self-contained HTML file, ``keystone/ui/index.html``. This module
serves that file with the current status embedded as a JSON seed, so the page
paints instantly and then refreshes itself from the JSON endpoints below.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import time
from collections.abc import Callable
from functools import lru_cache
from importlib import resources
from typing import Any

from aiohttp import web

from .brand import APP_NAME

_SAFE_THUMB_RE = re.compile(r"^data:image/(?:jpeg|png|webp);base64,[A-Za-z0-9+/=]+$")
_MAX_RENDER_THUMB_CHARS = 20_000
_MAX_SEED_ITEMS = 60

_SEED_PLACEHOLDER = "<!--keystone:initial-data-->"
_INLINE_SCRIPT_RE = re.compile(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", re.DOTALL | re.IGNORECASE)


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
    hashes: list[str] = []
    for match in _INLINE_SCRIPT_RE.finditer(template):
        attrs = match.group("attrs").lower()
        if "src=" in attrs or "application/json" in attrs:
            continue
        digest = hashlib.sha256(match.group("body").encode("utf-8")).digest()
        hashes.append(f"'sha256-{base64.b64encode(digest).decode('ascii')}'")
    script_src = " ".join(hashes) if hashes else "'none'"
    return (
        "default-src 'none'; "
        f"script-src {script_src}; "
        "style-src 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src data:; "
        "connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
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
    events_provider: Callable[[], list[dict[str, Any]]],
    activity_provider: Callable[[], list[dict[str, Any]]] | None = None,
) -> web.Application:
    app = web.Application()

    def _get_activity() -> list[dict[str, Any]]:
        if activity_provider is not None:
            return activity_provider()
        return events_provider()

    async def index(_request: web.Request) -> web.Response:
        activity = activity_provider() if activity_provider is not None else None
        resp = web.Response(
            text=_render_dashboard(status_provider(), events_provider(), activity),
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
        return web.json_response({"events": events_provider()})

    async def api_activity(_request: web.Request) -> web.Response:
        return web.json_response({"activity": _get_activity()})

    async def healthz(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    app.router.add_get("/", index)
    app.router.add_get("/api/status", api_status)
    app.router.add_get("/api/events", api_events)
    app.router.add_get("/api/activity", api_activity)
    app.router.add_get("/healthz", healthz)
    return app
