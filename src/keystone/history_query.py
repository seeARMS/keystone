"""Filtering, counts and keyset pagination for the activity archive."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from keystone_perception.config import normalize_camera_id

if TYPE_CHECKING:
    from .history import HistoryStore

MINUTE_MS = 60_000
RETENTION_MS = 30 * 24 * 3_600_000

# These bit values are stored on disk. An item may belong to several categories.
CATEGORY_BITS = {"caption": 1, "face": 2, "lpr": 4, "audio": 8, "package": 16, "detection": 32}
_RANGE_HOURS = {"1h": 1, "24h": 24, "7d": 168, "30d": 720}
_KIND_CATEGORY = {
    "caption": "caption",
    "recognizekeyframes": "caption",
    "describeimage": "caption",
    "on_demand": "caption",
    "enhance": "face",
    "face": "face",
    "lpr": "lpr",
    "stt": "audio",
    "speechtotext": "audio",
    "audio": "audio",
    "package": "package",
    "detection": "detection",
}
_AUDIO_LABELS = {
    "speak": "speech",
    "bark": "dog bark",
    "siren": "siren",
    "smoke": "smoke alarm",
    "cmonx": "co alarm",
    "babycry": "baby cry",
    "glassbreak": "glass break",
    "caralarm": "car alarm",
    "carhorn": "car horn",
    "burglar": "burglar alarm",
}
_KIND_LABEL = {"enhance": "enhance", "lpr": "plate", "stt": "speech", "speechtotext": "speech"}


def index_activity(item: dict[str, Any]) -> tuple[int, str]:
    """Index the fields used by the dashboard's category tabs and text search."""
    kind = str(item.get("kind") or item.get("type") or "caption").lower()
    categories = CATEGORY_BITS.get(_KIND_CATEGORY.get(kind, ""), 0)
    label = "summary" if item.get("subtype") == "on_demand" else _KIND_LABEL.get(kind, kind)
    words = [
        item.get(key)
        for key in (
            "cameraName",
            "cameraId",
            "description",
            "transcript",
            "audioType",
            "audioAlarm",
        )
    ]
    for field in ("audioType", "audioAlarm"):
        audio = str(item.get(field) or "").lower().removeprefix("alrm")
        words.append(_AUDIO_LABELS.get(audio))
    words.append(label)
    tags = item.get("tags") or []
    words.extend(tags)
    if item.get("packageCount") or any(
        str(t).lower() in {"package", "parcel", "delivery", "box", "cardboard"} for t in tags
    ):
        categories |= CATEGORY_BITS["package"]
    if item.get("transcript") or item.get("audioType") or item.get("audioAlarm"):
        categories |= CATEGORY_BITS["audio"]

    faces = item.get("faces") or {}
    if any(faces.get(key) for key in ("detections", "qualityFaces", "matches", "rejectedReasons")):
        categories |= CATEGORY_BITS["face"]
    for identity in item.get("identities") or []:
        source = str(identity.get("source", "")).lower()
        if source == "lpr" or str(identity.get("kind", "")).lower() == "vehicle":
            categories |= CATEGORY_BITS["lpr"]
        elif source in {"face", "propagated"}:
            categories |= CATEGORY_BITS["face"]
        words.extend(identity.get(key) for key in ("name", "plate", "source"))
    plates = item.get("plates") or []
    if isinstance(plates, dict):
        plates = plates.get("plates") or []
    if plates:
        categories |= CATEGORY_BITS["lpr"]
        words.extend(p.get("plate") or p.get("text") for p in plates)
    return categories or CATEGORY_BITS["caption"], " ".join(str(w) for w in words if w).casefold()


@dataclass(frozen=True)
class HistoryQuery:
    start_ms: int
    end_ms: int
    category: str
    search: str
    limit: int
    before: tuple[int, int] | None

    @classmethod
    def parse(cls, params: Mapping[str, str]) -> HistoryQuery:
        window = params.get("range", "24h")
        if window not in _RANGE_HOURS:
            raise ValueError("range must be 1h, 24h, 7d or 30d")
        category = params.get("category", "all")
        if category != "all" and category not in CATEGORY_BITS:
            raise ValueError("Unknown activity category")
        search = params.get("q", "").strip()
        if len(search) > 512:
            raise ValueError("Search is limited to 512 characters")
        raw_limit = params.get("limit", "50")
        if not raw_limit.isascii() or not raw_limit.isdigit() or len(raw_limit) > 3:
            raise ValueError("limit must be between 1 and 100")
        limit = int(raw_limit)
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")

        now_ms = int(time.time() * 1000)
        end_ms = now_ms
        before = None
        if "cursor" in params:
            # Carry the original time window across pages. Row id breaks timestamp ties.
            parts = params["cursor"].split(".")
            if len(parts) != 3 or any(
                not p.isascii() or not p.isdigit() or len(p) > 18 for p in parts
            ):
                raise ValueError("Invalid history cursor")
            end_ms, timestamp, row_id = map(int, parts)
            if end_ms > now_ms or timestamp > end_ms or row_id < 1:
                raise ValueError("Invalid history cursor")
            before = (timestamp, row_id)
        start_ms = max(now_ms - RETENTION_MS, end_ms - _RANGE_HOURS[window] * 3_600_000)
        return cls(start_ms, end_ms, category, search.casefold(), limit, before)


def _camera_counts(conn: sqlite3.Connection, start_ms: int, end_ms: int) -> dict[str, int]:
    first = start_ms - start_ms % MINUTE_MS
    last = end_ms - end_ms % MINUTE_MS
    # The covering index can sum complete minutes without reading their individual offsets.
    counts = dict(
        conn.execute(
            """SELECT camera_id, sum(count) FROM camera_event_minute
           WHERE minute_ms > ? AND minute_ms < ? GROUP BY camera_id""",
            (first, last),
        )
    )
    # Only the first and last minutes can be partially inside the window. IN also
    # handles a narrow (or retention-clipped) range with both edges in one minute.
    for camera_id, count in conn.execute(
        """SELECT m.camera_id, count(*) FROM camera_event_minute m, json_each(m.offsets) e
           WHERE m.minute_ms IN (?, ?) AND e.value BETWEEN ? - m.minute_ms AND ? - m.minute_ms
           GROUP BY m.camera_id""",
        (first, last, start_ms, end_ms),
    ):
        counts[camera_id] = counts.get(camera_id, 0) + count
    return counts


def query_history(store: HistoryStore, query: HistoryQuery) -> dict[str, Any]:
    window = "timestamp BETWEEN ? AND ?"
    bounds = (query.start_ms, query.end_ms)
    dropped = store.unsaved_gap
    with store.read_connection() as conn:
        conn.execute("BEGIN")
        gap = conn.execute(
            "SELECT 1 FROM history_gap WHERE first_ms <= ? AND last_ms >= ? LIMIT 1",
            (query.end_ms, query.start_ms),
        ).fetchone()
        incomplete = gap is not None or bool(
            dropped and dropped[0] <= query.end_ms and dropped[1] >= query.start_ms
        )
        counts = dict.fromkeys(("all", *CATEGORY_BITS), 0)
        for mask, count in conn.execute(
            f"SELECT categories, count(*) FROM activity WHERE {window} GROUP BY categories", bounds
        ):
            counts["all"] += count
            for name, bit in CATEGORY_BITS.items():
                if mask & bit:
                    counts[name] += count
        camera_counts = _camera_counts(conn, *bounds)

        where = window
        args: list[Any] = list(bounds)
        if query.category != "all":
            where += " AND (categories & ?) != 0"
            args.append(CATEGORY_BITS[query.category])
        if query.search:
            where += " AND instr(search_text, ?) > 0"
            args.append(query.search)
            count_sql = f"SELECT count(*) FROM activity WHERE {where}"
            matched = conn.execute(count_sql, args).fetchone()[0]
        else:
            matched = counts[query.category]
        if query.before:
            where += " AND (timestamp, id) < (?, ?)"
            args.extend(query.before)
        rows = conn.execute(
            f"SELECT id, timestamp, payload FROM activity WHERE {where} "
            "ORDER BY timestamp DESC, id DESC LIMIT ?",
            [*args, query.limit + 1],
        ).fetchall()

    next_cursor = None
    if len(rows) > query.limit:
        rows.pop()
        last = rows[-1]
        next_cursor = f"{query.end_ms}.{last['timestamp']}.{last['id']}"
    items = [{**json.loads(row["payload"]), "historyId": row["id"]} for row in rows]
    return {
        "items": items,
        "matched": matched,
        "incomplete": incomplete,
        "counts": counts,
        "cameraCounts": camera_counts,
        "nextCursor": next_cursor,
    }


def query_episodes(
    store: HistoryStore, params: Mapping[str, str], allowed_cameras: list[str]
) -> dict[str, Any]:
    """Page complete episodes, keeping later activity out of subsequent pages."""
    raw_limit = params.get("limit", "10")
    if not re.fullmatch(r"[0-9]{1,2}", raw_limit) or not 1 <= int(raw_limit) <= 25:
        raise ValueError("limit must be between 1 and 25")
    limit = int(raw_limit)
    offset = 0
    with store.read_connection() as conn:
        conn.execute("BEGIN")
        if "cursor" in params:
            if not re.fullmatch(r"[0-9]{1,18}\.[0-9]{1,18}", params["cursor"]):
                raise ValueError("Invalid episode cursor")
            snapshot, offset = map(int, params["cursor"].split("."))
        else:
            snapshot = conn.execute("SELECT coalesce(max(id), 0) FROM activity").fetchone()[0]

        # Filter before grouping so a removed camera cannot affect times, text or counts.
        where = "activity_id <= ? AND a.timestamp >= ? AND camera_key != ''"
        args: list[int | str] = [snapshot, int(time.time() * 1000) - RETENTION_MS]
        if allowed_cameras:
            where += " AND camera_key IN (SELECT value FROM json_each(?))"
            args.append(json.dumps([normalize_camera_id(c) for c in allowed_cameras]))
        rows = conn.execute(
            f"""SELECT episode_id, min(start_ms) AS first, max(end_ms) AS last,
                       count(DISTINCT camera_key) AS cameras
                FROM episode_event JOIN activity a ON a.id = activity_id
                WHERE {where}
                GROUP BY episode_id HAVING cameras >= 2
                ORDER BY first DESC, episode_id DESC LIMIT ? OFFSET ?""",
            [*args, limit + 1, offset],
        ).fetchall()
        items = {
            row["episode_id"]: {
                "id": row["episode_id"], "startMs": row["first"], "endMs": row["last"],
                "durationMs": row["last"] - row["first"], "cameraCount": row["cameras"],
                "events": [],
            }
            for row in rows[:limit]
        }
        for row in conn.execute(
            f"""SELECT episode_id, event_id, start_ms, end_ms, description, a.camera_id,
                       json_extract(a.payload, '$.cameraName') AS name,
                       json_extract(a.payload, '$.thumbnail') AS thumbnail
                FROM episode_event JOIN activity a ON a.id = activity_id
                WHERE {where} AND episode_id IN (SELECT value FROM json_each(?))
                ORDER BY start_ms, event_id""",
            [*args, json.dumps(list(items))],
        ):
            items[row["episode_id"]]["events"].append({
                "eventId": row["event_id"], "cameraId": row["camera_id"],
                "cameraName": row["name"] or row["camera_id"],
                "timestamp": row["start_ms"], "endMs": row["end_ms"],
                "description": row["description"],
                **({"thumbnail": row["thumbnail"]} if row["thumbnail"] else {}),
            })

    for item in items.values():
        item["description"] = " ".join(dict.fromkeys(e["description"] for e in item["events"]))
    return {
        "items": list(items.values()),
        "nextCursor": f"{snapshot}.{offset + limit}" if len(rows) > limit else None,
    }
