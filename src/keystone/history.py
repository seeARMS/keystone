"""Durable dashboard activity and AI Port event counters in the Keystone state directory."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from keystone_perception.config import normalize_camera_id

from .history_query import MINUTE_MS, RETENTION_MS, index_activity

LOG = logging.getLogger(__name__)

MAX_THUMB_ITEMS = 20


# Keep recovery work bounded while a state volume is full or locked.
_MAX_RETRIES = 100


@dataclass(frozen=True)
class EpisodeLinks:
    ids: tuple[str, ...]
    start_ms: int
    end_ms: int
    description: str  # Redacted sighting text, never the raw caption or identities.


@dataclass(frozen=True)
class _Write:
    time_ms: int
    activities: tuple[dict[str, Any], ...]
    emitted_by: str | None
    worker_event: bool
    episodes: EpisodeLinks | None = None


class HistoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        # A restored database may have broader permissions than a newly created one.
        # SQLite derives new sidecar modes from the main file, but reuses existing sidecars.
        with suppress(FileExistsError):
            path.touch(mode=0o600, exist_ok=False)
        path.chmod(0o600)
        for suffix in ("-wal", "-shm", "-journal"):
            with suppress(FileNotFoundError):
                path.with_name(path.name + suffix).chmod(0o600)
        self._lock = threading.Lock()
        self._writer = sqlite3.connect(path, timeout=0.25, check_same_thread=False)
        self._writer.execute("PRAGMA journal_mode=WAL")
        self._writer.execute("PRAGMA synchronous=NORMAL")
        self._writer.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS history_gap (
                first_ms INTEGER PRIMARY KEY, last_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS activity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                camera_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL,
                worker_event INTEGER NOT NULL,
                categories INTEGER NOT NULL,
                search_text TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS activity_time ON activity(timestamp, id);
            CREATE INDEX IF NOT EXISTS activity_category ON activity(timestamp, categories);
            CREATE INDEX IF NOT EXISTS worker_events ON activity(timestamp, id) WHERE worker_event=1;
            CREATE TABLE IF NOT EXISTS episode_event (
                episode_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                activity_id INTEGER NOT NULL REFERENCES activity(id) ON DELETE CASCADE,
                camera_key TEXT NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                description TEXT NOT NULL,
                PRIMARY KEY (episode_id, event_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS episode_activity ON episode_event(activity_id);
            CREATE TABLE IF NOT EXISTS camera_event_minute (
                minute_ms INTEGER NOT NULL,
                camera_id TEXT NOT NULL,
                count INTEGER NOT NULL,
                offsets TEXT NOT NULL,
                PRIMARY KEY (minute_ms, camera_id)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS camera_minute_totals
                ON camera_event_minute(minute_ms, camera_id, count);
        """)
        self._pending: deque[_Write] = deque()
        self._needs_retry = False
        self._next_retry = 0.0
        self._last_dropped_activity: dict[str, int] = {}
        self.dropped_activity_times: frozenset[int] = frozenset()
        self._unsaved_gap: tuple[int, int] | None = None
        self._next_cleanup = 0.0
        with self._writer:
            self._prune_if_due()

    def close(self) -> None:
        with self._lock:
            self._retry_writes(int(time.time() * 1000))
            if self._unsaved_gap and not self._pending:
                self._try_write(_Write(int(time.time() * 1000), (), None, False))
            self._writer.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only=ON")
            yield conn

    def _prune_if_due(self) -> None:
        now = time.monotonic()
        if now < self._next_cleanup:
            return
        cutoff = int(time.time() * 1000) - RETENTION_MS
        self._writer.execute("DELETE FROM activity WHERE timestamp < ?", (cutoff,))
        self._writer.execute("DELETE FROM history_gap WHERE last_ms < ?", (cutoff,))
        self._writer.execute(
            "DELETE FROM camera_event_minute WHERE minute_ms < ?", (cutoff - cutoff % MINUTE_MS,)
        )
        self._next_cleanup = now + 3600

    async def record_async(
        self, *activities: dict[str, Any], emitted_by: str | None = None,
        worker_event: bool = False, episodes: EpisodeLinks | None = None,
    ) -> None:
        # A graceful service restart cancels producer tasks. Finish any pending write before
        # letting cancellation propagate and the runtime close the database connection.
        write = asyncio.create_task(
            asyncio.to_thread(
                self.record, *activities, emitted_by=emitted_by, worker_event=worker_event, episodes=episodes
            )
        )
        try:
            await asyncio.shield(write)
        except asyncio.CancelledError:
            await write
            raise

    def record(
        self,
        *activities: dict[str, Any],
        emitted_by: str | None = None,
        worker_event: bool = False,
        episodes: EpisodeLinks | None = None,
    ) -> None:
        """Commit an emission and its optional feed entries together."""
        write = _Write(int(time.time() * 1000), activities, emitted_by, worker_event, episodes)
        with self._lock:
            # A bad older payload must never roll back or block a newer valid write.
            if not self._try_write(write):
                return
            self._retry_writes(write.time_ms)

    def retry_pending(self) -> None:
        """A quiet camera can still recover when storage becomes writable."""
        with self._lock:
            if time.monotonic() >= self._next_retry:
                self._retry_writes(int(time.time() * 1000))

    def _retry_writes(self, now_ms: int) -> None:
        for _ in range(len(self._pending)):
            retry = self._pending.popleft()
            if retry.time_ms < now_ms - RETENTION_MS:
                continue
            if not self._try_write(retry):
                break
        self._needs_retry = bool(self._pending)

    @property
    def pending_writes(self) -> bool:
        return self._needs_retry

    @property
    def unsaved_gap(self) -> tuple[int, int] | None:
        return self._unsaved_gap

    def _drop(self, write: _Write) -> None:
        times = [write.time_ms]
        for item in write.activities:
            stamp = item.get("timestamp")
            if not isinstance(stamp, int):
                continue
            times.append(stamp)
            # Each ring is newest-first. Once its most recent missing entry ages out,
            # all earlier misses are beyond that ring as well.
            source = "aiport" if item.get("source") == "aiport" else "worker"
            self._last_dropped_activity[source] = max(stamp, self._last_dropped_activity.get(source, 0))
            if write.worker_event:
                self._last_dropped_activity["events"] = max(
                    stamp, self._last_dropped_activity.get("events", 0)
                )
        self.dropped_activity_times = frozenset(self._last_dropped_activity.values())
        if self._unsaved_gap:
            times.extend(self._unsaved_gap)
        self._unsaved_gap = (min(times), max(times))

    def _try_write(self, write: _Write) -> bool:
        """Return whether storage can accept another transaction in this pass."""
        try:
            self._commit(write)
        except (sqlite3.OperationalError, OSError):
            if len(self._pending) >= _MAX_RETRIES:
                self._drop(self._pending.popleft())
            self._pending.append(write)
            self._needs_retry = True
            self._next_retry = time.monotonic() + 5
            LOG.exception("Could not persist Keystone dashboard history; retaining recent activity for retry")
            return False
        except (sqlite3.Error, ValueError, TypeError, AttributeError, OverflowError, KeyError):
            self._drop(write)
            LOG.exception("Could not persist Keystone dashboard history entry")
        return True

    def _commit(self, item_write: _Write) -> None:
        with self._writer:
            self._prune_if_due()
            if item_write.emitted_by is not None:
                timestamp = item_write.time_ms
                offset = timestamp % MINUTE_MS
                self._writer.execute(
                    """INSERT INTO camera_event_minute (minute_ms, camera_id, count, offsets)
                       VALUES (?, ?, 1, json_array(?))
                       ON CONFLICT(minute_ms, camera_id) DO UPDATE SET
                       count=count+1, offsets=json_insert(offsets, '$[#]', ?)""",
                    (timestamp - offset, item_write.emitted_by, offset, offset),
                )
            for item in item_write.activities:
                categories, search_text = index_activity(item)
                cursor = self._writer.execute(
                    """INSERT INTO activity
                       (timestamp, camera_id, kind, payload, worker_event, categories, search_text)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        item["timestamp"],
                        item.get("cameraId", ""),
                        item.get("kind", ""),
                        json.dumps(item, separators=(",", ":"), allow_nan=False),
                        item_write.worker_event,
                        categories,
                        search_text,
                    ),
                )
                if links := item_write.episodes:
                    camera = normalize_camera_id(item["cameraId"])
                    self._writer.executemany(
                        """INSERT INTO episode_event
                           (episode_id, event_id, activity_id, camera_key, start_ms, end_ms, description)
                           VALUES (?, ?, ?, ?, ?, ?, ?)
                           ON CONFLICT(episode_id, event_id) DO NOTHING""",
                        [(ep, item["eventId"], cursor.lastrowid, camera, links.start_ms,
                          links.end_ms, links.description) for ep in links.ids],
                    )
                # Preserve the dashboard's existing limit on retained thumbnail images.
                self._writer.execute(
                    """UPDATE activity SET payload=json_remove(payload, '$.thumbnail')
                       WHERE id=(SELECT id FROM activity ORDER BY id DESC LIMIT 1 OFFSET ?)
                         AND json_type(payload, '$.thumbnail') IS NOT NULL""",
                    (MAX_THUMB_ITEMS,),
                )
            if self._unsaved_gap:
                self._writer.execute(
                    "INSERT OR REPLACE INTO history_gap(first_ms, last_ms) VALUES (?, ?)",
                    self._unsaved_gap,
                )
        self._unsaved_gap = None

    def latest_activity(self, limit: int = 60) -> list[dict[str, Any]]:
        with self.read_connection() as conn:
            return [
                json.loads(row[0])
                for row in conn.execute(
                    "SELECT payload FROM activity WHERE timestamp >= ? ORDER BY timestamp DESC, id DESC LIMIT ?",
                    (int(time.time() * 1000) - RETENTION_MS, limit),
                )
            ]

    def latest_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.read_connection() as conn:
            return [
                json.loads(row[0])
                for row in conn.execute(
                    """SELECT json_remove(payload, '$.kind', '$.thumbnail', '$.audioSeconds')
                   FROM activity WHERE worker_event=1 AND timestamp >= ?
                   ORDER BY timestamp DESC, id DESC LIMIT ?""",
                    (int(time.time() * 1000) - RETENTION_MS, limit),
                )
            ]
