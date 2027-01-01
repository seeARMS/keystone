import time
from contextlib import closing

from aiohttp.test_utils import TestClient, TestServer

from keystone.config import VisionConfig
from keystone.event_clips import EventClips
from keystone.history import MAX_THUMB_ITEMS, RETENTION_MS, EpisodeLinks, HistoryStore
from keystone.history_query import query_episodes
from keystone.web_ui import create_status_app


def record(store, episode, camera, start, *, event=None, timestamp=None):
    store.record(
        {
            "timestamp": timestamp or int(time.time() * 1000),
            "cameraId": camera,
            "eventId": event or f"{episode}-{camera}",
            "description": "Original caption with private information",
            "thumbnail": "data:image/jpeg;base64,AAAA",
        },
        episodes=EpisodeLinks((episode,), start, start + 500, f"Seen at {camera}."),
    )


async def test_episode_api_order_duplicates_pagination_and_privacy(tmp_path):
    with closing(HistoryStore(tmp_path / "activity.sqlite3")) as store:
        record(store, "single", "AA:BB", 5000)
        record(store, "single", "aa-bb", 6000)
        for group in ("first", "second"):
            record(store, group, "Door", 2000)
            record(store, group, "Gate", 1000)
            record(store, group, "Gate", 1000)  # Repeated callback
            record(store, group, "Yard", 3000)
        clips = EventClips("", "ffmpeg")
        clips.put("second-Gate", 1000, b"test")
        vision = VisionConfig()
        app = create_status_app(dict, history=store, episode_vision=vision, event_clips=clips)
        async with TestClient(TestServer(app)) as client:
            async def get_page(**params):
                response = await client.get("/api/episodes", params=params)
                assert response.status == 200
                assert response.headers["Cache-Control"] == "no-store"
                return await response.json()

            page = await get_page(limit=1)
            item, = page["items"]
            assert item["id"] == "second" and item["cameraCount"] == 3
            assert (item["startMs"], item["endMs"], item["durationMs"]) == (1000, 3500, 2500)
            assert [e["cameraId"] for e in item["events"]] == ["Gate", "Door", "Yard"]
            assert item["description"] == "Seen at Gate. Seen at Door. Seen at Yard."
            assert "private" not in str(page)
            assert item["events"][0]["clipAvailable"]
            assert "clipAvailable" not in item["events"][1]
            record(store, "new", "Gate", 4000)
            record(store, "new", "Door", 5000)
            next_page = await get_page(limit=1, cursor=page["nextCursor"])
            assert [e["id"] for e in next_page["items"]] == ["first"]
            assert next_page["nextCursor"] is None
            vision.allowed_cameras = ["gate", "door"]
            filtered = await get_page()
            assert [e["id"] for e in filtered["items"]] == ["new", "second", "first"]
            assert "Yard" not in str(filtered)
            assert filtered["items"][1]["endMs"] == 2500
            vision.allowed_cameras = ["Gate"]
            assert not (await get_page())["items"]
            for query in ("limit=0", "limit=26", "limit=foo", "cursor=-1.2", "cursor=bad"):
                assert (await client.get(f"/api/episodes?{query}")).status == 400
            vision.cross_camera_context_seconds = 0
            assert (await client.get("/api/episodes")).status == 404

        private = EventClips("token", "ffmpeg")
        private.put("second-Gate", 1000, b"test")
        assert not private.can_link("second-Gate")


def test_episode_links_follow_activity_and_thumbnail_retention(tmp_path):
    path = tmp_path / "activity.sqlite3"
    now = int(time.time() * 1000)
    with closing(HistoryStore(path)) as store:
        record(store, "old", "A", 1000, timestamp=now - RETENTION_MS - 1000)
        record(store, "old", "B", 2000)
        record(store, "valid", "A", 3000)
        record(store, "valid", "B", 4000)
        for _ in range(MAX_THUMB_ITEMS):
            store.record({"timestamp": now})
        item, = query_episodes(store, {}, [])["items"]
        assert item["id"] == "valid"
        assert "thumbnail" not in str(item)
    with closing(HistoryStore(path)) as store, store.read_connection() as conn:
        assert conn.execute("SELECT count(*) FROM episode_event").fetchone()[0] == 3
