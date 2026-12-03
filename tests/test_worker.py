from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from keystone.config import Config
from keystone.ram_tags import RamTagVocabulary
from keystone.vlm import VisionResult
from keystone.wildlife import WildlifeResult
from keystone.worker import WorkerService

VECTOR = [1.0] + [0.0] * 767


@pytest.fixture
def worker(tmp_path):
    config = Config(state_dir=tmp_path)
    config.controller.host = "controller.local"
    config.vision.max_frames = 1
    service = WorkerService(
        config,
        SimpleNamespace(mac="abc"),
        SimpleNamespace(
            enabled=True,
            describe=AsyncMock(return_value=VisionResult(description="Motion in the yard.")),
        ),
        SimpleNamespace(
            embed_image_crops=AsyncMock(side_effect=lambda frame, boxes: [VECTOR for _ in boxes])
        ),
        RamTagVocabulary(),
        SimpleNamespace(notify=AsyncMock()),
        client_ssl_context=None,
        media_fingerprint="",
    )
    service._post_ram_callback = AsyncMock()
    service._post_json_callback = AsyncMock()
    service._fetch_bytes = AsyncMock(return_value=b"media")
    service._extract_frame = AsyncMock(return_value=b"frame")
    return service


async def execute(worker, command, payload):
    await worker.submit({"command": command, "payload": payload})
    job = worker._queue.get_nowait()
    await worker._execute(job)


@pytest.mark.parametrize("video", [True, False])
async def test_segment_routes(worker, video):
    if video:
        target = ":7445/segment-video"
        payload = {
            "videoUrl": "/internal/aiprocessors/video/export?start=10000&format=ubv",
            "timestamp": 12500,
        }
    else:
        target = ":7445/segment-url"
        payload = {"imageUrl": "/internal/files/image"}
        worker.detector = SimpleNamespace(
            detect=AsyncMock(
                return_value=[
                    SimpleNamespace(object_type="person", box_norm=(0.1, 0.2, 0.4, 0.9)),
                    SimpleNamespace(object_type="animal", box_norm=(0.5, 0.6, 0.7, 0.8)),
                ]
            )
        )
    await execute(
        worker, "RequestAI", {"targetUri": target, "resUrl": "/result", "payload": payload}
    )
    url, data = worker._post_json_callback.await_args.args
    assert url.endswith("/result")
    person = data["results"][0]
    assert person["embedding"] == VECTOR and person["reidEmbedding"] == [50.0] + [0.0] * 1023
    assert person["reidModel"] == "keystone-clip-reid-v1" and person["objectType"] == "person"
    if video:
        worker._extract_frame.assert_awaited_once_with(b"media", 2.5)
        assert "format=mp4" in worker._fetch_bytes.await_args.args[0]
        assert person["bbox"] == [0, 0, 1, 1]
    else:
        worker._extract_frame.assert_not_awaited()
        assert person["bbox"] == [0.1, 0.2, 0.4, 0.9]
        assert person["contour"] == [[0.1, 0.2], [0.4, 0.2], [0.4, 0.9], [0.1, 0.9]]
        assert "reidEmbedding" not in data["results"][1]


async def test_recognize_person_and_wildlife(worker):
    worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("hawk", 0.35, True, ("bird",)))
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": [
                        {"trackerId": i, "coord": [500 * i, 0, 400, 400], "objectType": kind}
                        for i, kind in enumerate(("person", "animal"))
                    ],
                }
            ],
        },
    )
    worker.wildlife.classify.assert_awaited_once_with(VECTOR)
    assert "hawk (predator)" in worker.vision.describe.await_args.kwargs["hint"]
    payload = worker._post_ram_callback.await_args.args[1]
    person, animal = payload["thumbnailTags"]
    assert person["reidEmbed"] == [50.0] + [0.0] * 1023
    assert "reidEmbed" not in animal
    assert "bird" in {t["tag"] for t in animal["tags"]}
    assert "bird" not in {t["tag"] for t in person["tags"]}
    assert "bird" in {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert "hawk" in payload["description"]
    assert worker.recent_activity[0]["wildlife"] == [{"species": "hawk", "isPredator": True}]


async def test_empty_detection_posts_empty_results(worker):
    worker.detector = SimpleNamespace(detect=AsyncMock(return_value=[]))
    await execute(
        worker,
        "RequestAI",
        {
            "targetUri": ":7445/segment-url",
            "resUrl": "/segments",
            "payload": {"imageUrl": "/image"},
        },
    )
    worker.embedder.embed_image_crops.assert_not_awaited()
    assert worker._post_json_callback.await_args.args[1] == {"results": []}


@pytest.mark.parametrize("use_roi", [True, False])
async def test_animal_without_indexed_animal_thumbnail(worker, use_roi):
    worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("deer", 0.4, False, ("deer",)))
    worker.vision.enabled = False
    body = {
        "ramType": "video",
        "reqUrl": "/export",
        "camera": "cam",
        "event": "evt",
        "start": 1000,
        "end": 5000,
        "keyMoments": [3000],
        "smartDetectTypes": ["animal"],
        "thumbnailMeta": [
            {"ts": 3000, "roi": {"objectType": "person", "trackerId": 1, "coord": [0, 0, 400, 400]}}
        ],
    }
    if use_roi:
        body["roiMeta"] = [
            {
                "ts": 3200,
                "roi": {"objectType": "animal", "trackerId": 2, "coord": [600, 0, 400, 400]},
            }
        ]
    await execute(worker, "recognizeKeyFrames", body)
    worker.wildlife.classify.assert_awaited_once_with(VECTOR)
    payload = worker._post_ram_callback.await_args.args[1]
    assert "deer" in payload["description"]
    assert "deer" not in {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_vlm_species_overrides_contradicting_clip_wildlife(worker):
    """Regression: CLIP guessing bobcat must not override a VLM caption identifying a deer."""
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("bobcat", 0.29, True, ("animal",), runner_up="deer", margin=0.025)
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Deer stands still on right side of driveway.",
            tags=["deer", "driveway", "stand"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-deer",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [620, 220, 120, 160], "objectType": "animal"},
                }
            ],
        },
    )
    assert "verify visually" in worker.vision.describe.await_args.kwargs["hint"]
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Deer stands still on right side of driveway."
    assert "bobcat" not in payload["description"].lower()
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    thumb_tags = {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
    assert "deer" in scene_tags
    assert "deer" in thumb_tags
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_vlm_species_prevents_conflicting_clip_ram_tags(worker):
    """CLIP misclassifying a deer as coyote must not leak a coyote tag into scene or thumbnail tags."""
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("coyote", 0.30, True, ("coyote",))
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Person watches a deer on the driveway.",
            tags=["person", "deer", "driveway"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-mixed",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": [
                        {"trackerId": 0, "coord": [0, 0, 300, 400], "objectType": "person"},
                        {"trackerId": 1, "coord": [500, 0, 300, 400], "objectType": "animal"},
                    ],
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Person watches a deer on the driveway."
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    person, animal = payload["thumbnailTags"]
    assert "coyote" not in scene_tags
    assert "coyote" not in {t["tag"] for t in animal["tags"]}
    assert "deer" in {t["tag"] for t in animal["tags"]}
    assert "deer" not in {t["tag"] for t in person["tags"]}
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_plural_vlm_species_does_not_append_redundant_detected_animal(worker):
    worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("dog", 0.34, False, ("dog",)))
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Two dogs walk past the driveway.",
            tags=["dog", "driveway"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-dogs",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [500, 0, 300, 300], "objectType": "animal"},
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Two dogs walk past the driveway."
    assert worker.recent_activity[0]["wildlife"] == [{"species": "dog", "isPredator": False}]


async def test_empty_vlm_scene_discards_clip_wildlife_false_positive(worker):
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("raccoon", 0.30, True, ("raccoon",))
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="No vehicles, people, or animals detected in frames.",
            tags=["driveway", "animal"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-empty",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [500, 0, 300, 300], "objectType": "animal"},
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "No vehicles, people, or animals detected in frames."
    assert "raccoon" not in {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert "wildlife" not in worker.recent_activity[0]


async def test_tiny_animal_crop_skips_clip_wildlife_classification(worker):
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("bobcat", 0.29, True, ("animal",))
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-tiny",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [500, 200, 20, 20], "objectType": "animal"},
                }
            ],
        },
    )
    worker.wildlife.classify.assert_not_awaited()
    payload = worker._post_ram_callback.await_args.args[1]
    assert "bobcat" not in payload["description"].lower()


async def test_multi_frame_same_tracker_consolidates_before_vlm_hint(worker):
    worker.wildlife.classify = AsyncMock(
        side_effect=[
            WildlifeResult("deer", 0.31, False, ("deer",)),
            WildlifeResult("deer", 0.29, False, ("deer",)),
            WildlifeResult("bobcat", 0.27, True, ("animal",)),
        ]
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(description="An animal stands on the driveway.", tags=["animal"])
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-track",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": ts,
                    "roi": {"trackerId": 9, "coord": [500, 100, 200, 200], "objectType": "animal"},
                }
                for ts in (1500, 2500, 3500)
            ],
        },
    )
    hint = worker.vision.describe.await_args.kwargs["hint"]
    assert "deer (non-predator)" in hint
    assert "bobcat" not in hint
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "An animal stands on the driveway. Detected animal: deer."
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_structured_vlm_subjects_and_vehicle_interaction_drive_worker_logic(worker):
    from keystone.worker import (
        _description_mentions_class,
        _is_empty_description,
        _is_plausible_vehicle_person_link,
    )

    # Structured subjects=[] marks quiet non-standard captions empty without regex matching.
    assert _is_empty_description("Quiet driveway at night.", subjects=[]) is True
    assert _is_empty_description("Quiet driveway at night.", subjects=["animal"]) is False

    # Multi-subject scenes still require the caption/tags to mention a class before storing it.
    assert (
        _description_mentions_class(
            "White Tesla sedan exits the driveway.",
            ["white", "tesla", "sedan"],
            None,
            "person",
            subjects=["vehicle", "person"],
        )
        is False
    )
    assert (
        _description_mentions_class(
            "White Tesla sedan exits the driveway.",
            ["white", "tesla", "sedan"],
            None,
            "vehicle",
            subjects=["vehicle", "person"],
        )
        is True
    )
    # Fallback vocabulary preserves vehicle types and plural animals without subjects.
    assert _description_mentions_class("Red coupe exits.", [], None, "vehicle") is True
    assert _description_mentions_class("Blue hatchback parks.", [], None, "vehicle") is True
    assert _description_mentions_class("Two foxes walk alongside a man.", [], None, "animal") is True
    assert _description_mentions_class("Raccoons near the porch.", [], None, "animal") is True

    # Structured vehicle_interaction overrides prose verb matching; fallback uses whole tokens.
    assert (
        _is_plausible_vehicle_person_link(
            "Person climbs out of the parked SUV.",
            face_inside_vehicle=False,
            vehicle_interaction="occupant",
        )
        is True
    )
    assert (
        _is_plausible_vehicle_person_link(
            "Person walks past the driver side of the car.",
            face_inside_vehicle=False,
            vehicle_interaction="passing",
        )
        is False
    )
    assert (
        _is_plausible_vehicle_person_link(
            "A person stands on the doorstep in front of a parked car.",
            face_inside_vehicle=False,
        )
        is False
    )

    # Structured animals=["deer"] overrides CLIP bobcat, appends deer to generic prose, and tags thumbnail.
    worker.wildlife.classify = AsyncMock(return_value=None)
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Animal stands still near the right edge of the driveway.",
            tags=["driveway"],
            subjects=["animal"],
            animals=["deer"],
            vehicle_interaction="none",
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-structured",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [600, 200, 150, 180], "objectType": "animal"},
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == (
        "Animal stands still near the right edge of the driveway. Detected animal: deer."
    )
    assert "deer" in {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]
    # Cross-camera sighting also carries the reconciled species for downstream cameras.
    assert "Detected animal: deer." in worker._recent_sightings[-1].description

    # describeImage path also consumes structured animals into description, tags, and sightings.
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="An animal crosses the driveway.",
            tags=["driveway"],
            subjects=["animal"],
            animals=["deer"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "image",
            "reqUrl": "/snapshot.jpg",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-desc-img",
            "start": 6000,
            "end": 6000,
            "keyMoment": 6000,
        },
    )
    desc_payload = worker._post_ram_callback.await_args.args[1]
    assert desc_payload["description"] == "An animal crosses the driveway. Detected animal: deer."
    assert "deer" in {t["tag"] for t in desc_payload["keyMomentsTags"][0]["tags"]}
    assert "Detected animal: deer." in worker._recent_sightings[-1].description
