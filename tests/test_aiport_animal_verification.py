import asyncio
import threading
from unittest.mock import AsyncMock

import numpy as np
import pytest

from keystone.aiport_animal import AnimalVerifier
from keystone.aiport_detector import (
    Detection,
    SmartDetectTracker,
    SmartLine,
    SmartLoiterZone,
    SmartZone,
    SnapshotRingBuffer,
)
from keystone.config import AiPortConfig, load_config
from keystone.embedder import CLIP_DIM

ANIMAL = Detection("animal", 0.9, (100, 100, 200, 200), (0.1, 0.1, 0.3, 0.3))
PERSON = Detection("person", 0.9, (30, 35, 540, 840), (0.03, 0.035, 0.57, 0.875))


def unit(i):
    vector = np.zeros(CLIP_DIM, dtype=np.float32)
    vector[i] = 1.0
    return vector


class FakeClip:
    def __init__(self):
        self.embed_texts_batch = AsyncMock(return_value=[unit(0), unit(1)])
        self.embed_image_crops = AsyncMock(return_value=[unit(1)])


def settings(**overrides):
    return AiPortConfig(animal_clip_verify=True, animal_clip_positive_prompts=["a bird"],
                        animal_clip_negative_prompts=["a leaf"], **overrides)


async def test_default_and_nonanimal_skip_all_clip_inference():
    clip = FakeClip()
    original = [ANIMAL, PERSON]
    assert await AnimalVerifier(AiPortConfig(), clip).filter(b"", original, [], 0) is original
    assert await AnimalVerifier(settings(), clip).filter(b"", [PERSON], [], 0) == [PERSON]
    assert await AnimalVerifier(settings(), None).filter(b"", original, [], 0) is original
    clip.embed_texts_batch.assert_not_awaited()
    clip.embed_image_crops.assert_not_awaited()


async def test_prompts_scores_cache_and_invalid_embeddings():
    clip = FakeClip()
    verifier = AnimalVerifier(settings(), clip)
    porch, garden = [], []
    original = [PERSON, ANIMAL]
    assert await verifier.filter(b"frame", original, porch, 0) == [PERSON]
    clip.embed_texts_batch.assert_awaited_once_with(["a bird", "a leaf"])
    assert clip.embed_image_crops.await_args.args[1][0] == pytest.approx((.05, .05, .35, .35))

    clip.embed_image_crops.return_value = [unit(0)]
    assert await verifier.filter(b"", original, porch, 1) == [PERSON]
    assert await verifier.filter(b"", original, garden, 1) is original
    assert await verifier.filter(b"", original, porch, 8) is original

    clip.embed_image_crops.return_value = [np.zeros(CLIP_DIM)]
    assert await verifier.filter(b"", original, porch, 20) is original
    assert (verifier.checked, verifier.rejected, verifier.cached, verifier.unverified) == (3, 1, 1, 1)
    clip.embed_texts_batch.assert_awaited_once()


async def test_work_is_bounded_and_timeout_keeps_the_original_detections():
    started, release = asyncio.Event(), asyncio.Event()
    clip = FakeClip()

    async def slow(_frame, regions):
        started.set()
        await release.wait()
        return [unit(1) for _ in regions]

    clip.embed_image_crops.side_effect = slow
    verifier = AnimalVerifier(settings(animal_clip_timeout_seconds=.02), clip)
    original = [ANIMAL, ANIMAL, ANIMAL, PERSON]
    camera = []
    first = asyncio.create_task(verifier.filter(b"", original, camera, 1))
    try:
        await asyncio.wait_for(started.wait(), 1)
        assert await verifier.filter(b"", original, [], 1) is original
        assert await asyncio.wait_for(first, 1) is original
        assert len(clip.embed_image_crops.await_args.args[1]) == 2
        release.set()
        async with asyncio.timeout(1):
            while verifier.checked == 0:
                await asyncio.sleep(0)
        assert await verifier.filter(b"", [ANIMAL], camera, 2) == []
        clip.embed_image_crops.assert_awaited_once()
        assert verifier.unverified == 6
        # A re-pair starts a new analyzer, even when the new stream has the same camera ID and box.
        clip.embed_image_crops.side_effect = None
        clip.embed_image_crops.return_value = [unit(0)]
        assert await verifier.filter(b"", [ANIMAL], [], 2) == [ANIMAL]
    finally:
        release.set()
        await verifier.close()


async def test_shutdown_drains_a_native_crop_after_the_analyzer_is_cancelled():
    entered, release = threading.Event(), threading.Event()
    clip = FakeClip()

    def native_crop():
        entered.set()
        assert release.wait(5)
        return [unit(1)]

    async def crop(_frame, _regions):
        return await asyncio.to_thread(native_crop)

    clip.embed_image_crops.side_effect = crop
    verifier = AnimalVerifier(settings(), clip)
    analyze = asyncio.create_task(verifier.filter(b"", [ANIMAL], [], 0))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        analyze.cancel()
        with pytest.raises(asyncio.CancelledError):
            await analyze
        close = asyncio.create_task(verifier.close())
        await asyncio.sleep(0)
        assert not close.done()
    finally:
        release.set()
    await asyncio.wait_for(close, 2)
    assert verifier.checked == 1


@pytest.mark.parametrize("rule", ["zone", "line", "loiter"])
async def test_excluded_candidates_leave_the_batch_for_tracks_protect_can_use(rule):
    left = [(0, 0), (400, 0), (400, 1000), (0, 1000)]
    right = [(500, 0), (1000, 0), (1000, 1000), (500, 1000)]
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(),
                                 zones=[SmartZone(1, right)] if rule == "zone" else [],
                                 exclude_zones=[SmartZone(2, left)])
    if rule == "line":
        tracker.set_lines([SmartLine(1, (500, 0), (500, 1000), (400, 500), object_types={"animal"})])
    if rule == "loiter":
        tracker.set_loiter_zones([SmartLoiterZone(1, right, {"animal"})])
    inside = Detection("animal", .9, (600, 200, 200, 200), (.6, .2, .8, .4))
    clip = FakeClip()
    verifier = AnimalVerifier(settings(), clip)
    assert await verifier.filter(b"", [ANIMAL, ANIMAL, inside, PERSON], [], 0, filter_fn=tracker.tracks_detection) == [
        ANIMAL, ANIMAL, PERSON,
    ]
    assert clip.embed_image_crops.await_args.args[1][0] == pytest.approx((.55, .15, .85, .45))
    assert verifier.checked == verifier.rejected == 1


async def test_cache_can_be_disabled_and_margin_applies_to_ties():
    clip = FakeClip()
    clip.embed_image_crops.return_value = [unit(0) + unit(1)]
    cfg = settings(animal_clip_cache_seconds=0)
    verifier = AnimalVerifier(cfg, clip)
    camera = []
    assert await verifier.filter(b"", [ANIMAL], camera, 0) == [ANIMAL]
    cfg.animal_clip_min_margin = .02
    assert await verifier.filter(b"", [ANIMAL], camera, 0) == []
    assert not camera and clip.embed_image_crops.await_count == 2


def test_yaml_and_env_override_animal_verification(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("aiport:\n  animal_clip_verify: true\n  animal_clip_min_margin: -0.03\n"
                    "  animal_clip_positive_prompts: ['  a fox  ']\n")
    loaded = load_config(path).aiport
    assert loaded.animal_clip_verify and loaded.animal_clip_min_margin == -.03
    assert loaded.animal_clip_positive_prompts == ["a fox"]
    monkeypatch.setenv("KEYSTONE_AIPORT_ANIMAL_CLIP_VERIFY", "false")
    monkeypatch.setenv("KEYSTONE_AIPORT_ANIMAL_CLIP_NEGATIVE_PROMPTS", '["a branch, covered in snow"]')
    loaded = load_config(path).aiport
    assert not loaded.animal_clip_verify and loaded.animal_clip_negative_prompts == ["a branch, covered in snow"]


@pytest.mark.parametrize(("key", "value"), [
    ("min_margin", ".nan"), ("timeout_seconds", "0"), ("cache_seconds", ".inf"),
    ("positive_prompts", "[]"), ("negative_prompts", "a coat"), ("negative_prompts", "[' ']"),
])
def test_invalid_animal_verification_settings(tmp_path, key, value):
    path = tmp_path / "config.yaml"
    path.write_text(f"aiport:\n  animal_clip_{key}: {value}\n")
    with pytest.raises(ValueError, match=f"animal_clip_{key}"):
        load_config(path, use_env=False)
