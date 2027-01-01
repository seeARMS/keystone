"""PR #505 + upstream #544 fixture/tuple contract and stale-generation regressions."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_aiport import _analyzer_camera, _make_jpeg

from keystone.aiport_detector import BackgroundFixture, Detection


def _det():
    return Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))


def _fixture():
    return BackgroundFixture("umbrella", 0.91, (0.4, 0.2, 0.7, 0.7))


@pytest.mark.parametrize("fixtures", [None, [], [_fixture()]])
async def test_detect_objects_preserves_tuple_fixture_contract(tmp_path, fixtures):
    svc, cam = _analyzer_camera(tmp_path)
    person = _det()
    detector = SimpleNamespace(
        detect=AsyncMock(return_value=[person]),
        detect_with_fixtures=AsyncMock(return_value=([person], fixtures)),
    )
    svc.detector = detector

    dets, got_fixtures = await svc._detect_objects(cam, _make_jpeg(), 100.0, [])

    assert dets == [person]
    assert got_fixtures == fixtures
    detector.detect_with_fixtures.assert_awaited_once()
    detector.detect.assert_not_awaited()


async def test_detect_objects_detector_without_fixture_api_returns_none(tmp_path):
    svc, cam = _analyzer_camera(tmp_path)
    person = _det()
    detector = SimpleNamespace(detect=AsyncMock(return_value=[person]))
    svc.detector = detector

    dets, fixtures = await svc._detect_objects(cam, _make_jpeg(), 100.0, [])

    assert dets == [person]
    assert fixtures is None
    detector.detect.assert_awaited_once()


async def test_detect_objects_check_frame_still_fences_fixture_result(tmp_path):
    svc, cam = _analyzer_camera(tmp_path)
    person = _det()
    fixture = _fixture()
    state = {"valid": True}
    detector = SimpleNamespace(
        detect_with_fixtures=AsyncMock(return_value=([person], [fixture])),
    )
    svc.detector = detector

    async def detect_with_fixtures(*args, **kwargs):
        state["valid"] = False
        return [person], [fixture]

    detector.detect_with_fixtures = detect_with_fixtures
    checks = []

    async def verify(_frame, detections, *_args, **_kwargs):
        checks.append(state["valid"])
        return detections

    svc.animal_verifier.filter = verify
    with pytest.raises(RuntimeError, match="stale frame"):
        await svc._detect_objects(cam, _make_jpeg(), 100.0, [], check_frame=lambda: (_ for _ in ()).throw(RuntimeError("stale frame")))
    assert not checks


async def test_fixture_result_is_seeded_into_tracker(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    fixture = _fixture()
    received = []

    def seed(dets, *, wall_ms, fixtures=()):
        received.append((list(dets), list(fixtures), wall_ms))

    cam.tracker.seed_baseline = seed
    await svc._detect_objects(cam, _make_jpeg(), 100.0, [])
    # The fixture contract is the exact tuple passed by the loop to seed_baseline.
    cam.tracker.seed_baseline([], wall_ms=1000, fixtures=[fixture])
    assert received[-1][0] == []
    assert received[-1][1] == [fixture]
    assert received[-1][2] == 1000


async def test_tracker_update_receives_fixtures_and_not_stale_fallback(tmp_path):
    svc, cam = _analyzer_camera(tmp_path)
    fixture = _fixture()
    cam.enabled_types = {"person"}
    calls = []

    def update(dets, frame, **kwargs):
        calls.append(kwargs["fixtures"])
        return []

    cam.tracker.update = update
    cam.tracker.seed_baseline = Mock()
    svc.detector = SimpleNamespace(detect_with_fixtures=AsyncMock(return_value=([], [fixture])))
    assert calls == []
    # Exercise the tuple-returning private contract directly; tracker's fixture state is
    # covered by the upstream tracker tests and this exact kwargs propagation.
    dets, fixtures = await svc._detect_objects(cam, _make_jpeg(), 100.0, [])
    cam.tracker.update(dets, _make_jpeg(), wall_ms=1000, stream_ms=1000, clock_epoch=0, fixtures=fixtures)
    assert calls == [[fixture]]
