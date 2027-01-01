"""Analysis motion regressions."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

from test_aiport import _analyzer_camera


async def test_committed_motion_pair_finishes_on_analyzer_replacement(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    start = {"edgeType": "start"}
    stop = {"edgeType": "stop"}
    cam.basic_motion = SimpleNamespace(ready=lambda *_: [(start, stop)], clear=Mock(), observe=Mock())
    entered, release = asyncio.Event(), asyncio.Event()
    sent = []
    ws = object()
    svc._ws = ws
    async def send(_name, payload):
        sent.append(payload["edgeType"])
        if payload is start:
            entered.set()
            await release.wait()
        return 1
    monkeypatch.setattr(svc, "_send_msg", send)
    monkeypatch.setattr(svc, "_ensure_analyzer", Mock())
    cam.analyzer_task = asyncio.create_task(svc._apply_motion_edges(
        cam, wall_ms=1000, stream_ms=500, frame_mono_ms=1000, read_mono_ms=1000, clock_epoch=object(),
    ))
    await asyncio.wait_for(entered.wait(), 2)
    replace = asyncio.create_task(svc._set_analysis_source(cam, object(), active="profile"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(replace, 2)
    assert sent == ["start", "stop"]


async def test_repeated_cancellation_does_not_cancel_committed_pair(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    start, stop = {"edgeType": "start"}, {"edgeType": "stop"}
    cam.basic_motion = SimpleNamespace(ready=lambda *_: [(start, stop)], clear=Mock(), observe=Mock())
    entered, release = asyncio.Event(), asyncio.Event()
    sent = []
    svc._ws = object()

    async def send(_name, payload):
        sent.append(payload["edgeType"])
        if payload is start:
            entered.set()
            await release.wait()
        return 1

    monkeypatch.setattr(svc, "_send_msg", send)
    task = asyncio.create_task(svc._apply_motion_edges(
        cam, wall_ms=1000, stream_ms=500, frame_mono_ms=1000, read_mono_ms=1000, clock_epoch=object(),
    ))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert sent == ["start", "stop"]
    assert cam.basic_motion_events == 1
    assert not cam.motion_delivery_tasks


async def test_shutdown_finishes_committed_pair_but_unpair_does_not(tmp_path, monkeypatch):
    for shutdown in (False, True):
        svc, cam = _analyzer_camera(tmp_path)
        entered, release = asyncio.Event(), asyncio.Event()
        sent = []
        ws = svc._ws = object()

        async def send(_name, payload, sent=sent, entered=entered, release=release):
            sent.append(payload["edgeType"])
            if payload["edgeType"] == "start":
                entered.set()
                await release.wait()
            return 1

        monkeypatch.setattr(svc, "_send_msg", send)
        task = asyncio.create_task(svc._deliver_motion_pair(
            cam, ws, {"edgeType": "start"}, {"edgeType": "stop"}, None,
        ))
        await asyncio.wait_for(entered.wait(), 2)
        if shutdown:
            svc._stopping = True
            cam.motion_shutdown_draining = True
        svc._cameras.pop(cam.device_id)
        release.set()
        assert await task is shutdown
        assert sent == (["start", "stop"] if shutdown else ["start"])


async def test_motion_pair_rechecks_frame_before_first_send(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc._ws = object()
    send = Mock()
    monkeypatch.setattr(svc, "_send_msg", send)

    def stale():
        raise ValueError("stale frame")

    try:
        await svc._deliver_motion_pair(cam, svc._ws, {}, {}, stale)
    except ValueError:
        pass
    else:
        raise AssertionError("stale frame was accepted")
    send.assert_not_called()
    assert not cam.motion_delivery_lock.locked()


async def test_motion_pair_does_not_stop_on_replaced_socket_or_failed_start(tmp_path, monkeypatch):
    for replace in (False, True):
        svc, cam = _analyzer_camera(tmp_path)
        ws = svc._ws = object()
        sent = []

        async def send(_name, payload, sent=sent, replace=replace, svc=svc):
            sent.append(payload)
            if replace:
                svc._ws = object()
                return 1
            return 0

        monkeypatch.setattr(svc, "_send_msg", send)
        assert not await svc._deliver_motion_pair(cam, ws, {"edgeType": "start"}, {"edgeType": "stop"}, None)
        assert sent == [{"edgeType": "start"}]


async def test_policy_change_discards_unsubmitted_pair(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    ws = svc._ws = object()
    send = Mock()
    monkeypatch.setattr(svc, "_send_msg", send)
    await cam.motion_delivery_lock.acquire()
    try:
        task = asyncio.create_task(svc._deliver_motion_pair(cam, ws, {}, {}, None, cam.basic_policy_revision))
        await asyncio.sleep(0)
        cam.basic_policy_revision += 1
    finally:
        cam.motion_delivery_lock.release()
    assert not await task
    send.assert_not_called()
