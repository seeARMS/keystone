import asyncio
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from PIL import Image
from yarl import URL as CameraURL

from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import SmartDetectTracker, SnapshotRingBuffer
from keystone.config import Config
from keystone.onvif_camera import OnvifCameraSupport
from keystone.onvif_events import MEDIA2
from keystone.onvif_features import OnvifCapabilities, OnvifProfile
from keystone.onvif_metadata import MetadataDocuments, parse_metadata
from keystone.onvif_metadata import OnvifDetection as Detection

CAMERA = "020000000001"
OTHER = "020000000002"
URL = "rtsp://192.0.2.10/camera"


def enable_camera_analytics(cfg, monkeypatch, **capabilities):
    cfg.aiport.use_camera_onvif_capabilities = True
    profile = OnvifProfile(MEDIA2, CameraURL("http://192.0.2.10/media2"), "high", "analytics", True)
    caps = OnvifCapabilities(
        profile=profile, object_types=frozenset({"person", "vehicle", "animal"}), **capabilities,
    )
    monkeypatch.setattr("keystone.onvif_camera.discover_onvif_capabilities", AsyncMock(return_value=caps))


def test_profile_m_metadata_and_empty_frame():
    document = b"""<tt:MetadataStream xmlns:tt="http://www.onvif.org/ver10/schema">
      <tt:VideoAnalytics><tt:Frame UtcTime="2026-01-01T00:00:00.123456Z">
        <tt:Object ObjectId="17"><tt:Appearance>
          <tt:Shape><tt:BoundingBox left="-0.6" top="0.8" right="0.2" bottom="0.0"/></tt:Shape>
          <tt:Class><tt:ClassCandidate><tt:Type>Vehicle</tt:Type><tt:Likelihood>0.9</tt:Likelihood></tt:ClassCandidate></tt:Class>
          <tt:ImageRef>http://192.0.2.10/crop/1</tt:ImageRef>
          <tt:Image>YWJj</tt:Image>
        </tt:Appearance></tt:Object>
      </tt:Frame><tt:Frame UtcTime="2026-01-01T00:00:01Z"/></tt:VideoAnalytics></tt:MetadataStream>"""
    [(capture, boxes), (_, empty)] = list(parse_metadata(next(MetadataDocuments().feed(document))))
    assert capture == 1767225600123456
    assert boxes[0].box_1000 == (200, 100, 400, 400)
    assert boxes[0].object_type == "vehicle"
    assert boxes[0].confidence == 0.9
    assert boxes[0].source_object_id == 17
    assert boxes[0].image_ref == "http://192.0.2.10/crop/1"
    assert boxes[0].image_data == "YWJj"
    assert empty == []


@pytest.mark.parametrize(("kind", "vehicle_info", "expected"), [
    ("Vehicle", "Bus", "bus"),
    ("Vehicle", "Truck", "truck"),
    ("Bus", "", "bus"),
    ("Truck", "", "truck"),
    ("Vehicle", "Car", None),
    ("Vehicle", "SUV", None),
    ("Motorcycle", "", None),
    ("Vehicle", "", None),
])
def test_native_vehicle_subtypes_in_protect_reports(kind, vehicle_info, expected):
    vehicle_xml = f'<tt:VehicleInfo><tt:Type Likelihood="0.9">{vehicle_info}</tt:Type></tt:VehicleInfo>' if vehicle_info else ""
    document = f"""<tt:MetadataStream xmlns:tt="http://www.onvif.org/ver10/schema">
      <tt:VideoAnalytics><tt:Frame UtcTime="2026-01-01T00:00:00Z">
        <tt:Object ObjectId="17"><tt:Appearance>
          <tt:Shape><tt:BoundingBox left="-0.6" top="0.8" right="0.2" bottom="0.0"/></tt:Shape>
          <tt:Class><tt:Type Likelihood="0.9">{kind}</tt:Type></tt:Class>
          {vehicle_xml}
        </tt:Appearance></tt:Object>
      </tt:Frame></tt:VideoAnalytics></tt:MetadataStream>""".encode()
    [(_, detections)] = parse_metadata(next(MetadataDocuments().feed(document)))
    assert detections[0].vehicle_type == expected
    tracker = SmartDetectTracker(CAMERA, SnapshotRingBuffer())
    support = OnvifCameraSupport(enabled=True, object_rules_active=True)
    support.object_classes[1] = frozenset({"vehicle"})
    (enter,) = support.object_reports(tracker, detections, wall_ms=10000, stream_ms=5000)
    (history,) = support.historical_reports(tracker, detections, wall_ms=7000, stream_ms=2000)
    expected_attr = {"val": expected, "confidence": 90} if expected else None
    for report in (enter, history):
        assert report["descriptors"][0]["trackerID"] == 17
        assert report["descriptors"][0]["attributes"]["vehicleType"] == expected_attr
    support.objects[17].best_crop = (b"jpeg", 32, 32)
    (leave,) = support.finish_objects(tracker)
    assert leave["trackerIDAttrMap"]["17"].get("vehicleType") == expected_attr


@pytest.mark.parametrize(("encoded", "expected"), [
    ("AAD8AA==", None),  # malformed literal sequence for a 2x4 bitmap
    ("AKA=", [[True, False, True, False], [False, False, False, False]]),
    ("AAA=", [[False] * 4, [False] * 4]),
    ("//8=", None),  # a repeat expands beyond the specified grid
    ("invalid!", None),
])
def test_motion_in_cells_decodes_or_falls_back(encoded, expected):
    document = f"""<tt:MetadataStream xmlns:tt="http://www.onvif.org/ver10/schema">
      <tt:VideoAnalytics><tt:Frame UtcTime="2026-01-01T00:00:00Z">
        <tt:Extension><tt:MotionInCells Columns="4" Rows="2" Cells="{encoded}"/></tt:Extension>
      </tt:Frame></tt:VideoAnalytics></tt:MetadataStream>""".encode()
    [frame] = parse_metadata(next(MetadataDocuments().feed(document)))
    if expected is None:
        assert len(frame) == 2
    else:
        assert frame[2].cells.tolist() == expected


def test_motion_in_cells_packbits_repeat():
    document = b"""<tt:MetadataStream xmlns:tt="http://www.onvif.org/ver10/schema">
      <tt:VideoAnalytics><tt:Frame UtcTime="2026-01-01T00:00:00Z">
        <tt:Extension><tt:MotionInCells Columns="8" Rows="6" Cells="/v/+8A=="/></tt:Extension>
      </tt:Frame></tt:VideoAnalytics></tt:MetadataStream>"""
    [(_, _, grid)] = parse_metadata(next(MetadataDocuments().feed(document)))
    assert grid.cells.tolist() == [[True] * 8] * 3 + [[True] * 4 + [False] * 4] * 3


def _camera_vehicle(object_id, x):
    return Detection("vehicle", 0.95, (x, 100, 50, 50),
                     (x / 1000, 0.1, (x + 50) / 1000, 0.15), source_object_id=object_id)


@pytest.mark.parametrize("camera_motion", [False, True])
def test_camera_object_ids_survive_occlusion_without_stale_boxes(camera_motion):
    tracker = SmartDetectTracker(device_id=CAMERA, snapshots=SnapshotRingBuffer())
    support = OnvifCameraSupport()
    if camera_motion:
        tracker.set_camera_motion(True, wall_ms=900, stream_ms=0)

    (enter,) = support.object_reports(tracker,[_camera_vehicle(17, 780)], wall_ms=1000, stream_ms=100)
    tracker_id = enter["descriptors"][0]["trackerID"]
    # The same object reappears well beyond the geometric tracker’s match gate.
    (moving,) = support.object_reports(tracker,[_camera_vehicle(17, 100)], wall_ms=1200, stream_ms=300)
    assert [(d["trackerID"], d["coord"]) for d in moving["descriptors"]] == [
        (tracker_id, [100, 100, 50, 50]),
    ]

    # A different camera object at exactly the last location must get its own identity.
    (moving,) = support.object_reports(tracker,[_camera_vehicle(18, 100)], wall_ms=1400, stream_ms=500)
    (descriptor,) = moving["descriptors"]
    assert descriptor["trackerID"] != tracker_id
    second_id = descriptor["trackerID"]
    (moving,) = support.object_reports(tracker,[_camera_vehicle(18, 200)], wall_ms=1600, stream_ms=700)
    assert [d["trackerID"] for d in moving["descriptors"]] == [second_id]

    # A returning camera object keeps its original track and both objects remain distinct.
    (moving,) = support.object_reports(tracker,[_camera_vehicle(17, 500), _camera_vehicle(18, 300)],
                               wall_ms=1800, stream_ms=900)
    assert {d["trackerID"]: d["coord"][0] for d in moving["descriptors"]} == {
        tracker_id: 500, second_id: 300,
    }


def test_camera_object_leave_uses_last_observed_duration():
    tracker = SmartDetectTracker(device_id=CAMERA, snapshots=SnapshotRingBuffer())
    support = OnvifCameraSupport()
    support.object_reports(tracker,[_camera_vehicle(17, 780)], wall_ms=1000, stream_ms=100)
    support.object_reports(tracker,[_camera_vehicle(17, 500)], wall_ms=2000, stream_ms=1100)
    (leave,) = support.object_reports(tracker,[], wall_ms=6000, stream_ms=5100)
    assert leave["edgeType"] == "leave"
    assert leave["descriptors"][0]["duration"] == 1000


def test_camera_object_survives_ordinary_motion_clear_and_short_empty_frame(monkeypatch):
    tracker = SmartDetectTracker(device_id=CAMERA, snapshots=SnapshotRingBuffer())
    support = OnvifCameraSupport()
    monkeypatch.setattr(tracker, "_associate", Mock(side_effect=AssertionError("local association called")))
    tracker.set_camera_motion(True, wall_ms=900, stream_ms=0)
    (enter,) = support.object_reports(tracker,[_camera_vehicle(17, 780)], wall_ms=1000, stream_ms=100)
    tracker_id = enter["descriptors"][0]["trackerID"]
    assert tracker.set_camera_motion(False, wall_ms=1050, stream_ms=150) == []
    assert support.object_reports(tracker,[], wall_ms=1070, stream_ms=170) == []
    from dataclasses import replace

    (moving,) = support.object_reports(tracker,[replace(_camera_vehicle(17, 100), confidence=0.33)], wall_ms=1140, stream_ms=240)
    assert [d["trackerID"] for d in moving["descriptors"]] == [tracker_id]
    assert tracker_id == 17 and moving["descriptors"][0]["confidenceLevel"] == 33


def test_camera_object_id_reuse_after_clock_epoch_creates_new_track():
    tracker = SmartDetectTracker(device_id=CAMERA, snapshots=SnapshotRingBuffer())
    support = OnvifCameraSupport()
    epoch = object()
    (enter,) = support.object_reports(tracker,[_camera_vehicle(17, 780)], wall_ms=1000, stream_ms=100,
                              clock_epoch=epoch)
    leave, reenter = support.object_reports(tracker,[_camera_vehicle(17, 100)], wall_ms=1200, stream_ms=0,
                                    clock_epoch=object())
    assert leave["edgeType"] == "leave"
    assert reenter["edgeType"] == "enter"
    assert reenter["descriptors"][0]["trackerID"] == enter["descriptors"][0]["trackerID"] == 17


@pytest.mark.parametrize("chunk_size", [1, 7, 65536])
def test_metadata_xml_stream_frames_concatenated_and_split_documents(chunk_size):
    documents = [
        b'<tt:MetadataStream xmlns:tt="http://www.onvif.org/ver10/schema"/>',
        '<?xml version="1.0"?><m:MetadataStream xmlns:m="http://www.onvif.org/ver10/schema">'
        '<!-- é --> <m:VideoAnalytics/></m:MetadataStream>'.encode(),
    ]
    stream = b"\n".join(documents)
    parser = MetadataDocuments()
    parsed = [doc for offset in range(0, len(stream), chunk_size)
              for doc in parser.feed(stream[offset:offset + chunk_size])]
    assert [root.tag for root in parsed] == ["{http://www.onvif.org/ver10/schema}MetadataStream"] * 2
    assert parsed[1].find("{http://www.onvif.org/ver10/schema}VideoAnalytics") is not None
    assert not parser.buffer


def test_metadata_xml_stream_reassembles_large_fragmented_document():
    document = b'<tt:MetadataStream xmlns:tt="http://www.onvif.org/ver10/schema"><tt:Image>' + (
        b"a" * 12000
    ) + b"</tt:Image></tt:MetadataStream>"
    parser = MetadataDocuments()
    parsed = [doc for offset in range(0, len(document), 1320)
              for doc in parser.feed(document[offset:offset + 1320])]
    assert len(parsed) == 1
    assert len(parsed[0][0].text) == 12000
    assert not parser.buffer


def test_metadata_xml_stream_rejects_unsafe_or_invalid_documents():
    with pytest.raises(ValueError, match="DTD"):
        list(MetadataDocuments().feed(b'<!DOCTYPE a [<!ENTITY x "bad">]><a>&x;</a>'))
    with pytest.raises(ValueError, match="Malformed"):
        list(MetadataDocuments().feed(b'<root></wrong>'))
    with pytest.raises(ValueError, match="nesting"):
        list(MetadataDocuments().feed(b"<root>" * 65 + b"</root>" * 65))
    with pytest.raises(ValueError, match="size limit"):
        list(MetadataDocuments().feed(b'<root>' + b'a' * (256 * 1024)))


async def test_mixed_cameras_use_independent_analytics_and_capabilities(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path)
    enable_camera_analytics(cfg, monkeypatch)
    cfg.aiport.substream_discovery = False
    cfg.aiport.camera_motion_events = "auto"
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
    metadata = AsyncMock()
    builtin = AsyncMock()
    monkeypatch.setattr("keystone.onvif_camera.OnvifCameraSupport._analyze_metadata", metadata)
    monkeypatch.setattr(svc, "_analyze_camera_loop", builtin)
    monkeypatch.setattr(svc, "_create_camera_relay", lambda cam: Mock())
    monkeypatch.setattr(svc, "_start_motion_listener", Mock())
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    emit_ready = svc._emit_camera_ready
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())

    # Global AI Port capabilities are shared by the handshake.
    assert "person" in svc._features_payload()["smartDetect"]
    for device_id in (CAMERA, OTHER):
        result = await svc._handle_onvif_stream_control(
            {"deviceID": device_id, "streamUrl": URL}, onvif=device_id == CAMERA,
        )
        assert result["status"] == "started"
    await asyncio.sleep(0)
    onvif, local = svc._cameras[CAMERA], svc._cameras[OTHER]
    assert metadata.await_count == 1
    assert metadata.call_args.args[:2] == (svc, onvif)
    builtin.assert_awaited_once_with(local)
    send = AsyncMock()
    monkeypatch.setattr(svc, "_send_msg", send)
    svc.connected = True
    with monkeypatch.context() as patch:
        patch.setattr(asyncio, "sleep", AsyncMock())
        await emit_ready(onvif)
        await emit_ready(local)
    flags = {payload["deviceID"]: payload for name, payload in (call.args for call in send.await_args_list)
             if name == "EventFeatureFlagsUpdated"}
    assert flags[CAMERA]["smartDetect"] == flags[OTHER]["smartDetect"]
    for key in ("smartDetectLines", "smartDetectLoiterZones", "squareEventThumbnail", "supportAccessLPOnly"):
        assert flags[CAMERA][key] is flags[OTHER][key] is True
    assert flags[CAMERA]["audioCodecs"] == flags[OTHER]["audioCodecs"] == ["aac"]
    statuses = [payload for name, payload in (call.args for call in send.await_args_list)
                if name == "EventAIPortStatus"]
    assert len(statuses) == 2 and all(status["isSmartDetectReady"] for status in statuses)
    for device in (CAMERA, OTHER):
        camera_flags = [payload for name, payload in (call.args for call in send.await_args_list)
                        if name == "EventFeatureFlagsUpdated" and payload["deviceID"] == device]
        assert camera_flags == [flags[device], flags[device]]
    assert onvif.onvif.inference_active and not local.onvif.inference_active
    svc._handle_smart_detect_settings({"deviceID": CAMERA, "objectTypes": ["person", "vehicle"]})
    assert onvif.enabled_types == {"person", "vehicle"}
    assert onvif.motion_uses_relay_clock
    assert not local.motion_uses_relay_clock


@pytest.mark.parametrize("camera_skew_ms", [None, 0, 2000])
@pytest.mark.parametrize(("capture_us", "recorded_ms", "expected"), [
    (1767225600123456, 5000, True),
    (1767225602000000, 5000, False),  # Video has not reached this timestamp.
    (1767225590000000, 5000, False),  # Stale metadata.
    (1767225595500000, 1000, False),  # Before the recording started.
])
async def test_metadata_camera_emits_existing_smart_event_without_inference(
    tmp_path, monkeypatch, capture_us, recorded_ms, expected, camera_skew_ms,
):
    from keystone import onvif_metadata

    cfg = Config(state_dir=tmp_path)
    enable_camera_analytics(cfg, monkeypatch)
    cfg.aiport.substream_discovery = False
    detector = Mock()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=detector)

    async def frames(uri, ffmpeg_path):
        assert uri == URL
        document = b"""<tt:MetadataStream xmlns:tt="http://www.onvif.org/ver10/schema">
          <tt:VideoAnalytics><tt:Frame UtcTime="2026-01-01T00:00:00.123456Z">
            <tt:Object ObjectId="17"><tt:Appearance>
              <tt:Shape><tt:BoundingBox left="-0.8" top="0.8" right="-0.2" bottom="-0.2"/></tt:Shape>
              <tt:Class><tt:Type Likelihood="0.95">Human</tt:Type></tt:Class>
            </tt:Appearance></tt:Object>
          </tt:Frame></tt:VideoAnalytics></tt:MetadataStream>"""
        parsed = list(parse_metadata(next(MetadataDocuments().feed(document))))
        yield [(capture_us + (camera_skew_ms or 0) * 1000, parsed[0][1])]
        await asyncio.Event().wait()

    relay = svc._create_camera_relay(PairedCameraState(device_id=CAMERA, stream_url=URL))
    relay.last_video_wall_clock_ms, relay.last_video_stream_clock_ms = 1767225600400, recorded_ms
    if camera_skew_ms is not None:
        import struct

        CameraClock = pytest.importorskip("keystone.aiport_camera_clock").CameraClock

        relay._camera_clock_enabled = True
        relay._camera_clock = clock = CameraClock()
        clock.recording_disabled = bool(camera_skew_ms)
        origin = 1767225600400 + camera_skew_ms - recorded_ms
        for pts in (0, 100, 200):
            utc = origin + pts
            ntp = ((utc + 2_208_988_800_000) * (1 << 32) + 999) // 1000
            packet = struct.pack(">IIQQ", 0x01000018, 1, ntp, pts * 90)
            clock.observe(packet, pts, utc - camera_skew_ms)
        assert clock.utc_trusted is (camera_skew_ms == 0)
    relay.start = Mock()
    monkeypatch.setattr(onvif_metadata, "metadata_frames", frames)
    monkeypatch.setattr(svc, "_create_camera_relay", lambda cam: relay)
    monkeypatch.setattr(svc, "_start_motion_listener", Mock())
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    monkeypatch.setattr(svc, "_send_msg", AsyncMock(return_value=True))
    event = asyncio.Event()
    messages = []

    async def emit(cam, payload):
        messages.append(payload)
        event.set()

    monkeypatch.setattr(svc, "_emit_smart_event", emit)
    await svc._handle_onvif_stream_control({"deviceID": CAMERA, "streamUrl": URL})
    cam = svc._cameras[CAMERA]
    try:
        if expected:
            await asyncio.wait_for(event.wait(), timeout=2)
            assert messages[0]["edgeType"] == "enter"
            assert messages[0]["descriptors"][0]["objectType"] == "person"
            assert messages[0]["clockWall"] == 1767225600123
            assert messages[0]["clockStream"] == 4723
        else:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(event.wait(), timeout=1)
            assert not messages
        detector.detect.assert_not_called()
    finally:
        cam.analyzer_task.cancel()
        await asyncio.gather(cam.analyzer_task, return_exceptions=True)

async def test_metadata_heartbeats_keep_existing_motion_clock_active(tmp_path, monkeypatch):
    from keystone import onvif_metadata

    cfg = Config(state_dir=tmp_path)
    enable_camera_analytics(cfg, monkeypatch)
    cfg.aiport.camera_motion_events = "auto"
    cfg.aiport.substream_discovery = False
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())

    async def frames(uri, ffmpeg_path):
        assert uri == URL
        while True:
            yield []
            await asyncio.sleep(0.05)

    relay = svc._create_camera_relay(PairedCameraState(device_id=CAMERA, stream_url=URL))
    relay.last_video_wall_clock_ms, relay.last_video_stream_clock_ms = 1767225600400, 5000
    relay.start = Mock()
    motion = AsyncMock()
    monkeypatch.setattr(onvif_metadata, "metadata_frames", frames)
    monkeypatch.setattr(svc, "_create_camera_relay", lambda cam: relay)
    monkeypatch.setattr(svc, "_start_motion_listener", Mock())
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    monkeypatch.setattr(svc, "_apply_motion_edges", motion)
    monkeypatch.setattr(svc, "_send_msg", AsyncMock(return_value=True))
    await svc._handle_onvif_stream_control({"deviceID": CAMERA, "streamUrl": URL})
    cam = svc._cameras[CAMERA]
    try:
        async with asyncio.timeout(2):
            while motion.await_count < 3:
                await asyncio.sleep(0.01)
        epoch = motion.await_args_list[0].kwargs["clock_epoch"]
        assert all(call.kwargs["clock_epoch"] is epoch for call in motion.await_args_list)
    finally:
        cam.analyzer_task.cancel()
        await asyncio.gather(cam.analyzer_task, return_exceptions=True)


@pytest.mark.parametrize(("mode", "smart", "basic"), [
    ("auto", False, True), ("auto", True, False), (True, True, True),
])
@pytest.mark.parametrize("grid_source", ["absent", "inside", "outside", "empty", "stale", "disabled", "lost", "unsupported"])
async def test_profile_m_ordinary_motion_reuses_frame_sampler(tmp_path, monkeypatch, mode, smart, basic, grid_source):
    from keystone import onvif_metadata
    from keystone.aiport_basic_motion import MotionSample

    cfg = Config(state_dir=tmp_path)
    cfg.aiport.ordinary_motion_events = mode
    cfg.aiport.camera_motion_events = "off" if grid_source == "disabled" else "auto"
    enable_camera_analytics(
        cfg, monkeypatch, motion_cells=grid_source != "unsupported",
        snapshot_uri=CameraURL("http://192.0.2.10/snapshot.jpg"),
    )
    cfg.aiport.substream_discovery = False
    detector = Mock()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=detector)
    base = 1767225600000
    relay = svc._create_camera_relay(PairedCameraState(device_id=CAMERA, stream_url=URL))
    relay.last_video_wall_clock_ms, relay.last_video_stream_clock_ms = base, 0
    relay.start = Mock()
    person = Detection("person", .95, (100, 200, 200, 600), (.1, .2, .3, .8), source_object_id=5)
    fallback = grid_source in ("absent", "stale", "disabled", "lost", "unsupported")
    sampled = asyncio.Event()
    if fallback:
        monkeypatch.setattr(onvif_metadata, "MOTION_GRID_TIMEOUT_S", 0.01)

    async def sampler(cam):
        polygon_samples = cam.onvif.polygon_samples
        for tick in (1000, 2000, 3000, 4000):
            polygon_samples.append((
                relay.restarts, int(onvif_metadata.time.monotonic() * 1000),
                MotionSample(b"", base + tick, tick, 1000), (7,) if tick <= 2000 else (),
            ))
        sampled.set()
        await asyncio.Future()

    async def metadata_frames(uri, ffmpeg_path):
        first = (base * 1000, [])
        if grid_source == "stale":
            first = ((base - 1000) * 1000, None, onvif_metadata.MotionCells(np.ones((2, 4), dtype=bool)))
        elif grid_source == "lost":
            first = (base * 1000, None, onvif_metadata.MotionCells(np.zeros((2, 4), dtype=bool)))
        yield [first]
        if fallback:
            await asyncio.sleep(0.02)
            yield []
            await sampled.wait()
        for tick in (1000, 2000, 3000, 4000):
            relay.last_video_wall_clock_ms, relay.last_video_stream_clock_ms = base + tick, tick
            frame = ((base + tick) * 1000, [person] if smart and tick <= 2000 else [])
            if grid_source not in ("absent", "stale", "lost", "unsupported"):
                grid = np.zeros((2, 4), dtype=bool)
                if tick <= 2000 and grid_source in ("inside", "outside"):
                    grid[:, 0 if grid_source == "inside" else 3] = True
                # A motion-only report and an independently delivered object
                # report can legitimately have the very same capture stamp.
                yield [(frame[0], None, onvif_metadata.MotionCells(grid)), frame]
            else:
                yield [frame]
            await asyncio.sleep(0)

    preview = BytesIO()
    Image.new("RGB", (16, 16)).save(preview, format="JPEG")
    snapshot = AsyncMock(return_value=preview.getvalue())
    monkeypatch.setattr(onvif_metadata.MetadataImages, "snapshot", snapshot)
    monkeypatch.setattr(svc, "_motion_clocks", lambda cam: (relay.last_video_wall_clock_ms,
                        relay.last_video_stream_clock_ms, int(onvif_metadata.time.monotonic() * 1000)))
    monkeypatch.setattr(onvif_metadata, "metadata_frames", metadata_frames)
    monkeypatch.setattr(svc, "_create_camera_relay", lambda cam: relay)
    monkeypatch.setattr(svc, "_start_motion_listener", Mock())
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    monkeypatch.setattr(svc, "_analyze_camera_loop", sampler)
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    await svc._dispatch_rpc("ChangeSmartMotionSettings", {
        "deviceID": CAMERA, "enable": True, "zones": {"7": {"coord": [0, 0, 500, 0, 500, 1000, 0, 1000]}},
    })
    await svc._handle_onvif_stream_control({"deviceID": CAMERA, "streamUrl": URL})
    cam = svc._cameras[CAMERA]
    await asyncio.wait_for(cam.analyzer_task, 2)
    messages = [(c.args[0], c.args[1]) for c in send.await_args_list]
    ordinary = [payload for name, payload in messages if name == "EventSmartMotion"]
    basic = basic and grid_source not in ("outside", "empty")
    assert bool(ordinary) == basic
    if basic:
        assert [(p["edgeType"], p["clockStream"], p["levels"]) for p in ordinary] == [
            ("start", 1000, {"7": 1}), ("stop", 3000, {"7": 1}),
        ]
    assert any(name == "EventSmartDetect" for name, _ in messages) == smart
    detector.detect.assert_not_called()
    assert sampled.is_set() == fallback
    if grid_source == "inside":
        snapshot.assert_awaited_once()
        if basic:
            assert ordinary[0]["motionSnapshot"]
    else:
        snapshot.assert_not_awaited()


async def test_metadata_images_accept_only_verified_camera_origin():
    import base64
    from io import BytesIO
    from types import SimpleNamespace

    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from PIL import Image

    from keystone import onvif_metadata as metadata

    buf = BytesIO()
    Image.new("RGB", (32, 32), "red").save(buf, format="JPEG")
    jpeg = buf.getvalue()
    requested = []

    async def image(request):
        requested.append(request.path)
        return web.Response(body=jpeg, content_type="image/jpeg")

    app = web.Application()
    app.router.add_get("/image", image)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        origin = server.make_url("/")
        from keystone.onvif_events import MEDIA
        from keystone.onvif_features import OnvifCapabilities

        images = metadata.MetadataImages(
            session, f"rtsp://{origin.host}/high", OnvifCapabilities(services={MEDIA: origin}),
        )
        track = SimpleNamespace(object_type="person", tracker_id=1, best_box_1000=(1, 2, 3, 4), best_wall_ms=500, best_crop=None)
        tracks = [track]
        detection = SimpleNamespace(object_type="person", source_object_id=1, box_1000=track.best_box_1000, image_ref="http://192.0.2.20/image", image_data=None)
        await images.cache(tracks, [detection], 500)
        assert track.best_crop is None
        detection.image_ref = str(server.make_url("/image"))
        await images.cache(tracks, [detection], 500)
        assert track.best_crop == (jpeg, 32, 32)
        assert requested == ["/image"]
        track.best_crop = None
        detection.image_ref = None
        images.origins.clear()
        detection.image_data = base64.b64encode(jpeg).decode()
        await images.cache(tracks, [detection], 500)
        assert track.best_crop == (jpeg, 32, 32)
        assert requested == ["/image"]
        track.best_crop = None
        detection.image_data = "invalid!"
        await images.cache(tracks, [detection], 500)
        assert track.best_crop is None


async def test_camera_rule_clear_uses_camera_ids_and_preserves_short_occlusions():
    from dataclasses import replace
    from xml.dom.minidom import parseString

    from keystone.aiport_detector import SmartZone
    from keystone.onvif_events import OBJECT_TOPIC, SCHEMA, WSNT

    support = OnvifCameraSupport(enabled=True, object_rules_active=True, listened_topics=(OBJECT_TOPIC,))
    tracker = SmartDetectTracker(CAMERA, SnapshotRingBuffer(), zones=[SmartZone(3, [])])
    cam = PairedCameraState(CAMERA, URL)

    async def notice(classes, stamp):
        xml = f'''<r xmlns:wsnt="{WSNT}" xmlns:tt="{SCHEMA}"><wsnt:NotificationMessage>
          <wsnt:Topic>tns1:RuleEngine/ObjectDetection/Object</wsnt:Topic><wsnt:Message>
          <tt:Message UtcTime="{stamp}" PropertyOperation="Changed"><tt:Source>
          <tt:SimpleItem Name="Rule" Value="keystone-object-3"/></tt:Source>
          <tt:Data><tt:SimpleItem Name="ClassTypes" Value="{classes}"/></tt:Data>
          </tt:Message></wsnt:Message></wsnt:NotificationMessage></r>'''
        await support.observe_rule_messages(parseString(xml).documentElement, cam)

    vehicle = _camera_vehicle(7, 200)
    await notice("Vehicle", "2026-01-01T00:00:01Z")
    (enter,) = support.object_reports(tracker, [vehicle], wall_ms=1000, stream_ms=1000)
    assert enter["descriptors"][0]["trackerID"] == 7
    assert not tracker._event_open  # ordinary motion and local association own no camera objects
    assert support.object_reports(tracker, [], wall_ms=1400, stream_ms=1400) == []
    await notice("", "2026-01-01T00:00:01.450Z")
    (moving,) = support.object_reports(tracker, [replace(vehicle, confidence=0.33)], wall_ms=1470, stream_ms=1470)
    assert moving["edgeType"] == "moving" and moving["descriptors"][0]["trackerID"] == 7
    assert moving["descriptors"][0]["confidenceLevel"] == 33
    (leave,) = support.object_reports(tracker, [], wall_ms=1800, stream_ms=1800)
    assert leave["edgeType"] == "leave" and leave["descriptors"][0]["trackerID"] == 7


async def test_native_motion_region_interval_reuses_protect_delivery(tmp_path):
    from types import SimpleNamespace
    from xml.dom.minidom import parseString

    from keystone.aiport_basic_motion import BasicMotionPolicy, MotionSample
    from keystone.onvif_camera import MotionIntervalReport
    from keystone.onvif_events import REGION_TOPIC, SCHEMA, WSNT

    cfg = Config(state_dir=tmp_path)
    cfg.aiport.ordinary_motion_events = True
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
    cam = PairedCameraState(CAMERA, URL)
    cam.tracker = SmartDetectTracker(CAMERA, svc.snapshots)
    cam.onvif = support = OnvifCameraSupport(enabled=True, region_ids={7}, listened_topics=(REGION_TOPIC,))
    cam.relay = SimpleNamespace(last_video_stream_clock_ms=5000, last_video_wall_clock_ms=1767225605000)
    svc._cameras[CAMERA] = cam
    policy = BasicMotionPolicy((7,), start_ms=100, stop_ms=200)
    assert support.motion_reports(svc, cam, policy, MotionSample(b"", 1767225605000, 5000, 250)) is None

    def notice(state, stamp):
        return f'''<wsnt:NotificationMessage><wsnt:Topic>tns1:RuleEngine/MotionRegionDetector/Motion</wsnt:Topic>
          <wsnt:Message><tt:Message UtcTime="{stamp}" PropertyOperation="Changed"><tt:Source>
          <tt:SimpleItem Name="RuleName" Value="keystone-motion-7"/></tt:Source>
          <tt:Data><tt:SimpleItem Name="State" Value="{state}"/></tt:Data></tt:Message></wsnt:Message></wsnt:NotificationMessage>'''

    reply = parseString(f'<r xmlns:wsnt="{WSNT}" xmlns:tt="{SCHEMA}">'
                        + notice("true", "2026-01-01T00:00:01Z") + notice("false", "2026-01-01T00:00:04Z") + '</r>').documentElement
    await support.observe_rule_messages(reply, cam)
    reports = support.motion_reports(svc, cam, policy, MotionSample(b"", 1767225605000, 5000, 250))
    (report,) = reports
    assert isinstance(report, MotionIntervalReport)
    assert report.start["clockStream"] == 1000 and report.stop["clockStream"] == 4000
    send = AsyncMock(return_value=True)
    svc._send_msg = send
    await svc._send_onvif_report(cam, report)
    await svc._publish_basic_motion(cam, 1767225605000, 5000)
    assert [call.args[0] for call in send.call_args_list] == ["EventSmartMotion", "EventSmartMotion"]
    assert send.call_args_list[0].args[1]["levels"] == {"7": 1}
    assert send.call_args_list[0].args[1]["clockStream"] == 1100
    assert send.call_args_list[1].args[1]["clockStream"] == 4200
    await support.reset_rules(None, None)
    assert support.motion_reports(svc, cam, policy, MotionSample(b"", 1767225605000, 5000, 250)) is None


def test_camera_backfill_preserves_live_event_and_native_id():
    from dataclasses import replace

    tracker = SmartDetectTracker(CAMERA, SnapshotRingBuffer())
    support = OnvifCameraSupport(enabled=True, object_rules_active=True)
    support.object_classes[1] = frozenset({"vehicle"})
    epoch = object()
    live = _camera_vehicle(18, 800)
    (enter,) = support.object_reports(tracker, [live], wall_ms=10000, stream_ms=5000, clock_epoch=epoch)
    assert enter["edgeType"] == "enter"
    original_clocks = support.object_clocks
    original_boxes = tracker._published_boxes.copy()
    historic = replace(_camera_vehicle(18, 850), confidence=0.35)
    (backfill,) = support.historical_reports(tracker, [historic], wall_ms=9530, stream_ms=4530, clock_epoch=epoch)
    assert backfill["edgeType"] == "moving"
    assert (backfill["clockWall"], backfill["clockStream"]) == (9530, 4530)
    (descriptor,) = backfill["descriptors"]
    assert descriptor["trackerID"] == 18
    assert descriptor["timestamp"] == 9530 and descriptor["firstShownTimeMs"] == 9530
    assert descriptor["confidenceLevel"] == 35 and descriptor["coord"] == list(historic.box_1000)
    assert support.object_clocks == original_clocks and tracker._published_boxes == original_boxes
    track = support.objects[18]
    assert track.last_seen_ms == 10000 and track.box_1000 == live.box_1000
    assert not support.historical_reports(tracker, [historic], wall_ms=9530, stream_ms=4530, clock_epoch=epoch)
    assert not support.historical_reports(tracker, [_camera_vehicle(19, 850)], wall_ms=9600, stream_ms=4600, clock_epoch=epoch)
    (older,) = support.historical_reports(tracker, [historic], wall_ms=7900, stream_ms=2900, clock_epoch=epoch)
    assert older["clockWall"] == 7900 and older["clockStream"] == 2900
    assert not support.historical_reports(tracker, [historic], wall_ms=7900, stream_ms=2900, clock_epoch=epoch)
    assert not support.historical_reports(tracker, [historic], wall_ms=9600, stream_ms=4600, clock_epoch=object())

    # A camera still qualifying the same ID survives missing scene frames.
    assert support.object_reports(tracker, [], wall_ms=10400, stream_ms=5400, clock_epoch=epoch) == []
    (moving,) = support.object_reports(tracker, [live], wall_ms=10467, stream_ms=5467, clock_epoch=epoch)
    assert moving["edgeType"] == "moving" and moving["descriptors"][0]["trackerID"] == 18
    support.object_classes[1] = frozenset()
    (leave,) = support.object_reports(tracker, [], wall_ms=10800, stream_ms=5800, clock_epoch=epoch)
    assert leave["edgeType"] == "leave"
    support.object_classes[1] = frozenset({"vehicle"})
    support.object_reports(tracker, [live], wall_ms=11000, stream_ms=6000, clock_epoch=epoch)
    assert not support.historical_reports(tracker, [historic], wall_ms=10700, stream_ms=5700, clock_epoch=epoch)


def test_delegated_camera_rules_bypass_keystone_box_filter(monkeypatch):
    from dataclasses import replace

    from keystone.aiport_detector import SmartZone

    tracker = SmartDetectTracker(CAMERA, SnapshotRingBuffer(), zones=[
        SmartZone(7, [(0, 0), (100, 0), (100, 100)], object_types={"vehicle"}, sensitivity=50),
    ])
    monkeypatch.setattr(tracker, "_matching_zones", Mock(side_effect=AssertionError("Keystone filter called")))
    support = OnvifCameraSupport(enabled=True, object_rules_active=True)
    # A qualified camera frame can arrive before its class notification or
    # lie just outside the recorder's polygon due to camera-side hysteresis.
    support.object_classes[7] = frozenset()
    detected = replace(_camera_vehicle(18, 800), confidence=0.35)
    (enter,) = support.object_reports(tracker, [detected], wall_ms=10000, stream_ms=5000)
    descriptor = enter["descriptors"][0]
    assert descriptor["trackerID"] == 18
    assert descriptor["confidenceLevel"] == 35 and descriptor["zones"] == [7]


async def test_late_camera_metadata_is_delivered_in_existing_protect_event(tmp_path, monkeypatch):
    from dataclasses import replace

    from keystone import onvif_metadata

    cfg = Config(state_dir=tmp_path)
    enable_camera_analytics(cfg, monkeypatch)
    cfg.aiport.substream_discovery = False
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
    svc._clock_offset_ms = 0
    wall = 1767225600400
    capture = wall - 100
    relay = svc._create_camera_relay(PairedCameraState(device_id=CAMERA, stream_url=URL))
    relay.last_video_wall_clock_ms, relay.last_video_stream_clock_ms = wall, 15000
    relay.start = Mock()

    async def frames(uri, ffmpeg_path):
        cam = svc._cameras[CAMERA]
        cam.onvif.object_rules_active = True
        cam.onvif.object_classes[1] = frozenset({"vehicle"})
        yield [(capture * 1000, [_camera_vehicle(18, 800)])]
        yield [((capture - 6470) * 1000, [replace(_camera_vehicle(18, 850), confidence=0.35)])]
        await asyncio.Event().wait()

    monkeypatch.setattr(onvif_metadata, "metadata_frames", frames)
    monkeypatch.setattr(svc, "_create_camera_relay", lambda cam: relay)
    monkeypatch.setattr(svc, "_start_motion_listener", Mock())
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())
    monkeypatch.setattr(svc, "_send_msg", AsyncMock(return_value=True))
    messages = []
    received = asyncio.Event()

    async def emit(cam, payload):
        messages.append(payload)
        if len(messages) == 2:
            received.set()

    monkeypatch.setattr(svc, "_emit_smart_event", emit)
    await svc._handle_onvif_stream_control({"deviceID": CAMERA, "streamUrl": URL})
    cam = svc._cameras[CAMERA]
    try:
        await asyncio.wait_for(received.wait(), timeout=2)
        enter, historical = messages
        assert [enter["edgeType"], historical["edgeType"]] == ["enter", "moving"]
        assert historical["clockWall"] == enter["clockWall"] - 6470
        assert historical["clockStream"] == enter["clockStream"] - 6470
        assert historical["descriptors"][0]["trackerID"] == enter["descriptors"][0]["trackerID"] == 18
        assert historical["descriptors"][0]["timestamp"] == enter["descriptors"][0]["timestamp"] - 6470
        assert historical["descriptors"][0]["confidenceLevel"] == 35
    finally:
        cam.analyzer_task.cancel()
        await asyncio.gather(cam.analyzer_task, return_exceptions=True)
