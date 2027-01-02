"""Native UniFi Protect Face Recognition (AI Key supportFaceRecognition + AI Port "face")."""

from __future__ import annotations

import io
import json
import ssl
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import (
    BackgroundFixture,
    Detection,
    ForegroundLevel,
    MotionGate,
    SmartDetectTracker,
    SmartZone,
    SnapshotRingBuffer,
    YoloxDetector,
)
from keystone.config import CameraContextConfig, Config, FacesConfig, load_config
from keystone.control import ControlService, DeviceStateStore
from keystone.face import (
    ARCFACE_TEMPLATE,
    DetectedFace,
    FaceDetection,
    FaceEventResult,
    FaceMatch,
    FaceRecognizer,
    crop_square_face_jpeg,
    estimate_face_pose,
)
from keystone.native_face import (
    FACE_TRACKER_ID_BASE,
    build_face_inference_payload,
    build_face_track_attributes,
    deduplicate_event_faces,
    link_person_tracker,
)
from keystone.worker import WorkerService, _QueuedJob

FRAME_W, FRAME_H = 640, 480


def _jpeg(w: int = FRAME_W, h: int = FRAME_H, colour: tuple[int, int, int] = (90, 120, 150)) -> bytes:
    img = Image.new("RGB", (w, h), colour)
    for x in range(0, w, 16):  # some texture so JPEG/crops are non-trivial
        img.paste((x % 255, 40, 200), (x, 0, x + 4, h))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _unit(seed: int, base: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512)
    if base is not None:
        v = base + noise * v / np.linalg.norm(v)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _face(
    bbox: tuple[float, float, float, float],
    embedding: np.ndarray,
    *,
    ts: int | None = 1_000,
    image: bytes | None = None,
    score: float = 0.9,
    sharpness: float = 150.0,
) -> DetectedFace:
    x1, y1, x2, y2 = bbox
    side = x2 - x1
    kps = ARCFACE_TEMPLATE / 112.0 * side + np.array([x1, y1])
    det = FaceDetection(
        bbox=bbox,
        score=score,
        landmarks=kps,
        image_size=(FRAME_W, FRAME_H),
        embedding=embedding,
        sharpness=sharpness,
        yaw=0.0,
        quality_ok=True,
    )
    return DetectedFace(det, image if image is not None else _jpeg(), ts)


# ------------------------------------------------------------------------------ schema


def _assert_int(v: Any) -> None:
    assert isinstance(v, int) and not isinstance(v, bool), v


def _assert_face_embed(vec: Any) -> None:
    assert isinstance(vec, list) and len(vec) == 512
    assert all(isinstance(x, float) for x in vec)
    assert abs(float(np.linalg.norm(np.asarray(vec))) - 1.0) < 1e-4


def validate_face_inference_schema(p: dict[str, Any]) -> None:
    """Strict mirror of Protect 7.4.112 ``faceInferenceSchema`` + ``saveFaceRecognition`` needs."""
    required = {
        "cameraId", "eventId", "eventTracks", "faceAttrs", "faceSnapshots",
        "inferMs", "preProcessMs", "status", "timeElapsedMs",
    }
    assert required <= set(p)
    assert isinstance(p["cameraId"], str) and p["cameraId"]
    assert isinstance(p["eventId"], str) and p["eventId"]
    assert p["status"] == "ok"
    for k in ("inferMs", "preProcessMs", "timeElapsedMs"):
        _assert_int(p[k])
    assert isinstance(p["eventTracks"], list) and p["eventTracks"]
    for track in p["eventTracks"]:
        _assert_int(track["timestamp"])
        for d in track["descriptors"]:
            assert d["objectType"] == "face"
            assert d["attributes"]["faceMask"]["val"] == "face"
            _assert_int(d["attributes"]["faceMask"]["confidence"])
            assert d["boxColor"] == "#ffffff"
            _assert_int(d["confidenceLevel"])
            assert len(d["coord"]) == 4 and all(isinstance(c, int) and 0 <= c <= 1000 for c in d["coord"])
            assert d["coord3d"] == [0, 0, 0]
            assert d["lines"] == [] and isinstance(d["zones"], list)
            assert d["name"] == "" and d["tag"] == "" and d["stationary"] is False
            _assert_int(d["trackerID"])
            assert str(d["trackerID"]) in p["faceAttrs"]
    assert isinstance(p["faceAttrs"], dict) and p["faceAttrs"]
    for tid, a in p["faceAttrs"].items():
        assert int(tid) >= FACE_TRACKER_ID_BASE
        _assert_face_embed(a["faceEmbed"])
        assert a["faceMask"]["val"] == "face"
        _assert_int(a["faceMask"]["confidence"])
        assert isinstance(a["matchedName"], str)
        assert a["namesTopK"] == [] and a["topKCandidate"] == []
        assert a["objectType"] == "face"
        if "linkedPersonTrackerID" in a:
            _assert_int(a["linkedPersonTrackerID"])
        assert isinstance(a["blurness"], float) and a["blurness"] > 0
        assert set(a["facePose"]) == {"yaw", "pitch", "roll"}
        _assert_int(a["qualityScore"])
        assert 0 <= a["qualityScore"] <= 100
    for snap in p["faceSnapshots"]:
        _assert_int(snap["trackerID"])
        assert snap["smartDetectSnapshotType"] == "face"
        assert snap["smartDetectSnapshot"] == f"{snap['trackerID']}.jpg"
        _assert_int(snap["clockBestWall"])
        _assert_int(snap["clockBestMonotonic"])
        assert snap["smartDetectHeatmap"] == "" and snap["smartDetectSnapshotName"] == ""
        assert str(snap["trackerID"]) in p["faceAttrs"]


def test_face_inference_payload_matches_protect_schema():
    alice = _unit(1)
    img = _jpeg()
    faces = [
        _face((300, 100, 360, 160), alice, ts=1_000, image=img),
        _face((100, 120, 150, 170), _unit(2), ts=1_000, image=img),
    ]
    person_boxes = [(1_000, 7, [450, 180, 150, 700])]  # contains face 1 (x 469..562)
    tracks = deduplicate_event_faces(faces, person_boxes=person_boxes)
    payload, images = build_face_inference_payload("cam1", "evt1", tracks, infer_ms=120, pre_process_ms=15)
    validate_face_inference_schema(payload)
    assert payload["cameraId"] == "cam1" and payload["eventId"] == "evt1"
    assert payload["timeElapsedMs"] == 135
    tids = sorted(int(t) for t in payload["faceAttrs"])
    assert tids == [FACE_TRACKER_ID_BASE + 1, FACE_TRACKER_ID_BASE + 2]
    linked = {a.get("linkedPersonTrackerID") for a in payload["faceAttrs"].values()}
    assert linked == {7, None}
    # One JPEG per face, multipart field name == str(trackerID); square, <= 320 px.
    assert sorted(n for n, _ in images) == [str(t) for t in tids]
    for _name, jpeg in images:
        with Image.open(io.BytesIO(jpeg)) as im:
            assert im.format == "JPEG" and im.size[0] == im.size[1] <= 320
    json.dumps(payload)  # JSON-serializable


def test_face_track_attributes_match_attribute_schema():
    face = _face((300, 100, 360, 160), _unit(3), score=0.88)
    a = build_face_track_attributes(1005, face, linked_person_tracker_id=1001, zones=[1])
    assert a["trackerId"] == 1005 and a["objectType"] == "face" and a["confidence"] == 88
    assert a["faceMask"] == {"confidence": 88, "val": "face"}
    _assert_face_embed(a["faceEmbed"])
    assert a["linkedPersonTrackerID"] == 1001 and a["zone"] == [1]
    assert isinstance(a["blurness"], float) and set(a["facePose"]) == {"yaw", "pitch", "roll"}
    assert 0 <= a["qualityScore"] <= 100
    assert "linkedPersonTrackerID" not in build_face_track_attributes(1005, face)


# ------------------------------------------------------------------------------ helpers


def test_pose_and_square_crop():
    kps = ARCFACE_TEMPLATE * 2.0 + np.array([100.0, 50.0])
    pose = estimate_face_pose(kps)
    assert abs(pose["yaw"]) < 3 and abs(pose["pitch"]) < 3 and abs(pose["roll"]) < 1
    turned = kps.copy()
    turned[2, 0] += 40  # nose shifted toward the image right
    assert estimate_face_pose(turned)["yaw"] > 20
    tilted = kps.copy()
    tilted[1, 1] += 30  # right eye lower -> positive roll
    assert estimate_face_pose(tilted)["roll"] > 10

    jpeg = crop_square_face_jpeg(_jpeg(), (600, 440, 640, 480), padding=1.7)  # at the corner
    with Image.open(io.BytesIO(jpeg)) as im:
        assert im.size[0] == im.size[1] == 68  # clamped inside the frame, not squashed
    big = crop_square_face_jpeg(_jpeg(1920, 1080), (800, 300, 1100, 600), padding=1.7)
    with Image.open(io.BytesIO(big)) as im:
        assert im.size == (320, 320)


def test_link_person_tracker_containment_and_ambiguity():
    face = (480, 220, 60, 60)
    boxes = [
        (1_000, 1, [450, 180, 150, 700]),  # contains face
        (1_000, 2, [0, 0, 200, 500]),  # elsewhere
        (5_000, 3, [450, 180, 150, 700]),  # too far in time
    ]
    assert link_person_tracker(face, 1_100, boxes) == 1
    assert link_person_tracker(face, 1_100, boxes[1:2]) is None
    # Two identical overlapping person boxes -> ambiguous -> omitted
    assert link_person_tracker(face, 1_000, [(1_000, 1, [450, 180, 150, 700]), (1_000, 4, [450, 180, 150, 700])]) is None
    # Nearest timestamp per tracker wins
    moving = [(900, 5, [0, 0, 100, 100]), (1_050, 5, [450, 180, 150, 700])]
    assert link_person_tracker(face, 1_000, moving) == 5


def test_dedup_collapses_same_person_keeps_sharpest():
    alice = _unit(10)
    frames = [_jpeg(colour=(i * 40, 50, 50)) for i in range(3)]
    faces = [
        _face((300, 100, 360, 160), _unit(11, alice, 0.6), ts=1_000, image=frames[0], sharpness=30),
        _face((310, 105, 370, 165), _unit(12, alice, 0.6), ts=1_500, image=frames[1], sharpness=200),
        _face((320, 110, 380, 170), _unit(13, alice, 0.6), ts=2_000, image=frames[2], sharpness=60),
        _face((100, 100, 150, 150), _unit(99), ts=1_500, image=frames[1]),  # a different person
    ]
    person_boxes = [(1_500, 42, [470, 150, 150, 700]), (1_500, 43, [140, 180, 120, 700])]
    tracks = deduplicate_event_faces(faces, person_boxes=person_boxes)
    assert len(tracks) == 2
    a = next(t for t in tracks if len(t.observations) == 3)
    assert a.best.frame_ts == 1_500 and a.best.detection.sharpness == 200
    assert a.linked_person_tracker_id == 42
    other = next(t for t in tracks if t is not a)
    assert other.linked_person_tracker_id == 43
    assert {t.tracker_id for t in tracks} == {FACE_TRACKER_ID_BASE + 1, FACE_TRACKER_ID_BASE + 2}
    payload, images = build_face_inference_payload("c", "e", tracks)
    assert len(images) == 2 and len(payload["faceSnapshots"]) == 2
    assert [t["timestamp"] for t in payload["eventTracks"]] == [1_000, 1_500, 2_000]
    np.testing.assert_allclose(
        payload["faceAttrs"][str(a.tracker_id)]["faceEmbed"], a.best.embedding, atol=1e-5
    )


# ------------------------------------------------------------------------------ recognizer


class _FakeAnalyzer:
    model_id = "fake"

    def __init__(self, embedding: np.ndarray) -> None:
        self.embedding = embedding
        self.prepared = 0
        self.regions: list[Any] = []

    @property
    def ready(self) -> bool:
        return self.prepared > 0

    def prepare_sync(self) -> None:
        self.prepared += 1

    def detect(self, img, *, regions=None, full_frame=True, rotations=()):
        self.regions.append(list(regions or []))
        kps = ARCFACE_TEMPLATE + np.array([200.0, 100.0])
        return [
            FaceDetection((200, 100, 312, 212), 0.92, kps, img.size, yaw=0.0),
            FaceDetection((10, 10, 30, 30), 0.92, kps / 6, img.size, yaw=0.0),  # tiny -> rejected
        ]

    def embed_detections(self, img, dets, *, quality_only=True):
        for d in dets:
            d.sharpness = 120.0
            d.quality_ok = d.face_px >= 40
            d.reject_reason = "" if d.quality_ok else "small"
            if d.quality_ok:
                d.embedding = self.embedding


def _recognizer(tmp_path: Path) -> tuple[FaceRecognizer, _FakeAnalyzer]:
    cfg = FacesConfig(enabled=True, gallery_dir=str(tmp_path / "faces-missing"), model_dir=str(tmp_path / "m"))
    rec = FaceRecognizer(cfg)
    fake = _FakeAnalyzer(_unit(5))
    rec.analyzer = fake  # type: ignore[assignment]
    rec.gallery.analyzer = fake  # type: ignore[assignment]
    return rec, fake


async def test_recognizer_works_with_empty_gallery(tmp_path):
    rec, fake = _recognizer(tmp_path)
    assert not Path(rec.config.gallery_dir).exists()
    await rec.prepare()
    assert rec.ready and fake.prepared == 1 and rec.gallery.people == {}
    img = _jpeg()
    faces = rec.detect_faces_in_frame(img, [(0.1, 0.1, 0.6, 0.9)])
    assert len(faces) == 1 and faces[0].match is None and faces[0].embedding is not None
    assert faces[0].image is img and fake.regions[-1] == [(0.1, 0.1, 0.6, 0.9)]
    assert rec.detect_and_embed_frame == rec.detect_faces_in_frame
    result = rec.analyze_frames_sync([(1_000, img, []), (1_500, img, [])])
    assert result.quality_faces == 2 and result.unknown_quality_faces == 2 and not result.matches
    assert [f.frame_ts for f in result.faces] == [1_000, 1_500]
    assert result.rejected_reasons == {"small": 2}


# ------------------------------------------------------------------------------ AI Key


def _control(tmp_path: Path, *, enabled: bool, native: bool) -> ControlService:
    cfg = Config(state_dir=tmp_path)
    cfg.faces.enabled = enabled
    cfg.faces.native_protect = native
    cfg.resolve_defaults()

    async def handler(envelope):
        return {}

    return ControlService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        client_ssl_context=ssl.create_default_context(),
        expected_fingerprint="00",
        job_handler=handler,
        queue_status=dict,
    )


@pytest.mark.parametrize(
    ("enabled", "native", "expected"),
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_get_info_support_face_recognition(tmp_path, enabled, native, expected):
    info = _control(tmp_path, enabled=enabled, native=native).get_info()
    assert info["featureFlags"]["supportFaceRecognition"] == {"enabled": expected, "version": "v1"}


def test_native_protect_config_env(monkeypatch):
    assert FacesConfig().native_protect is True
    monkeypatch.setenv("KEYSTONE_FACES_NATIVE_PROTECT", "false")
    assert load_config().faces.native_protect is False


class _ScriptedRecognizer:
    """Returns pre-built faces bound to the actual frame bytes the worker scanned."""

    def __init__(self, cfg: FacesConfig) -> None:
        self.config = cfg
        self.ready = True
        self.last_error = None
        self.gallery = type("G", (), {"redact_names": staticmethod(lambda t: t)})()
        self.calls = 0

    async def analyze_frames(self, frames, *, rotations=()):
        self.calls += 1
        result = FaceEventResult(frames_scanned=len(frames))
        alice = _unit(21)
        for i, (ts, data, _regions) in enumerate(frames[:2]):
            face = _face((300, 100, 360, 160), _unit(30 + i, alice, 0.5), ts=ts, image=data, sharpness=100 + 50 * i)
            result.faces.append(face)
            result.quality_faces += 1
            result.unknown_quality_faces += 1
        return result


class _NoVision:
    enabled = False


class _Vocab:
    def map_event_tags(self, **_: Any) -> list[dict]:
        return []


class _Notifier:
    async def notify(self, **_: Any) -> None:
        return None


class _Embedder:
    async def embed_image_crops(self, image_bytes, regions):
        return [[1.0] + [0.0] * 767 for _ in regions]

    async def embed_text(self, text):
        return [1.0] + [0.0] * 767


class _Store:
    mac = "02AABBCCDDEE"


def _roi(tracker: int, ts: int, coord: list[float], kind: str) -> dict:
    """Protect personMeta / thumbnailMeta item shape."""
    return {"ts": ts, "roi": {"trackerId": tracker, "coord": coord, "objectType": kind, "confidence": 90}}


async def _run_keyframes(tmp_path: Path, body_extra: dict[str, Any], *, native: bool = True):
    received: list[Any] = []

    async def handler(request: web.Request) -> web.Response:
        form = await request.post()
        parts = {}
        for name, value in form.items():
            parts[name] = value.file.read() if hasattr(value, "file") else value
        received.append((dict(request.headers), parts))
        return web.json_response({})

    app = web.Application(client_max_size=32 * 1024 * 1024)
    app.router.add_post("/internal/aiprocessors/recognize-anything", handler)
    server = TestServer(app)
    await server.start_server()

    config = Config(state_dir=tmp_path / "state")
    config.faces.enabled = True
    config.faces.native_protect = native
    config.embeddings.enabled = True
    config.embeddings.backend = "clip"
    config.cameras = {}
    config.resolve_defaults()
    recognizer = _ScriptedRecognizer(config.faces)
    worker = WorkerService(
        config, _Store(), _NoVision(), _Embedder(), _Vocab(), _Notifier(),  # type: ignore[arg-type]
        client_ssl_context=None, media_fingerprint="", faces=recognizer,  # type: ignore[arg-type]
    )

    async def fake_fetch(url):
        return b"mp4"

    async def fake_extract(mp4, offset):
        return _jpeg(colour=(int(offset * 50) % 255, 80, 80))

    worker._fetch_bytes = fake_fetch  # type: ignore[method-assign]
    worker._extract_frame = fake_extract  # type: ignore[method-assign]
    worker._session = aiohttp.ClientSession()
    start = 1_796_230_000_000
    body = {
        "camera": "cam-g4",
        "event": "evt-42",
        "start": start,
        "end": start + 3000,
        "keyMoments": [start + 500],
        "reqUrl": "/internal/aiprocessors/video/export?camera=x&start=1&end=2&format=ubv",
        "personMeta": [_roi(12345, start + 500, [450, 180, 150, 700], "person")],
        **body_extra,
    }
    try:
        job = _QueuedJob(2, 0, "recognizeKeyFrames", body, str(server.make_url("/internal/aiprocessors/recognize-anything")), 0.0, 1e12)
        await worker._run_recognize_keyframes(job)
    finally:
        await worker._session.close()
        await server.close()
    return received


async def test_recognize_keyframes_uploads_ram_face_and_jpegs_together(tmp_path):
    received = await _run_keyframes(tmp_path, {"ramType": "videoWithRecognition"})
    assert len(received) == 1
    _headers, parts = received[0]
    ram = json.loads(parts["ram"])
    face = json.loads(parts["face"])
    validate_face_inference_schema(face)
    assert ram["eventId"] == face["eventId"] == "evt-42"
    assert face["cameraId"] == "cam-g4"
    # Same person across two frames -> one face track, linked to Protect's person tracker.
    assert list(face["faceAttrs"]) == [str(FACE_TRACKER_ID_BASE + 1)]
    attrs = face["faceAttrs"][str(FACE_TRACKER_ID_BASE + 1)]
    assert attrs["linkedPersonTrackerID"] == 12345
    # ram searchSnapshots tracker IDs never collide with face tracker IDs
    ram_tids = {
        s["trackerID"] for km in ram["keyMomentsTags"] for s in km.get("searchSnapshots", [])
    }
    assert ram_tids == {12345}
    assert not ram_tids & {int(t) for t in face["faceAttrs"]}
    face_jpeg = parts[str(FACE_TRACKER_ID_BASE + 1)]
    with Image.open(io.BytesIO(face_jpeg)) as im:
        assert im.format == "JPEG" and im.size[0] == im.size[1]
    assert "12345" in parts  # the regular person snapshot is still uploaded


async def test_recognize_keyframes_without_native_faces_keeps_legacy_upload(tmp_path):
    received = await _run_keyframes(tmp_path, {}, native=False)
    _headers, parts = received[0]
    assert "face" not in parts and str(FACE_TRACKER_ID_BASE + 1) not in parts
    assert "ram" in parts


# ------------------------------------------------------------------------------ AI Port


class _FakeDetector:
    async def detect(self, frame, *, confidence_threshold: float | None = None):
        return []


class _FakeFaceRecognizer:
    def __init__(self, faces: list[DetectedFace] | None = None) -> None:
        self.ready = True
        self.faces = faces or []
        self.calls: list[Any] = []

    def detect_faces_in_frame(self, frame, regions, *, rotations=()):
        self.calls.append((frame, list(regions)))
        return list(self.faces)


def _aiport(tmp_path: Path, *, recognizer: Any = None, native: bool = True) -> AiPortService:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.faces.enabled = True
    cfg.faces.native_protect = native
    cfg.resolve_defaults()
    return AiPortService(
        cfg, expected_fingerprint="0" * 64, detector=_FakeDetector(), face_recognizer=recognizer,  # type: ignore[arg-type]
    )


def _assert_live_face(payload, snapshots, expected: DetectedFace) -> str:
    person, face = payload["descriptors"]
    person_tid, face_tid = person["trackerID"], face["trackerID"]
    attrs = payload["trackerIDAttrMap"]
    assert attrs is not None
    assert set(attrs) == {str(person_tid), str(face_tid)}
    assert attrs[str(person_tid)] == {
        "objectType": "person",
        "confidence": person["confidenceLevel"],
        "zone": person["zones"],
        "trackerId": person_tid,
        "associatedFaceTrackerID": face_tid,
    }
    face_attr = attrs[str(face_tid)]
    assert face_attr["objectType"] == "face" and face_attr["trackerId"] == face_tid
    assert face_attr["linkedPersonTrackerID"] == person_tid
    _assert_face_embed(face_attr["faceEmbed"])
    np.testing.assert_allclose(face_attr["faceEmbed"], expected.embedding, atol=1e-5)

    (snapshot,) = payload["smartDetectSnapshots"]
    filename = snapshot["smartDetectSnapshot"]
    assert filename == f"smartdetectsnap_face_{payload['deviceID']}_{face_tid}_{face['firstShownTimeMs']}.jpg"
    assert snapshot["trackerID"] == face_tid and snapshot["smartDetectSnapshotType"] == "face"
    assert snapshot["clockBestWall"] == payload["clockWall"]
    assert snapshot["clockBestMonotonic"] == payload["clockStream"]
    assert snapshot["boundingBox"] == list(expected.box_1000())
    assert snapshot["smartDetectHeatmap"] == ""
    crop = snapshots.get(filename)
    assert crop is not None
    with Image.open(io.BytesIO(crop)) as im:
        assert im.format == "JPEG" and im.width == im.height
        assert im.size == (snapshot["smartDetectSnapshotWidth"], snapshot["smartDetectSnapshotHeight"])
    assert crop == expected.crop_jpeg()
    return filename


def test_aiport_features_advertise_face_only_when_enabled(tmp_path):
    assert "face" in _aiport(tmp_path / "a", recognizer=_FakeFaceRecognizer())._features_payload()["smartDetect"]
    assert "face" not in _aiport(tmp_path / "b", recognizer=None)._features_payload()["smartDetect"]
    assert "face" not in _aiport(tmp_path / "c", recognizer=_FakeFaceRecognizer(), native=False)._features_payload()["smartDetect"]


async def test_aiport_face_db_request_and_smart_detect_settings(tmp_path, caplog):
    svc = _aiport(tmp_path, recognizer=_FakeFaceRecognizer())
    caplog.set_level("DEBUG", logger="keystone.aiport")
    assert await svc._dispatch_rpc("UpdateFaceDBRequest", {"faces": []}) == {"status": "ok"}
    assert "unhandled" not in caplog.text

    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    assert cam.enabled_types == {"person", "vehicle", "animal"}
    svc._cameras["CAM1"] = cam
    svc._ensure_analyzer = lambda c: None  # type: ignore[method-assign]
    await svc._dispatch_rpc("ChangeSmartDetectSettings", {"deviceID": "CAM1", "objectTypes": ["person", "face", "bogus"]})
    assert cam.enabled_types == {"person", "face"}

    off = _aiport(tmp_path / "off", recognizer=None)
    cam2 = PairedCameraState(device_id="CAM2", stream_url="rtsp://127.0.0.1/s2")
    off._cameras["CAM2"] = cam2
    off._handle_smart_detect_settings({"deviceID": "CAM2", "objectTypes": ["person", "face"]})
    assert cam2.enabled_types == {"person"}


def test_aiport_publishes_moved_face_with_unchanged_person_box():
    frame = _jpeg()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    first = _face((300, 100, 350, 150), _unit(50), ts=None, image=frame)
    moved = _face((305, 100, 355, 150), _unit(50), ts=None, image=frame)
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())

    (enter,) = tracker.update([person], frame, wall_ms=1000, stream_ms=0, faces=[first])
    (moving,) = tracker.update([person], frame, wall_ms=1167, stream_ms=167, faces=[moved])
    assert moving["edgeType"] == "moving"
    _, face = moving["descriptors"]
    assert face["trackerID"] == enter["descriptors"][1]["trackerID"]
    assert face["coord"] == list(moved.box_1000())
    assert tracker.update([person], frame, wall_ms=1333, stream_ms=333) == []


async def test_aiport_publishes_first_face_during_moving(tmp_path, monkeypatch, caplog):
    svc = _aiport(tmp_path)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    tracker = SmartDetectTracker(device_id=cam.device_id, snapshots=svc.snapshots, allowed_types=cam.enabled_types)
    frame = _jpeg()
    person = Detection("person", 0.95, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    moved = Detection("person", 0.88, (460, 180, 150, 700), (0.46, 0.18, 0.61, 0.88))
    face = _face((305, 100, 355, 150), _unit(50), ts=1600, image=frame)
    sent = []

    async def send(message_type, payload):
        sent.append((message_type, payload))
        return True

    monkeypatch.setattr(svc, "_send_msg", send)
    caplog.set_level("INFO", logger="keystone.aiport")
    (enter,) = tracker.update([person], frame, wall_ms=1000, stream_ms=0)
    assert enter["edgeType"] == "enter"
    assert enter["trackerIDAttrMap"] is None and enter["smartDetectSnapshots"] is None
    await svc._emit_smart_event(cam, enter)
    activity = list(svc.recent_activity)
    assert len(activity) == 1

    (moving,) = tracker.update([moved], frame, wall_ms=1600, stream_ms=600, faces=[face])
    assert moving["edgeType"] == "moving"
    _assert_live_face(moving, tracker.snapshots, face)
    assert moving["smartDetectSnapshotFullFoV"] == ""
    assert "smartDetectSnapshotFullFoVWidth" not in moving and "smartDetectSnapshotFullFoVHeight" not in moving
    await svc._emit_smart_event(cam, moving)

    (later,) = tracker.update([moved], frame, wall_ms=2200, stream_ms=1200)
    assert later["edgeType"] == "moving"
    assert later["trackerIDAttrMap"] is None and later["smartDetectSnapshots"] is None
    await svc._emit_smart_event(cam, later)
    assert sent == [("EventSmartDetect", payload) for payload in (enter, moving, later)]
    assert caplog.text.count("AI Port EventSmartDetect moving") == 1
    assert "AI Port EventSmartDetect moving cam=CAM1 objects=['face', 'person'] snaps=1" in caplog.text
    assert list(svc.recent_activity) == activity


async def test_aiport_emits_face_track_with_embedding_and_crop(tmp_path):
    frame = _jpeg()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    # Face box inside the person's head area (pixels in a 640x480 frame)
    upgraded_frame = _jpeg(colour=(30, 170, 55))
    good = _face((300, 100, 350, 150), _unit(50), ts=None, image=upgraded_frame, score=0.9, sharpness=150)
    weak = _face((300, 100, 350, 150), _unit(51, _unit(50), 0.3), ts=None, image=frame, score=0.7, sharpness=30)
    rec = _FakeFaceRecognizer([weak])
    svc = _aiport(tmp_path, recognizer=rec)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(device_id="CAM1", snapshots=svc.snapshots, allowed_types=set(cam.enabled_types))
    svc.snapshots = cam.tracker.snapshots
    tracker = cam.tracker

    # No person -> no scan; person -> scan with head-and-shoulders region
    assert await svc._maybe_scan_faces(cam, [], frame, 100.0) is None
    faces = await svc._maybe_scan_faces(cam, [person], frame, 100.0)
    assert faces == [weak] and len(rec.calls) == 1
    (x1, y1, x2, y2), = rec.calls[0][1]
    assert x1 < 0.45 and x2 > 0.60 and y1 < 0.18 and y2 < 0.88
    # Rate limited within 1.5 s
    assert await svc._maybe_scan_faces(cam, [person], frame, 101.0) is None

    ev = tracker.update([person], frame, wall_ms=1_000, stream_ms=10, faces=faces)
    assert [e["edgeType"] for e in ev] == ["enter"]
    enter_types = [d["objectType"] for d in ev[0]["descriptors"]]
    assert enter_types == ["person", "face"]
    person_tid = ev[0]["descriptors"][0]["trackerID"]
    face_desc = ev[0]["descriptors"][1]
    face_tid = face_desc["trackerID"]
    assert face_tid != person_tid
    assert face_desc["attributes"]["faceMask"]["val"] == "face"
    assert face_desc["coord"] == list(good.box_1000())
    live_filename = _assert_live_face(ev[0], svc.snapshots, weak)
    live_crop = svc.snapshots.get(live_filename)

    # A sharper frame of the same face upgrades the track (same face tracker ID)
    rec.faces = [good]
    faces2 = await svc._maybe_scan_faces(cam, [person], upgraded_frame, 102.0)
    (moving,) = tracker.update([person], upgraded_frame, wall_ms=1_600, stream_ms=610, faces=faces2)
    assert moving["edgeType"] == "moving"
    assert moving["smartDetectSnapshots"] is None and moving["trackerIDAttrMap"] is None
    assert svc.snapshots.get(live_filename) == live_crop
    assert tracker._tracks[person_tid].face is good
    assert tracker._tracks[person_tid].face_tracker_id == face_tid
    # Sharp frontal face captured -> stop re-scanning this person
    assert good.quality_score >= tracker.face_good_quality
    assert await svc._maybe_scan_faces(cam, [person], frame, 110.0) is None

    leave = tracker.update([], frame, wall_ms=6_000, stream_ms=5_000)
    assert [e["edgeType"] for e in leave] == ["leave"]
    payload = leave[0]
    snaps = {s["trackerID"]: s for s in payload["smartDetectSnapshots"]}
    face_snap = snaps[face_tid]
    assert face_snap["smartDetectSnapshotType"] == "face"
    assert face_snap["clockBestWall"] == 1_600
    assert face_snap["boundingBox"] == list(good.box_1000())
    assert face_snap["smartDetectSnapshot"] == live_filename
    crop = svc.snapshots.get(face_snap["smartDetectSnapshot"])
    assert crop is not None
    assert crop == good.crop_jpeg() and crop != live_crop
    with Image.open(io.BytesIO(crop)) as im:
        assert im.size[0] == im.size[1]
    attrs = payload["trackerIDAttrMap"]
    face_attr = attrs[str(face_tid)]
    assert face_attr["objectType"] == "face" and face_attr["trackerId"] == face_tid
    _assert_face_embed(face_attr["faceEmbed"])
    np.testing.assert_allclose(face_attr["faceEmbed"], good.embedding, atol=1e-5)
    assert face_attr["linkedPersonTrackerID"] == person_tid
    assert face_attr["faceMask"] == {"confidence": 90, "val": "face"}
    assert attrs[str(person_tid)]["associatedFaceTrackerID"] == face_tid
    assert {d["objectType"] for d in payload["descriptors"]} == {"person", "face"}


def test_aiport_face_support_preserves_person_only_event():
    frame = _jpeg()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    normal = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer(), allowed_types={"person"})
    face_enabled = SmartDetectTracker(
        device_id="CAM", snapshots=SnapshotRingBuffer(), allowed_types={"person", "face"},
    )
    for detections, wall_ms, edge in [([person], 1000, "enter"), ([person], 1600, "moving"), ([], 6000, "leave")]:
        (actual,) = face_enabled.update(detections, frame, wall_ms=wall_ms, stream_ms=wall_ms - 1000, faces=[])
        assert [actual] == normal.update(detections, frame, wall_ms=wall_ms, stream_ms=wall_ms - 1000)
        assert actual["edgeType"] == edge
        if edge != "leave":
            assert actual["trackerIDAttrMap"] is None and actual["smartDetectSnapshots"] is None


def test_aiport_face_snapshots_from_cameras_sharing_a_cache_do_not_collide():
    shared = SnapshotRingBuffer()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    published = {}
    for device_id, colour in (("CAM1", (90, 120, 150)), ("CAM2", (30, 170, 55))):
        frame = _jpeg(colour=colour)
        face = _face((300, 100, 350, 150), _unit(50), ts=1000, image=frame)
        tracker = SmartDetectTracker(device_id=device_id, snapshots=shared, allowed_types={"person", "face"})
        (enter,) = tracker.update([person], frame, wall_ms=1000, stream_ms=0, faces=[face])
        (snapshot,) = enter["smartDetectSnapshots"]
        published[device_id] = (snapshot["trackerID"], snapshot["smartDetectSnapshot"], face.crop_jpeg())

    (tid1, name1, crop1), (tid2, name2, crop2) = published.values()
    assert tid1 == tid2 and name1 != name2  # both cameras number tracks from the same start
    assert shared.get(name1) == crop1 and shared.get(name2) == crop2 and crop1 != crop2


async def test_aiport_face_scan_requires_face_type_enabled(tmp_path):
    rec = _FakeFaceRecognizer()
    svc = _aiport(tmp_path, recognizer=rec)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x")  # default: no "face"
    cam.tracker = SmartDetectTracker(device_id="CAM1", snapshots=SnapshotRingBuffer())
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    assert await svc._maybe_scan_faces(cam, [person], _jpeg(), 100.0) is None
    assert rec.calls == []
    # Person events without faces are unchanged
    ev = cam.tracker.update([person], _jpeg(), wall_ms=1_000, stream_ms=0)
    assert [d["objectType"] for d in ev[0]["descriptors"]] == ["person"]


async def test_aiport_face_scan_cadence_resists_arrival_jitter(tmp_path):
    rec = _FakeFaceRecognizer([])
    svc = _aiport(tmp_path, recognizer=rec)
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    frame = _jpeg()

    # At 2 fps (stride=3), early arrival jitter (~40-60 ms) still scans every 3rd frame (1.5 s),
    # rather than slipping to every 4th frame (~2.0 s).
    svc.config.aiport.detect_fps = 2.0
    cam_2fps = PairedCameraState(device_id="CAM_2FPS", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam_2fps.tracker = SmartDetectTracker(
        device_id="CAM_2FPS", snapshots=SnapshotRingBuffer(), allowed_types=set(cam_2fps.enabled_types)
    )
    scanned_2fps = []
    for idx, ts in enumerate((100.02, 100.51, 101.03, 101.46, 101.98, 102.49, 102.93), start=1):
        cam_2fps.frames_analyzed = idx
        if await svc._maybe_scan_faces(cam_2fps, [person], frame, ts) is not None:
            scanned_2fps.append(idx)
    assert scanned_2fps == [1, 4, 7]

    # At the default 1 fps (stride=ceil(1.5)=2), cadence stays every 2nd frame (2.0 s), unchanged.
    svc.config.aiport.detect_fps = 1.0
    cam_1fps = PairedCameraState(device_id="CAM_1FPS", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam_1fps.tracker = SmartDetectTracker(
        device_id="CAM_1FPS", snapshots=SnapshotRingBuffer(), allowed_types=set(cam_1fps.enabled_types)
    )
    scanned_1fps = []
    for idx, ts in enumerate((100.02, 101.01, 101.96, 102.99, 103.94), start=1):
        cam_1fps.frames_analyzed = idx
        if await svc._maybe_scan_faces(cam_1fps, [person], frame, ts) is not None:
            scanned_1fps.append(idx)
    assert scanned_1fps == [1, 3, 5]

    # Parked-decoder gap: only 1 frame decoded after 30 s idle -> wall-clock fallback triggers scan.
    cam_1fps.frames_analyzed = 6
    assert await svc._maybe_scan_faces(cam_1fps, [person], frame, 133.94) == []

    # Direct callers that do not advance frames_analyzed still respect the 1.5 s wall-clock interval.
    cam_direct = PairedCameraState(device_id="CAM_DIR", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam_direct.tracker = SmartDetectTracker(
        device_id="CAM_DIR", snapshots=SnapshotRingBuffer(), allowed_types=set(cam_direct.enabled_types)
    )
    assert await svc._maybe_scan_faces(cam_direct, [person], frame, 100.0) == []
    assert await svc._maybe_scan_faces(cam_direct, [person], frame, 101.4) is None
    assert await svc._maybe_scan_faces(cam_direct, [person], frame, 101.5) == []


async def test_aiport_face_scan_rotations_per_camera_and_default_off(tmp_path):
    class _SpyRecognizer:
        ready = True

        def __init__(self) -> None:
            self.calls: list[tuple[int, tuple[int, ...]]] = []

        def detect_faces_in_frame(self, frame, regions, *, rotations=()):
            self.calls.append((len(regions), tuple(rotations)))
            return []

    rec = _SpyRecognizer()
    svc = _aiport(tmp_path, recognizer=rec)
    svc.config.cameras["02:11:22:33:44:AA"] = CameraContextConfig(
        name="Corner MAC", face_scan_rotations=[90]
    )
    svc.config.cameras["6b039e9301c6cf03e415a5a9"] = CameraContextConfig(
        name="Corner Protect ID", face_scan_rotations=[60, 90]
    )
    svc._update_camera_names(
        [{"id": "6b039e9301c6cf03e415a5a9", "mac": "02:11:22:33:44:BB", "name": "Corner"}]
    )

    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    frame = _jpeg()
    for dev_id in ("0211223344CC", "0211223344AA", "0211223344BB"):
        cam = PairedCameraState(device_id=dev_id, stream_url="rtsp://x", enabled_types={"person", "face"})
        cam.tracker = SmartDetectTracker(device_id=dev_id, snapshots=SnapshotRingBuffer(), allowed_types=set(cam.enabled_types))
        await svc._maybe_scan_faces(cam, [person], frame, 100.0)

    # Unconfigured camera gets empty tuple (); MAC-keyed gets (90,); Protect-ID-keyed gets (60, 90).
    assert rec.calls == [(1, ()), (1, (90,)), (1, (60, 90))]


async def test_aiport_face_scan_person_regions_per_camera_and_default_on(tmp_path):
    frame = _jpeg()
    face = _face((300, 100, 350, 150), _unit(61), image=frame)
    rec = _FakeFaceRecognizer([face])
    svc = _aiport(tmp_path, recognizer=rec)
    svc.config.cameras["02:11:22:33:44:AA"] = CameraContextConfig(face_scan_person_regions=False)
    svc.config.cameras["02:11:22:33:44:BB"] = CameraContextConfig(face_scan_person_regions=True)
    for protect_id in ("6b039e9301c6cf03e415a5bb", "6b039e9301c6cf03e415a5dd"):
        svc.config.cameras[protect_id] = CameraContextConfig(face_scan_person_regions=False)
    svc._update_camera_names(
        [
            {"id": "6b039e9301c6cf03e415a5bb", "mac": "02:11:22:33:44:BB", "name": "Dual"},
            {"id": "6b039e9301c6cf03e415a5dd", "mac": "02:11:22:33:44:DD", "name": "ProtectOnly"},
        ]
    )

    people = [
        Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88)),
        Detection("person", 0.8, (100, 180, 150, 700), (0.10, 0.18, 0.25, 0.88)),
    ]
    regions = {}
    for suffix in ("CC", "AA", "BB", "DD"):
        dev_id = f"0211223344{suffix}"
        cam = PairedCameraState(device_id=dev_id, stream_url="rtsp://x", enabled_types={"person", "face"})
        cam.tracker = SmartDetectTracker(
            device_id=dev_id, snapshots=SnapshotRingBuffer(), allowed_types=set(cam.enabled_types)
        )
        # An empty frame is never scanned, with or without the crops.
        assert await svc._maybe_scan_faces(cam, [], frame, 100.0) is None
        assert await svc._maybe_scan_faces(cam, people, frame, 100.0) == [face]
        (call,) = rec.calls
        regions[suffix] = len(call[1])
        rec.calls.clear()
    # The MAC entry wins over the Protect ID entry, and other cameras keep one crop per person.
    assert regions == {"CC": 2, "AA": 0, "BB": 2, "DD": 0}


def test_yolox_detector_confidence_threshold_override_leaves_default_unchanged(tmp_path):
    det = YoloxDetector(model_dir=tmp_path, auto_download=False, confidence_threshold=0.45)

    class _FakeSession:
        def run(self, _out, _inp):
            # Three cells: person 0.40, car (vehicle) 0.75, dog (animal) 0.70.
            arr = np.zeros((1, det._grids.shape[1], 85), dtype=np.float32)
            # Cell 0: COCO 0 (person) -> 0.80 * 0.50 = 0.40
            arr[0, 0, 0:2] = 2.0
            arr[0, 0, 2:4] = 2.5
            arr[0, 0, 4] = 0.80
            arr[0, 0, 5 + 0] = 0.50
            # Cell 1: COCO 2 (car -> vehicle) -> 0.90 * 0.8333 = 0.75
            arr[0, 1, 0:2] = 6.0
            arr[0, 1, 2:4] = 2.5
            arr[0, 1, 4] = 0.90
            arr[0, 1, 5 + 2] = 0.75 / 0.90
            # Cell 2: COCO 16 (dog -> animal) -> 0.80 * 0.875 = 0.70
            arr[0, 2, 0:2] = 10.0
            arr[0, 2, 2:4] = 2.5
            arr[0, 2, 4] = 0.80
            arr[0, 2, 5 + 16] = 0.70 / 0.80
            return [arr]

    det._session = _FakeSession()
    frame = _jpeg(640, 480)
    # Default 0.45 keeps vehicle (0.75) and animal (0.70), drops person (0.40).
    assert sorted(d.object_type for d in det._detect_sync(frame)) == ["animal", "vehicle"]

    # Scalar override 0.35 keeps all three.
    found = det._detect_sync(frame, confidence_threshold=0.35)
    assert sorted(d.object_type for d in found) == ["animal", "person", "vehicle"]
    person_det = next(d for d in found if d.object_type == "person")
    assert abs(person_det.confidence - 0.40) < 1e-5

    # Per-type override: lower person to 0.35, raise vehicle to 0.85, omit animal (falls back to 0.45).
    per_type = {"person": 0.35, "vehicle": 0.85}
    typed = det._detect_sync(frame, confidence_threshold=per_type)
    assert sorted(d.object_type for d in typed) == ["animal", "person"]
    typed_crop = det._detect_crops_sync(
        frame, [(0.0, 0.0, 1.0, 1.0)], confidence_threshold=per_type
    )
    assert sorted(d.object_type for d in typed_crop) == ["animal", "person"]

    # Per-type override covering all 3 types above default drops everything below each class floor.
    strict = {"person": 0.35, "vehicle": 0.85, "animal": 0.85}
    assert [d.object_type for d in det._detect_sync(frame, confidence_threshold=strict)] == ["person"]
    assert det._detect_sync(frame, confidence_threshold={"person": 0.80, "vehicle": 0.85, "animal": 0.85}) == []

    # Empty mapping falls back to default 0.45; detector default itself is unchanged.
    assert sorted(d.object_type for d in det._detect_sync(frame, confidence_threshold={})) == [
        "animal",
        "vehicle",
    ]
    assert det.confidence_threshold == 0.45
    assert sorted(d.object_type for d in det._detect_sync(frame)) == ["animal", "vehicle"]


@pytest.mark.parametrize("override", [{"person": 0.35}, {"vehicle": 0.85}])
def test_yolox_per_type_threshold_includes_exact_float32_cutoff(tmp_path, override):
    det = YoloxDetector(model_dir=tmp_path, auto_download=False, confidence_threshold=0.35)

    class _FakeSession:
        def run(self, _out, _inp):
            arr = np.zeros((1, det._grids.shape[1], 85), dtype=np.float32)
            arr[0, 0, :6] = [2, 2, 2.5, 2.5, 1, 0.35]  # person at the cutoff
            return [arr]

    det._session = _FakeSession()
    frame = _jpeg()
    expected = det._detect_sync(frame)
    assert [d.object_type for d in expected] == ["person"]
    assert det._detect_sync(frame, confidence_threshold=override) == expected


async def test_aiport_per_camera_confidence_threshold_and_mac_protect_precedence(tmp_path):
    class _SpyDetector:
        nms_threshold = 0.45

        def __init__(self) -> None:
            self.calls: list[tuple[str, float | dict[str, float] | None]] = []

        async def detect(
            self,
            image_bytes: bytes,
            *,
            confidence_threshold: float | dict[str, float] | None = None,
        ):
            self.calls.append(("detect", confidence_threshold))
            return []

    frame = _jpeg()
    det = _SpyDetector()
    svc = _aiport(tmp_path, recognizer=_FakeFaceRecognizer([]))
    svc.detector = det  # type: ignore[assignment]
    # Dual-key camera: MAC sets per-type map; Protect ID sets rotations=[90] and scalar 0.40.
    # Each option resolves independently with MAC taking precedence over Protect ID.
    svc.config.cameras["02:11:22:33:44:AA"] = CameraContextConfig(
        confidence_threshold={"person": 0.35, "vehicle": 0.85, "animal": 0.85}
    )
    svc.config.cameras["6b039e9301c6cf03e415a5aa"] = CameraContextConfig(
        face_scan_rotations=[90], confidence_threshold=0.40
    )
    svc.config.cameras["6b039e9301c6cf03e415a5bb"] = CameraContextConfig(confidence_threshold=0.42)
    svc._update_camera_names(
        [
            {"id": "6b039e9301c6cf03e415a5aa", "mac": "02:11:22:33:44:AA", "name": "Dual"},
            {"id": "6b039e9301c6cf03e415a5bb", "mac": "02:11:22:33:44:BB", "name": "ProtectOnly"},
        ]
    )

    assert svc._camera_confidence_threshold("0211223344AA") == {
        "person": 0.35,
        "vehicle": 0.85,
        "animal": 0.85,
    }
    assert svc._camera_face_scan_rotations("0211223344AA") == (90,)
    assert svc._camera_confidence_threshold("0211223344BB") == 0.42
    assert svc._camera_confidence_threshold("0211223344CC") is None

    for dev_id in ("0211223344CC", "0211223344AA", "0211223344BB"):
        cam = PairedCameraState(device_id=dev_id, stream_url="rtsp://x", enabled_types={"person"})
        await svc._detect_objects(cam, frame, 100.0, [])
    assert det.calls == [
        ("detect", None),
        ("detect", {"person": 0.35, "vehicle": 0.85, "animal": 0.85}),
        ("detect", 0.42),
    ]


async def test_aiport_face_scan_interval_until_face_and_dual_key_precedence(tmp_path):
    frame = _jpeg()
    p1 = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    p2 = Detection("person", 0.9, (100, 180, 150, 700), (0.10, 0.18, 0.25, 0.88))
    weak = _face((300, 100, 350, 150), _unit(60), ts=None, image=frame, score=0.7, sharpness=30)
    rec = _FakeFaceRecognizer([])
    svc = _aiport(tmp_path, recognizer=rec)
    svc.config.aiport.detect_fps = 2.0
    # Dual-key camera: MAC sets face_confirms_person=False; Protect ID sets True + fast interval 0.5.
    # Each option resolves independently with MAC taking precedence over Protect ID.
    svc.config.cameras["02:11:22:33:44:AA"] = CameraContextConfig(face_confirms_person=False)
    svc.config.cameras["6b039e9301c6cf03e415a5aa"] = CameraContextConfig(
        face_scan_interval_until_face=0.5, face_confirms_person=True
    )
    svc.config.cameras["02:11:22:33:44:EE"] = CameraContextConfig(face_scan_interval_until_face=0.0)
    svc._update_camera_names(
        [{"id": "6b039e9301c6cf03e415a5aa", "mac": "02:11:22:33:44:AA", "name": "Dual"}]
    )

    assert svc._camera_face_confirms_person("0211223344AA") is False
    assert svc._camera_face_scan_interval_until_face("0211223344AA") == 0.5

    cam_fast = PairedCameraState(device_id="0211223344AA", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam_fast.tracker = SmartDetectTracker(
        device_id="0211223344AA", snapshots=SnapshotRingBuffer(), allowed_types=set(cam_fast.enabled_types)
    )
    cam_def = PairedCameraState(device_id="0211223344CC", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam_def.tracker = SmartDetectTracker(
        device_id="0211223344CC", snapshots=SnapshotRingBuffer(), allowed_types=set(cam_def.enabled_types)
    )

    # Default camera skips frame +1; configured camera scans every frame at 2 fps until a face links.
    cam_def.frames_analyzed = 1
    assert await svc._maybe_scan_faces(cam_def, [p1], frame, 100.0) == []
    cam_def.frames_analyzed = 2
    assert await svc._maybe_scan_faces(cam_def, [p1], frame, 100.5) is None

    cam_fast.frames_analyzed = 1
    assert await svc._maybe_scan_faces(cam_fast, [p1], frame, 100.0) == []
    cam_fast.tracker.update([p1], frame, wall_ms=1_000, stream_ms=0, faces=[])
    rec.faces = [weak]
    cam_fast.frames_analyzed = 2
    faces = await svc._maybe_scan_faces(cam_fast, [p1], frame, 100.46)
    assert faces == [weak]
    cam_fast.tracker.update([p1], frame, wall_ms=1_460, stream_ms=460, faces=faces)

    # Once p1 has a linked face (even below face_good_quality), cadence returns to 1.5 s (3 frames).
    rec.faces = []
    cam_fast.frames_analyzed = 3
    assert await svc._maybe_scan_faces(cam_fast, [p1], frame, 100.96) is None
    cam_fast.frames_analyzed = 4
    assert await svc._maybe_scan_faces(cam_fast, [p1], frame, 101.46) is None
    cam_fast.frames_analyzed = 5
    assert await svc._maybe_scan_faces(cam_fast, [p1], frame, 101.92) == []

    # Second person arrives -> fast 0.5 s cadence resumes immediately on the next frame.
    cam_fast.frames_analyzed = 6
    assert await svc._maybe_scan_faces(cam_fast, [p1, p2], frame, 102.42) == []

    # Value 0 scans every analyzed frame even without time advancing.
    cam_zero = PairedCameraState(device_id="0211223344EE", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam_zero.tracker = SmartDetectTracker(
        device_id="0211223344EE", snapshots=SnapshotRingBuffer(), allowed_types=set(cam_zero.enabled_types)
    )
    cam_zero.frames_analyzed = 1
    assert await svc._maybe_scan_faces(cam_zero, [p1], frame, 100.0) == []
    cam_zero.frames_analyzed = 2
    assert await svc._maybe_scan_faces(cam_zero, [p1], frame, 100.1) == []


def test_smart_detect_tracker_face_confirms_person_guards_static_tracks(caplog):
    import logging

    frame = _jpeg()
    person = Detection("person", 0.55, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    face = _face((300, 100, 350, 150), _unit(70), ts=1_000, image=frame)
    # Measured foreground, so only the option and the face quality decide the cases below.
    foreground = {"box_motion_fn": lambda _b: True, "box_foreground_fn": lambda _b: True}

    # Default (face_confirms_person=False): tentative track below required_hits expires without emitting.
    default_tracker = SmartDetectTracker(
        device_id="CAM1", snapshots=SnapshotRingBuffer(), allowed_types={"person", "face"}, confirm_hits=2
    )
    assert default_tracker.update([person], frame, wall_ms=1_000, stream_ms=0, faces=[face], **foreground) == []
    assert default_tracker.update([], frame, wall_ms=1_500, stream_ms=500) == []

    # Static poster/photo/TV: no local pixel motion -> track is never created or confirmed.
    static_tracker = SmartDetectTracker(
        device_id="CAM_STATIC",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"person", "face"},
        confirm_hits=2,
        face_confirms_person=True,
    )
    assert (
        static_tracker.update(
            [person], frame, wall_ms=1_000, stream_ms=0, box_motion_fn=lambda _b: False, faces=[face]
        )
        == []
    )
    # Lighting flicker with no foreground difference (hits=0) also must not confirm.
    assert (
        static_tracker.update(
            [person],
            frame,
            wall_ms=1_500,
            stream_ms=500,
            box_motion_fn=lambda _b: True,
            box_foreground_fn=lambda _b: False,
            faces=[face],
        )
        == []
    )

    # Non-quality face does not confirm even on an active foreground person track.
    bad_det = FaceDetection(
        bbox=(300, 100, 350, 150),
        score=0.5,
        landmarks=face.detection.landmarks,
        image_size=(FRAME_W, FRAME_H),
        embedding=_unit(71),
        sharpness=5.0,
        yaw=0.9,
        quality_ok=False,
    )
    bad_face = DetectedFace(bad_det, frame, 1_000)
    bad_tracker = SmartDetectTracker(
        device_id="CAM_BAD",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"person", "face"},
        confirm_hits=2,
        face_confirms_person=True,
    )
    assert bad_tracker.update([person], frame, wall_ms=1_000, stream_ms=0, faces=[bad_face], **foreground) == []

    # Missing foreground comparison (box_foreground_fn=None) must not early-confirm.
    no_fg_tracker = SmartDetectTracker(
        device_id="CAM_NO_FG",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"person", "face"},
        confirm_hits=2,
        face_confirms_person=True,
    )
    assert no_fg_tracker.update([person], frame, wall_ms=1_000, stream_ms=0, faces=[face]) == []

    # Active foreground person below required_hits with linked quality face confirms immediately + logs DEBUG.
    opt_tracker = SmartDetectTracker(
        device_id="CAM_OK",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"person", "face"},
        confirm_hits=2,
        face_confirms_person=True,
    )
    with caplog.at_level(logging.DEBUG, logger="keystone.aiport_detector"):
        evs = opt_tracker.update(
            [person],
            frame,
            wall_ms=1_000,
            stream_ms=0,
            faces=[face],
            **foreground,
        )
    assert [e["edgeType"] for e in evs] == ["enter"]
    assert {d["objectType"] for d in evs[0]["descriptors"]} == {"person", "face"}
    assert any(s["smartDetectSnapshotType"] == "face" for s in evs[0]["smartDetectSnapshots"])
    assert any("AI Port face confirmed tentative person track" in rec.message for rec in caplog.records)


async def test_aiport_face_scan_unmatched_arrival_not_skipped_when_existing_has_sharp_face(tmp_path):
    frame = _jpeg()
    p_a = Detection("person", 0.90, (100, 180, 150, 700), (0.10, 0.18, 0.25, 0.88))
    p_b = Detection("person", 0.55, (700, 180, 150, 700), (0.70, 0.18, 0.85, 0.88))
    face_a = _face((80, 100, 140, 160), _unit(80), ts=1_000, image=frame, score=0.95, sharpness=250.0)
    face_b = _face((460, 100, 520, 160), _unit(81), ts=1_500, image=frame, score=0.92, sharpness=200.0)
    assert face_a.quality_score >= 92

    rec = _FakeFaceRecognizer([face_a])
    svc = _aiport(tmp_path, recognizer=rec)
    svc.config.aiport.detect_fps = 2.0
    svc.config.cameras["02:11:22:33:44:AA"] = CameraContextConfig(
        face_scan_interval_until_face=0.5, face_confirms_person=True
    )
    cam = PairedCameraState(device_id="0211223344AA", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(
        device_id=cam.device_id,
        snapshots=svc.snapshots,
        allowed_types=set(cam.enabled_types),
        confirm_hits=2,
        face_confirms_person=True,
    )

    cam.frames_analyzed = 1
    faces_1 = await svc._maybe_scan_faces(cam, [p_a], frame, 100.0)
    assert faces_1 == [face_a]
    (enter,) = cam.tracker.update(
        [p_a], frame, wall_ms=1_000, stream_ms=0, box_foreground_fn=lambda _b: True, faces=faces_1
    )
    assert enter["edgeType"] == "enter"

    # A already has quality >= 92; B arrives for a single frame -> must still scan and include B in payload.
    rec.faces = [face_a, face_b]
    cam.frames_analyzed = 2
    faces_2 = await svc._maybe_scan_faces(cam, [p_a, p_b], frame, 100.5)
    assert faces_2 == [face_a, face_b]
    (moving,) = cam.tracker.update(
        [p_a, p_b], frame, wall_ms=1_500, stream_ms=500, box_foreground_fn=lambda _b: True, faces=faces_2
    )
    assert moving["edgeType"] == "moving"
    b_person = next(
        d for d in moving["descriptors"] if d["objectType"] == "person" and d["coord"] == list(p_b.box_1000)
    )
    b_face = next(
        d for d in moving["descriptors"] if d["objectType"] == "face" and d["coord"] == list(face_b.box_1000())
    )
    attrs = moving["trackerIDAttrMap"]
    assert attrs is not None
    assert attrs[str(b_person["trackerID"])]["associatedFaceTrackerID"] == b_face["trackerID"]
    assert attrs[str(b_face["trackerID"])]["linkedPersonTrackerID"] == b_person["trackerID"]
    np.testing.assert_allclose(attrs[str(b_face["trackerID"])]["faceEmbed"], face_b.embedding, atol=1e-5)
    assert any(s["trackerID"] == b_face["trackerID"] for s in moving["smartDetectSnapshots"])


async def test_aiport_face_scan_fast_path_uses_track_association_and_eligible_detections(tmp_path):
    frame = _jpeg()
    p_a = Detection("person", 0.90, (100, 180, 150, 700), (0.10, 0.18, 0.25, 0.88))
    p_b = Detection("person", 0.55, (700, 180, 150, 700), (0.70, 0.18, 0.85, 0.88))
    face_a = _face((80, 100, 140, 160), _unit(82), ts=1_000, image=frame, score=0.95, sharpness=250.0)
    face_b = _face((460, 100, 520, 160), _unit(83), ts=1_200, image=frame, score=0.92, sharpness=200.0)

    # (a) B replaces A across the frame (person count stays 1) with interval=0 -> fast path still triggers.
    rec = _FakeFaceRecognizer([face_a])
    svc = _aiport(tmp_path / "replace", recognizer=rec)
    svc.config.aiport.detect_fps = 2.0
    svc.config.cameras["02:11:22:33:44:AA"] = CameraContextConfig(
        face_scan_interval_until_face=0.0, face_confirms_person=True
    )
    cam = PairedCameraState(device_id="0211223344AA", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(
        device_id=cam.device_id,
        snapshots=svc.snapshots,
        allowed_types=set(cam.enabled_types),
        confirm_hits=2,
        face_confirms_person=True,
    )
    cam.frames_analyzed = 1
    faces_a = await svc._maybe_scan_faces(cam, [p_a], frame, 100.0)
    cam.tracker.update(
        [p_a], frame, wall_ms=1_000, stream_ms=0, box_foreground_fn=lambda _b: True, faces=faces_a
    )

    assert cam.tracker.has_unfaced_person([p_b], frame) is True
    rec.faces = [face_b]
    cam.frames_analyzed = 2
    faces_b = await svc._maybe_scan_faces(cam, [p_b], frame, 100.2)
    assert faces_b == [face_b]
    (moving,) = cam.tracker.update(
        [p_b], frame, wall_ms=1_200, stream_ms=200, box_foreground_fn=lambda _b: True, faces=faces_b
    )
    assert any(
        d["objectType"] == "face" and d["coord"] == list(face_b.box_1000())
        for d in moving["descriptors"]
    )

    # (b) Excluded person alongside an already-faced eligible person does not keep fast cadence active.
    rec_mix = _FakeFaceRecognizer([_face((460, 100, 520, 160), _unit(84), ts=1_000, image=frame, score=0.7, sharpness=30.0)])
    svc_mix = _aiport(tmp_path / "mix", recognizer=rec_mix)
    svc_mix.config.aiport.detect_fps = 2.0
    svc_mix.config.cameras["02:11:22:33:44:DD"] = CameraContextConfig(face_scan_interval_until_face=0.0)
    cam_mix = PairedCameraState(
        device_id="0211223344DD",
        stream_url="rtsp://x",
        enabled_types={"person", "face"},
        exclude_zones=[LEFT_ZONE],
    )
    cam_mix.tracker = SmartDetectTracker(
        device_id=cam_mix.device_id,
        snapshots=svc_mix.snapshots,
        allowed_types=set(cam_mix.enabled_types),
        exclude_zones=[LEFT_ZONE],
    )
    cam_mix.frames_analyzed = 1
    first = await svc_mix._maybe_scan_faces(cam_mix, [p_a, p_b], frame, 100.0)
    assert first is not None and len(rec_mix.calls[0][1]) == 1  # only eligible p_b scanned
    cam_mix.tracker.update([p_a, p_b], frame, wall_ms=1_000, stream_ms=0, faces=first)
    cam_mix.frames_analyzed = 2
    assert await svc_mix._maybe_scan_faces(cam_mix, [p_a, p_b], frame, 100.5) is None


def test_smart_detect_tracker_face_confirms_person_requires_motion_gate_reference():
    y, x = np.indices((FRAME_H, FRAME_W))
    base = 40 + (19 * (x // 16) + 23 * (y // 16)) % 60
    with_person = base.copy()
    with_person[86:422, 288:384] = 220

    def _to_jpeg(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(arr.astype(np.uint8)).convert("RGB").save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    empty_frame = _to_jpeg(base)
    person_frame = _to_jpeg(with_person)
    person = Detection("person", 0.55, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    face = _face((300, 100, 350, 150), _unit(85), ts=1_000, image=person_frame)

    # Startup with an active alarm and no reference yet: two identical frames must not emit an event.
    startup_gate = MotionGate()
    startup_tracker = SmartDetectTracker(
        device_id="CAM_START",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"person", "face"},
        confirm_hits=2,
        face_confirms_person=True,
    )
    startup_gate.has_motion(person_frame)
    assert not startup_gate.has_reference
    assert (
        startup_tracker.update(
            [person],
            person_frame,
            wall_ms=1_000,
            stream_ms=0,
            box_motion_fn=startup_gate.box_has_motion,
            box_foreground_fn=startup_gate.box_foreground,
            faces=[face],
        )
        == []
    )
    startup_gate.has_motion(person_frame)
    assert not startup_gate.has_reference
    assert (
        startup_tracker.update(
            [person],
            person_frame,
            wall_ms=1_500,
            stream_ms=500,
            box_motion_fn=startup_gate.box_has_motion,
            box_foreground_fn=startup_gate.box_foreground,
            faces=[face],
        )
        == []
    )

    # Once a background reference exists, a one-frame arrival with real foreground motion confirms immediately.
    live_gate = MotionGate()
    live_tracker = SmartDetectTracker(
        device_id="CAM_LIVE",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"person", "face"},
        confirm_hits=2,
        face_confirms_person=True,
    )
    for _ in range(4):
        live_gate.has_motion(empty_frame)
    live_gate.has_motion(person_frame)
    assert live_gate.has_reference
    assert live_gate.box_has_foreground(person.box_norm)
    evs = live_tracker.update(
        [person],
        person_frame,
        wall_ms=1_500,
        stream_ms=500,
        box_motion_fn=live_gate.box_has_motion,
        box_foreground_fn=live_gate.box_foreground,
        faces=[face],
    )
    assert [e["edgeType"] for e in evs] == ["enter"]
    assert {d["objectType"] for d in evs[0]["descriptors"]} == {"person", "face"}


@pytest.mark.parametrize("unsettled", ["gray_first_frame", "gray_start", "gray_frame", "broken_frame", "night_switch"])
def test_face_confirms_person_waits_for_a_settled_background(unsettled):
    y, x = np.indices((FRAME_H, FRAME_W))
    room = np.stack(
        [
            60 + (19 * (x // 16) + 23 * (y // 16)) % 90,
            50 + (11 * (x // 32) + 31 * (y // 32)) % 90,
            40 + (7 * (x // 24)) % 90,
        ],
        axis=-1,
    )
    room[86:422, 288:384] = (200, 150, 110)  # a poster that looks like a person
    night = np.repeat(room.mean(axis=-1, keepdims=True), 3, axis=-1)
    glare = np.exp(-(((x - 336) ** 2 + (y - 254) ** 2) / 90_000))[..., None]
    lit = night * (0.5 + 0.9 * glare)
    gray = np.random.default_rng(1).normal(128, 1.5, (FRAME_H, FRAME_W, 1)).repeat(3, axis=-1)
    if unsettled == "gray_first_frame":
        empty, scene = [gray], [night] * 4
    elif unsettled == "gray_start":
        empty, scene = [gray] * 6, [night] * 4
    elif unsettled == "gray_frame":
        empty, scene = [night] * 8 + [gray], [night] * 4
    elif unsettled == "broken_frame":  # only the top tenth was decoded
        broken = np.where(y[..., None] < FRAME_H // 10, night, gray)
        empty, scene = [night] * 8 + [broken], [night] * 4
    else:
        empty, scene = [room] * 8 + [night * 0.5], [lit] * 4

    poster = Detection("person", 0.55, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    gate = MotionGate()
    tracker = SmartDetectTracker(
        device_id="CAM1",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"person", "face"},
        face_confirms_person=True,
    )
    foreground = []
    for index, image in enumerate([*empty, *scene]):
        buf = io.BytesIO()
        Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=90)
        gate.has_motion(buf.getvalue())
        found = index >= len(empty)
        assert gate.scene_transition is (unsettled == "night_switch" and index == len(empty) - 1)
        if found:
            foreground.append(gate.box_has_motion(poster.box_norm) and gate.box_has_foreground(poster.box_norm))
        assert (
            tracker.update(
                [poster] if found else [],
                buf.getvalue(),
                wall_ms=1_000 + index * 500,
                stream_ms=index * 500,
                box_motion_fn=gate.box_has_motion,
                box_foreground_fn=gate.box_foreground,
                faces=[_face((300, 100, 350, 150), _unit(85), image=buf.getvalue())] if found else [],
            )
            == []
        )
    assert foreground[0]  # the one-frame-old background made the poster look like an arrival


def test_face_confirms_person_needs_strong_foreground():
    frame = _jpeg()
    person = Detection("person", 0.55, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    face = _face((300, 100, 350, 150), _unit(85), image=frame)
    tracker = SmartDetectTracker(
        device_id="CAM1",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"person", "face"},
        face_confirms_person=True,
    )
    # Partial contrast, like a spiderweb in front of a poster, is not enough in any frame.
    for index, level in enumerate((ForegroundLevel.PARTIAL, ForegroundLevel.PARTIAL, ForegroundLevel.STRONG)):
        events = tracker.update(
            [person],
            frame,
            wall_ms=1_000 + index * 500,
            stream_ms=index * 500,
            box_foreground_fn=lambda _b, level=level: level,
            faces=[face],
        )
        assert [e["edgeType"] for e in events] == (["enter"] if index == 2 else [])


@pytest.mark.parametrize("disable_mode", ["protect_setting", "global_config", "exclude_zone"])
async def test_aiport_face_scan_discards_result_when_face_disabled_during_inference(
    tmp_path, disable_mode
):
    frame = _jpeg()
    person = Detection("person", 0.55, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    face = _face((300, 100, 350, 150), _unit(86), ts=1_000, image=frame)

    svc = _aiport(tmp_path / disable_mode)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(
        device_id="CAM1",
        snapshots=svc.snapshots,
        allowed_types=set(cam.enabled_types),
        confirm_hits=2,
        face_confirms_person=True,
    )
    svc._cameras["CAM1"] = cam

    class _ToggleRecognizer:
        ready = True

        def detect_faces_in_frame(self, _frame, _regions, *, rotations=()):
            if disable_mode == "protect_setting":
                svc._handle_smart_detect_settings({"deviceID": "CAM1", "objectTypes": ["person"]})
            elif disable_mode == "exclude_zone":
                cam.tracker.exclude_zones = [SmartZone(1, [(0, 0), (1000, 0), (1000, 1000), (0, 1000)])]
            else:
                svc.config.faces.enabled = False
            return [face]

    svc.face_recognizer = _ToggleRecognizer()  # type: ignore[assignment]
    faces = await svc._maybe_scan_faces(cam, [person], frame, 100.0)
    assert not faces
    assert cam.faces_detected == 0
    assert svc.total_faces == 0
    assert list(svc.recent_activity) == []
    evs = cam.tracker.update(
        [person],
        frame,
        wall_ms=1_000,
        stream_ms=0,
        box_foreground_fn=lambda _b: True,
        faces=faces,
    )
    assert evs == []


async def test_aiport_face_confirms_person_propagates_on_camera_name_sync(tmp_path):
    svc = _aiport(tmp_path, recognizer=_FakeFaceRecognizer([]))
    svc.config.cameras["6b039e9301c6cf03e415a5bb"] = CameraContextConfig(face_confirms_person=True)
    cam = PairedCameraState(device_id="0211223344BB", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(
        device_id=cam.device_id,
        snapshots=svc.snapshots,
        face_confirms_person=svc._camera_face_confirms_person(cam.device_id),
    )
    svc._cameras[cam.device_id] = cam
    assert cam.tracker.face_confirms_person is False
    svc._update_camera_names(
        [{"id": "6b039e9301c6cf03e415a5bb", "mac": "02:11:22:33:44:BB", "name": "Door"}]
    )
    assert cam.tracker.face_confirms_person is True


def _brief_camera(tmp_path, *, exclude_zones=(), **options):
    """A 2 fps AI Port camera with the given ``cameras.<id>`` face options."""
    rec = _FakeFaceRecognizer()
    svc = _aiport(tmp_path, recognizer=rec)
    svc.config.aiport.detect_fps = 2.0
    svc.config.cameras["CAM1"] = CameraContextConfig(**options)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(
        device_id=cam.device_id,
        snapshots=svc.snapshots,
        allowed_types=set(cam.enabled_types),
        exclude_zones=list(exclude_zones),
        face_confirms_person=svc._camera_face_confirms_person(cam.device_id),
    )
    return svc, cam, rec


async def _scan_and_track(svc, cam, dets, frame, index, **observation):
    """Run analyzed frame ``index`` like the analyzer: scan for faces, then track the frame."""
    observation = {
        "wall_ms": 1_000 + index * 500,
        "stream_ms": index * 500,
        "box_motion_fn": lambda _b: True,
        "box_foreground_fn": lambda _b: True,
        **observation,
    }
    cam.frames_analyzed = index + 1
    faces = await svc._maybe_scan_faces(cam, dets, frame, 100.0 + index * 0.5, **observation)
    return cam.tracker.update(dets, frame, faces=faces, **observation)


def _face_coords(events):
    return [d["coord"] for e in events for d in e["descriptors"] if d["objectType"] == "face"]


LEFT_PERSON = Detection("person", 0.90, (100, 180, 150, 700), (0.10, 0.18, 0.25, 0.88))
RIGHT_PERSON = Detection("person", 0.90, (700, 180, 150, 700), (0.70, 0.18, 0.85, 0.88))
LEFT_ZONE = SmartZone(zone_id=1, polygon=[(0, 0), (400, 0), (400, 1000), (0, 1000)])
BRIEF_OPTIONS = [{"face_scan_interval_until_face": 0.0}, {"face_confirms_person": True}]


@pytest.mark.parametrize("options", [{}, *BRIEF_OPTIONS])
async def test_aiport_face_scan_drops_faces_of_excluded_people(tmp_path, monkeypatch, options):
    frame = _jpeg()
    excluded = _face((80, 100, 140, 160), _unit(90), image=frame, sharpness=250.0)
    eligible = _face((460, 100, 520, 160), _unit(91), image=frame, sharpness=250.0)
    svc, cam, rec = _brief_camera(tmp_path, exclude_zones=[LEFT_ZONE], **options)
    record = AsyncMock()
    monkeypatch.setattr(svc, "_record_activity", record)

    # The full-frame pass sees only the excluded face while the eligible person looks away.
    rec.faces = [excluded]
    for index in range(6):
        events = await _scan_and_track(svc, cam, [LEFT_PERSON, RIGHT_PERSON], frame, index)
        assert _face_coords(events) == []
    assert rec.calls
    assert (cam.faces_detected, svc.total_faces) == (0, 0)
    record.assert_not_awaited()

    # The excluded face comes first once the eligible person turns around.
    rec.faces = [excluded, eligible]
    events = await _scan_and_track(svc, cam, [LEFT_PERSON, RIGHT_PERSON], frame, 6)
    assert _face_coords(events) == [list(eligible.box_1000())]
    assert (cam.faces_detected, svc.total_faces) == (1, 1)
    record.assert_awaited_once()
    assert record.await_args.args[0]["faces"]["qualityFaces"] == 1
    assert record.await_args.kwargs["thumb_jpeg"] == eligible.crop_jpeg(max_side=128)


@pytest.mark.parametrize(("options", "counted"), [({}, 2), *((options, 0) for options in BRIEF_OPTIONS)])
async def test_aiport_face_scan_reports_face_of_undetected_person_only_by_default(tmp_path, options, counted):
    frame = _jpeg()
    svc, cam, rec = _brief_camera(tmp_path, exclude_zones=[LEFT_ZONE], **options)
    # YOLOX missed the person this face belongs to, so it lies on nobody.
    rec.faces = [_face((300, 100, 350, 150), _unit(90), image=frame, sharpness=250.0)]
    for index in range(6):
        events = await _scan_and_track(svc, cam, [LEFT_PERSON, RIGHT_PERSON], frame, index)
        assert _face_coords(events) == []
    assert (cam.faces_detected, len(svc.recent_activity)) == (counted, counted)


@pytest.mark.parametrize("options", [{}, *BRIEF_OPTIONS])
@pytest.mark.parametrize(("zones", "counted"), [([], 2), ([LEFT_ZONE], 0)])
async def test_aiport_face_scan_without_person_detection(tmp_path, options, zones, counted):
    """Face without Person keeps the normal interval and activity; exclusion zones still apply."""
    frame = _jpeg()
    svc, cam, rec = _brief_camera(tmp_path, exclude_zones=zones, **options)
    svc._cameras["CAM1"] = cam
    svc._handle_smart_detect_settings({"deviceID": "CAM1", "objectTypes": ["face"]})
    rec.faces = [_face((80, 100, 140, 160), _unit(90), image=frame, sharpness=250.0)]
    for index in range(6):
        assert await _scan_and_track(svc, cam, [LEFT_PERSON], frame, index) == []
    assert len(rec.calls) == 2
    assert (cam.faces_detected, svc.total_faces, len(svc.recent_activity)) == (counted,) * 3


async def test_aiport_face_scan_keeps_eligible_face_overlapped_by_excluded_person(tmp_path):
    frame = _jpeg()
    # The excluded person's box also covers the eligible person's face.
    excluded = Detection("person", 0.90, (250, 180, 240, 700), (0.25, 0.18, 0.49, 0.88))
    eligible = Detection("person", 0.90, (380, 200, 150, 680), (0.38, 0.20, 0.53, 0.88))
    face = _face((260, 105, 305, 150), _unit(97), image=frame, sharpness=250.0)
    svc, cam, rec = _brief_camera(tmp_path, exclude_zones=[LEFT_ZONE], face_scan_interval_until_face=0.0)
    assert [cam.tracker.tracks_detection(d) for d in (excluded, eligible)] == [False, True]
    rec.faces = [face]
    (enter,) = await _scan_and_track(svc, cam, [excluded, eligible], frame, 0)
    assert _face_coords([enter]) == [list(face.box_1000())]


async def test_aiport_fast_face_scan_reports_each_face_once_between_normal_intervals(tmp_path, monkeypatch):
    frame = _jpeg()
    sharp = _face((80, 100, 140, 160), _unit(92), image=frame, score=0.95, sharpness=250.0)
    glance = _face((460, 100, 520, 160), _unit(93), image=frame, score=0.95, sharpness=250.0)
    svc, cam, rec = _brief_camera(tmp_path, face_scan_interval_until_face=0.0)
    record = AsyncMock()
    monkeypatch.setattr(svc, "_record_activity", record)

    # One person faces the lens while another looks away until frame 7.
    reported = []
    for index in range(8):
        rec.faces = [sharp, glance] if index == 7 else [sharp]
        before = record.await_count
        await _scan_and_track(svc, cam, [LEFT_PERSON, RIGHT_PERSON], frame, index)
        if record.await_count > before:
            reported.append((index, record.await_args.args[0]["faces"]["qualityFaces"]))
    assert len(rec.calls) == 8
    assert reported == [(0, 1), (3, 1), (6, 1), (7, 1)]
    assert record.await_args.kwargs["thumb_jpeg"] == glance.crop_jpeg(max_side=128)
    assert (cam.faces_detected, svc.total_faces) == (4, 4)

    # A weak detection that comes and goes starts a new track each time, but it is the same face.
    svc, cam, rec = _brief_camera(tmp_path / "flicker", face_scan_interval_until_face=0.0)
    record = AsyncMock()
    monkeypatch.setattr(svc, "_record_activity", record)
    rec.faces = [sharp]
    weak = Detection("person", 0.55, LEFT_PERSON.box_1000, LEFT_PERSON.box_norm)
    for index in range(12):
        await _scan_and_track(svc, cam, [] if index % 2 else [weak], frame, index)
    assert (len(rec.calls), record.await_count) == (6, 3)


def _activity_faces(frame, similarity, first_name, second_name, *, same_position=False):
    left = (80, 100, 140, 160)
    right = (460, 100, 520, 160)
    a, b = np.eye(2, 512, dtype=np.float32)
    first = _face(left, a, image=frame, sharpness=250.0)
    embedding = similarity * a + float(np.sqrt(1 - similarity**2)) * b
    second = _face(left if same_position else right, embedding, image=frame, sharpness=250.0)
    for face, name in ((first, first_name), (second, second_name)):
        if name is not None:
            face.match = FaceMatch(name, 0.9, 0.2, face.detection)
    return first, second


@pytest.mark.parametrize("joining", [True, False])
async def test_aiport_fast_face_scan_reports_distinct_gallery_matches(tmp_path, monkeypatch, joining):
    frame = _jpeg()
    first, second = _activity_faces(frame, 0.60, "A", "B")
    svc, cam, rec = _brief_camera(tmp_path, face_scan_interval_until_face=0.0)
    record = AsyncMock()
    monkeypatch.setattr(svc, "_record_activity", record)
    rec.faces = [first]
    await _scan_and_track(svc, cam, [LEFT_PERSON], frame, 0)
    rec.faces = [first, second] if joining else [second]
    people = [LEFT_PERSON, RIGHT_PERSON] if joining else [RIGHT_PERSON]
    events = await _scan_and_track(svc, cam, people, frame, 1)
    assert list(second.box_1000()) in _face_coords(events)
    reports = [call.args[0]["identities"] for call in record.await_args_list]
    assert [[m["name"] for m in matches] for matches in reports] == [["A"], ["B"]]


@pytest.mark.parametrize(
    ("first_name", "second_name", "similarity", "reports"),
    [("A", "A", 0.54, 2), ("A", None, 0.60, 2), (None, "A", 0.54, 4), (None, None, 0.60, 2)],
)
async def test_aiport_fast_face_scan_activity_fallback(
    tmp_path, monkeypatch, first_name, second_name, similarity, reports
):
    frame = _jpeg()
    faces = _activity_faces(frame, similarity, first_name, second_name, same_position=True)
    svc, cam, rec = _brief_camera(tmp_path, face_scan_interval_until_face=0.0)
    record = AsyncMock()
    monkeypatch.setattr(svc, "_record_activity", record)
    # The person on the right keeps fast scans active while the left face changes pose.
    for index in range(6):
        rec.faces = [faces[index % 2]]
        await _scan_and_track(svc, cam, [LEFT_PERSON, RIGHT_PERSON], frame, index)
    assert len(rec.calls) == 6
    assert record.await_count == reports


# The excluded person stands partly in front of the eligible one.
NEAR_EXCLUDED = Detection("person", 0.90, (250, 180, 240, 700), (0.25, 0.18, 0.49, 0.88))
NEAR_ELIGIBLE = Detection("person", 0.90, (420, 180, 200, 700), (0.42, 0.18, 0.62, 0.88))


@pytest.mark.parametrize(("options", "kept"), [({}, True), *((options, False) for options in BRIEF_OPTIONS)])
async def test_aiport_face_scan_gives_overlapping_face_to_better_fitting_person(tmp_path, options, kept):
    frame = _jpeg()
    # Fully inside the excluded person's box, and 70% inside the eligible person's.
    theirs = _face((259, 100, 291, 150), _unit(97), image=frame, score=0.95, sharpness=250.0)
    glance = _face((325, 100, 365, 150), _unit(98), image=frame, score=0.95, sharpness=250.0)
    svc, cam, rec = _brief_camera(tmp_path, exclude_zones=[LEFT_ZONE], **options)
    dets = [NEAR_EXCLUDED, NEAR_ELIGIBLE]

    # Cameras without the options link it as before; the others leave the eligible person unfaced.
    rec.faces = [theirs]
    events = await _scan_and_track(svc, cam, dets, frame, 0)
    assert _face_coords(events) == ([list(theirs.box_1000())] if kept else [])
    assert cam.faces_detected == int(kept)
    if not kept:
        rec.faces = [theirs, glance]
        (moving,) = await _scan_and_track(svc, cam, dets, frame, 3)
        assert _face_coords([moving]) == [list(glance.box_1000())]


@pytest.mark.parametrize("options", [{}, *BRIEF_OPTIONS])
async def test_aiport_face_scan_keeps_eligible_face_sticking_out_of_its_box(tmp_path, options):
    frame = _jpeg()
    # The face starts 10% above the eligible person's box, and the excluded box covers all of it.
    eligible = Detection("person", 0.90, (380, 219, 200, 660), (0.38, 0.219, 0.58, 0.879))
    face = _face((255, 100, 305, 150), _unit(97), image=frame, sharpness=250.0)
    svc, cam, rec = _brief_camera(tmp_path, exclude_zones=[LEFT_ZONE], **options)
    rec.faces = [face]
    events = await _scan_and_track(svc, cam, [NEAR_EXCLUDED, eligible], frame, 0)
    assert _face_coords(events) == [list(face.box_1000())]


@pytest.mark.parametrize(
    ("present", "face_x", "edges"),
    [
        ("both", (260, 305), []),  # equally inside both boxes, so it may be the excluded person's
        ("tentative", (260, 305), ["enter"]),
        ("both", (290, 335), ["enter"]),  # sticks out of the excluded person's box
    ],
)
async def test_face_confirms_overlapping_track_only_when_it_fits_it_best(tmp_path, present, face_x, edges):
    frame = _jpeg()
    tentative = Detection("person", 0.55, (380, 180, 150, 700), (0.38, 0.18, 0.53, 0.88))
    svc, cam, rec = _brief_camera(tmp_path, exclude_zones=[LEFT_ZONE], face_confirms_person=True)
    rec.faces = [_face((face_x[0], 105, face_x[1], 150), _unit(97), image=frame, sharpness=250.0)]
    dets = [NEAR_EXCLUDED, tentative] if present == "both" else [tentative]
    assert [e["edgeType"] for e in await _scan_and_track(svc, cam, dets, frame, 0)] == edges


@pytest.mark.parametrize(
    ("options", "scans", "arrival_sent"),
    [({}, [0, 4], False), *((options, [0, 3], True) for options in BRIEF_OPTIONS)],
)
async def test_aiport_face_scan_for_new_arrival_is_opt_in(tmp_path, options, scans, arrival_sent):
    frame = _jpeg()
    sharp = _face((80, 100, 140, 160), _unit(92), image=frame, score=0.95, sharpness=250.0)
    arrival = _face((460, 100, 520, 160), _unit(93), image=frame, score=0.95, sharpness=250.0)
    svc, cam, rec = _brief_camera(tmp_path, **options)
    assert sharp.quality_score >= cam.tracker.face_good_quality

    # The arrival is visible only at 1.5 s, when the normal interval is due again.
    sent, scanned = [], []
    for index in range(5):
        present = index == 3
        rec.faces = [sharp, arrival] if present else [sharp]
        rec.calls.clear()
        dets = [LEFT_PERSON, RIGHT_PERSON] if present else [LEFT_PERSON]
        sent += _face_coords(await _scan_and_track(svc, cam, dets, frame, index))
        scanned += [index] * len(rec.calls)
    assert list(sharp.box_1000()) in sent
    assert (list(arrival.box_1000()) in sent) is arrival_sent
    assert scanned == scans


@pytest.mark.parametrize(
    ("options", "scans"),
    [({}, [0, 3]), ({"face_scan_interval_until_face": 0.0}, [1, 2, 3]), ({"face_confirms_person": True}, [1])],
)
async def test_aiport_face_scan_cadence_after_excluded_person(tmp_path, options, scans):
    """Default cameras keep their cadence; opted-in ones do not spend a scan on an excluded person."""
    frame = _jpeg()
    svc, cam, rec = _brief_camera(tmp_path, exclude_zones=[LEFT_ZONE], **options)
    scanned = []
    for index in range(4):
        rec.calls.clear()
        dets = [LEFT_PERSON] if index == 0 else [LEFT_PERSON, RIGHT_PERSON]
        await _scan_and_track(svc, cam, dets, frame, index)
        scanned += [index] * len(rec.calls)
    assert scanned == scans


@pytest.mark.parametrize(
    ("positions", "timing"),
    [((0.45,), {}), ((0.45, 0.45, 0.46), {"wall_ms": 2_100, "stream_ms": 1_100})],
)
async def test_aiport_fast_face_scan_uses_wake_decision_of_current_frame(tmp_path, positions, timing):
    frame = _jpeg()

    def person(x: float) -> Detection:
        return Detection("person", 0.90, (round(x * 1000), 180, 150, 700), (x, 0.18, x + 0.15, 0.88))

    face = _face((350, 100, 400, 150), _unit(94), image=frame, sharpness=250.0)
    svc, cam, rec = _brief_camera(tmp_path, face_scan_interval_until_face=0.0)
    cam.tracker.seed_baseline([person(0.45)], wall_ms=500)

    # A parked person, or one swaying in place, stays on the normal interval.
    for index, x in enumerate(positions):
        assert await _scan_and_track(svc, cam, [person(x)], frame, index) == []
    assert len(rec.calls) == 1

    # The frame that wakes the track is scanned, so a one-frame glance is in the enter payload.
    rec.faces = [face]
    (enter,) = await _scan_and_track(svc, cam, [person(0.52)], frame, len(positions), **timing)
    assert enter["edgeType"] == "enter"
    assert _face_coords([enter]) == [list(face.box_1000())]


async def test_aiport_fast_face_scan_uses_fixture_decision_of_current_frame(tmp_path):
    frame = _jpeg()
    chair = [BackgroundFixture("chair", 0.90, LEFT_PERSON.box_norm)]
    svc, cam, rec = _brief_camera(tmp_path, face_scan_interval_until_face=0.0)

    # The third sighting, 4 s in, makes the chair persistent in the same frame that it looks like a person.
    for index in (0, 4):
        await _scan_and_track(svc, cam, [], frame, index, fixtures=chair)
    clocks = {"wall_ms": 5_000, "stream_ms": 4_000}
    assert cam.tracker.has_unfaced_person([LEFT_PERSON], frame, **clocks)
    assert not cam.tracker.has_unfaced_person([LEFT_PERSON], frame, **clocks, fixtures=chair)

    # It gets the normal 1.5 s interval, and a verified face still confirms a person sitting there.
    for index in (8, 9, 10):
        assert await _scan_and_track(svc, cam, [LEFT_PERSON], frame, index, fixtures=chair) == []
    assert len(rec.calls) == 1
    rec.faces = [_face((80, 100, 140, 160), _unit(95), image=frame)]
    (enter,) = await _scan_and_track(svc, cam, [LEFT_PERSON], frame, 11, fixtures=chair)
    assert _face_coords([enter]) == [list(rec.faces[0].box_1000())]

    # Stepping clear of the fixture scans at once.
    svc, cam, rec = _brief_camera(tmp_path / "clear", face_scan_interval_until_face=0.0)
    cam.tracker.seed_baseline([], wall_ms=0, fixtures=chair)
    clear = Detection("person", 0.90, (200, 180, 150, 700), (0.20, 0.18, 0.35, 0.88))
    for index, det in enumerate((LEFT_PERSON, LEFT_PERSON, clear)):
        await _scan_and_track(svc, cam, [det], frame, index, fixtures=chair)
    assert len(rec.calls) == 2


def test_has_unfaced_person_previews_the_frame_without_changing_the_tracker():
    frame = _jpeg()
    snapshots = SnapshotRingBuffer()
    tracker = SmartDetectTracker(device_id="CAM1", snapshots=snapshots, allowed_types={"person", "face"})
    face = _face((80, 100, 140, 160), _unit(96), image=frame)
    epoch = object()
    tracker.update(
        [LEFT_PERSON], frame, wall_ms=1_000, stream_ms=0, clock_epoch=epoch, faces=[face]
    )
    before = repr(tracker)
    frame_2 = {"wall_ms": 1_500, "stream_ms": 500}

    assert not tracker.has_unfaced_person([LEFT_PERSON], frame, **frame_2, clock_epoch=epoch)
    assert tracker.has_unfaced_person([LEFT_PERSON, RIGHT_PERSON], frame, **frame_2, clock_epoch=epoch)
    # An arrival without local motion is never tracked, and a new clock epoch starts a fresh event.
    assert not tracker.has_unfaced_person(
        [LEFT_PERSON, RIGHT_PERSON], frame, **frame_2, clock_epoch=epoch, box_motion_fn=lambda _b: False
    )
    # Someone who left without showing a face does not keep the fast interval going.
    departed = SmartDetectTracker(device_id="CAM2", snapshots=snapshots, allowed_types={"person", "face"})
    departed.update([LEFT_PERSON, RIGHT_PERSON], frame, wall_ms=1_000, stream_ms=0, faces=[face])
    assert departed.has_unfaced_person([LEFT_PERSON, RIGHT_PERSON], frame, **frame_2)
    assert not departed.has_unfaced_person([LEFT_PERSON], frame, **frame_2)
    stored = dict(snapshots._store)
    assert tracker.has_unfaced_person([LEFT_PERSON], frame, **frame_2, clock_epoch=object())
    assert snapshots._store == stored
    assert repr(tracker) == before
