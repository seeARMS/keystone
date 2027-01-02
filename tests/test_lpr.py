"""Native UniFi Protect license plate recognition (AI Key ``lpr`` part + AI Port ``licensePlate``)."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import io
import json
import logging
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from PIL import Image

from keystone import lpr as lpr_mod
from keystone import worker as worker_mod
from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import Detection, SmartDetectTracker, SnapshotRingBuffer
from keystone.config import Config, LprConfig, load_config
from keystone.control import ControlService, DeviceStateStore
from keystone.face import extract_native_identities
from keystone.lpr import (
    LPR_LOCK_CONFIDENCE,
    LPR_TRACKER_ID_BASE,
    OCR_ALPHABET,
    LicensePlateRecognizer,
    PlateDetection,
    PlateEventResult,
    StationaryPlateFilter,
    build_lpr_inference_payload,
    decode_plate_slots,
    ensure_lpr_model,
    normalize_plate_text,
    vehicle_attrs_from_vlm,
)
from keystone.lpr_reader import OpenAIPlateReader
from keystone.worker import (
    _PLATE_READER_HEADROOM_S,
    WorkerService,
    _QueuedJob,
    collect_vehicle_regions,
    select_lpr_timestamps,
)

# ----------------------------------------------------------------------------------------------
# Strict Protect 7.4.112 validators (lprInferenceSchema + attributeSchema, module 482984)
# ----------------------------------------------------------------------------------------------


def _is_int(v: Any) -> bool:
    return type(v) is int


def _is_num(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


def validate_attribute_schema(attrs: dict[str, Any]) -> None:
    assert isinstance(attrs, dict)
    allowed = {"matchedName", "namesTopK", "objectType", "topKCandidate", "color", "vehicleType"}
    if attrs["objectType"] == "licensePlate":
        allowed.add("confidence")
        assert _is_int(attrs["confidence"]) and 0 <= attrs["confidence"] <= 100
    assert set(attrs) <= allowed, set(attrs) - allowed
    assert isinstance(attrs["matchedName"], str) and attrs["matchedName"]
    assert attrs["objectType"] in {"vehicle", "licensePlate"}
    names = attrs["namesTopK"]
    assert isinstance(names, list) and names and len(names) % 2 == 0
    assert all(type(n) is str for n in names), "namesTopK: z.string().array()"
    for plate, conf in zip(names[0::2], names[1::2], strict=True):
        assert plate and float(conf) == pytest.approx(float(conf))
        assert len(conf.split(".")[1]) == 6  # f"{conf:.6f}"
    top = attrs["topKCandidate"]
    assert isinstance(top, list) and top
    for cand in top:
        assert set(cand) == {"name", "confidence"}
        assert type(cand["name"]) is str and cand["name"]
        assert type(cand["confidence"]) is float and 0.0 <= cand["confidence"] <= 1.0
    assert top[0]["name"] == attrs["matchedName"] == names[0]
    assert [c["name"] for c in top] == names[0::2]
    for key in ("color", "vehicleType"):
        if key in attrs:
            assert set(attrs[key]) == {"val", "confidence"}
            assert type(attrs[key]["val"]) is str and _is_int(attrs[key]["confidence"])


def validate_lpr_inference_schema(payload: dict[str, Any]) -> None:
    expected = {
        "cameraId", "eventId", "eventTracks", "lprAttrs", "lprSnapshots",
        "inferMs", "preProcessMs", "status", "timeElapsedMs",
    }  # fmt: skip
    assert set(payload) == expected
    assert type(payload["cameraId"]) is str and type(payload["eventId"]) is str
    assert payload["status"] == "ok"
    for key in ("inferMs", "preProcessMs", "timeElapsedMs"):
        assert _is_int(payload[key]) and payload[key] >= 0
    for track in payload["eventTracks"]:
        assert set(track) == {"timestamp", "descriptors"}
        assert _is_int(track["timestamp"])
        for d in track["descriptors"]:
            assert set(d) == {
                "attributes", "boxColor", "confidenceLevel", "coord", "coord3d", "lines",
                "name", "objectType", "stationary", "tag", "trackerID", "zones",
            }  # fmt: skip
            assert d["objectType"] == "licensePlate"
            assert _is_int(d["confidenceLevel"]) and 0 <= d["confidenceLevel"] <= 100
            assert len(d["coord"]) == 4 and all(_is_int(v) and 0 <= v <= 1000 for v in d["coord"])
            assert d["coord3d"] == [0, 0, 0]
            assert d["lines"] == [] and d["zones"] == [] and d["stationary"] is False
            assert _is_int(d["trackerID"]) and d["trackerID"] > LPR_TRACKER_ID_BASE
            assert type(d["name"]) is str and d["name"]
    for tid, attrs in payload["lprAttrs"].items():
        assert tid.isdigit()
        validate_attribute_schema(attrs)
    for snap in payload["lprSnapshots"]:
        assert set(snap) == {
            "clockBestMonotonic", "clockBestWall", "smartDetectHeatmap", "smartDetectSnapshot",
            "smartDetectSnapshotName", "smartDetectSnapshotType", "trackerID",
        }  # fmt: skip
        assert _is_int(snap["clockBestMonotonic"]) and _is_int(snap["clockBestWall"])
        assert snap["smartDetectSnapshotType"] == "licensePlate"
        assert snap["smartDetectSnapshot"] == f"{snap['trackerID']}.jpg"
        # saveLicensePlateRecognition looks attrs up by str(snap.trackerID)
        assert payload["lprAttrs"][str(snap["trackerID"])]["objectType"] == "licensePlate"
        assert payload["lprAttrs"][str(snap["trackerID"])]["matchedName"] == snap["smartDetectSnapshotName"]


def _jpeg(size: tuple[int, int] = (64, 32), color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _plate(text: str, conf: float, vid: int | None, ts: int = 1_796_230_000_000) -> PlateDetection:
    return PlateDetection(
        text=text,
        confidence=conf,
        det_score=0.9,
        box_norm=(0.4, 0.56, 0.6, 0.73),
        box_1000=(400, 560, 200, 170),
        candidates=[(text, conf), (text[:-1] + "8", 0.05)],
        crop_jpeg=_jpeg(),
        timestamp_ms=ts,
        vehicle_tracker_id=vid,
    )


def test_stationary_plate_filter_matches_position_across_tracker_ids_and_crop_jitter():
    plate_filter = StationaryPlateFilter(60)
    parked = _plate("ABC1234", 0.95, 50)
    jittered = dataclasses.replace(parked, box_norm=(0.405, 0.554, 0.601, 0.735), vehicle_tracker_id=51)

    assert plate_filter.filter_plates("cam-01", [parked], now=0) == ([parked], [])
    assert plate_filter.filter_plates("CAM:01", [parked], now=1) == ([], [parked])
    assert plate_filter.filter_plates("cam-01", [jittered], now=2) == ([], [jittered])


def test_stationary_plate_filter_refreshes_cooldown_and_expires():
    plate_filter = StationaryPlateFilter(10)
    parked = _plate("ABC1234", 0.95, None)

    assert plate_filter.filter_plates("gate", [parked], now=0) == ([parked], [])
    assert plate_filter.filter_plates("gate", [parked], now=8) == ([], [parked])
    assert plate_filter.filter_plates("gate", [parked], now=18) == ([], [parked])
    assert plate_filter.filter_plates("gate", [parked], now=29) == ([parked], [])


def test_stationary_plate_filter_anchors_position_until_a_plate_moves():
    plate_filter = StationaryPlateFilter(60)
    parked = _plate("ABC1234", 0.95, None)
    drift = dataclasses.replace(parked, box_norm=(0.43, 0.56, 0.63, 0.73))
    moved = dataclasses.replace(parked, box_norm=(0.46, 0.56, 0.66, 0.73))

    assert plate_filter.filter_plates("gate", [parked], now=0) == ([parked], [])
    assert plate_filter.filter_plates("gate", [drift], now=1) == ([], [drift])
    assert plate_filter.filter_plates("gate", [moved], now=2) == ([moved], [])
    assert plate_filter.filter_plates("gate", [moved], now=3) == ([], [moved])


def test_stationary_plate_filter_reports_return_to_original_position():
    plate_filter = StationaryPlateFilter(60)
    parked = _plate("ABC1234", 0.95, None)
    moved = dataclasses.replace(parked, box_norm=(0.66, 0.56, 0.86, 0.73))

    assert plate_filter.filter_plates("gate", [parked], now=0) == ([parked], [])
    assert plate_filter.filter_plates("gate", [moved], now=1) == ([moved], [])
    assert plate_filter.filter_plates("gate", [parked], now=2) == ([parked], [])


def test_stationary_plate_filter_reports_return_after_the_spelling_changes():
    plate_filter = StationaryPlateFilter(60)
    parked = _plate("ABC1234", 0.95, None)
    moved = dataclasses.replace(_plate("ABC123X", 0.95, None), box_norm=(0.66, 0.56, 0.86, 0.73))
    returned = _plate("ABC123X", 0.95, None)

    assert plate_filter.filter_plates("gate", [parked], now=0) == ([parked], [])
    assert plate_filter.filter_plates("gate", [moved], now=1) == ([moved], [])
    assert plate_filter.filter_plates("gate", [returned], now=2) == ([returned], [])


def test_stationary_plate_filter_keeps_near_identical_parked_neighbors():
    plate_filter = StationaryPlateFilter(60)
    left = _plate("ABC1234", 0.95, None)
    right = dataclasses.replace(_plate("ABC1235", 0.95, None), box_norm=(0.66, 0.56, 0.86, 0.73))
    plates = [left, right]

    assert plate_filter.filter_plates("gate", plates, now=0) == (plates, [])
    for now in range(1, 4):
        assert plate_filter.filter_plates("gate", plates, now=now) == ([], plates)


@pytest.mark.parametrize(
    "original,new_box",
    [
        ((0.10, 0.30, 0.13, 0.32), (0.13, 0.30, 0.16, 0.32)),
        ((0.10, 0.30, 0.60, 0.50), (0.16, 0.30, 0.66, 0.50)),
    ],
    ids=["low_iou_small_shift", "high_iou_large_shift"],
)
def test_stationary_plate_filter_reports_movement(original, new_box):
    plate_filter = StationaryPlateFilter(60)
    parked = dataclasses.replace(_plate("ABC1234", 0.95, None), box_norm=original)
    moved = dataclasses.replace(parked, box_norm=new_box)

    assert plate_filter.filter_plates("gate", [parked], now=0) == ([parked], [])
    assert plate_filter.filter_plates("gate", [moved], now=1) == ([moved], [])


def test_stationary_plate_filter_keeps_cameras_and_plate_text_separate():
    plate_filter = StationaryPlateFilter(60)
    parked = _plate("ABC1234", 0.95, None)
    visitor = _plate("XYZ789", 0.95, None)

    assert plate_filter.filter_plates("gate", [parked], now=0) == ([parked], [])
    assert plate_filter.filter_plates("alley", [parked], now=1) == ([parked], [])
    assert plate_filter.filter_plates("gate", [parked, visitor], now=2) == ([visitor], [parked])


@pytest.mark.parametrize(
    "text,box,stationary",
    [
        ("ABC123X", (0.405, 0.554, 0.601, 0.735), True),
        ("ABC123X", (0.10, 0.56, 0.30, 0.73), False),
        ("XYZ9876", (0.4, 0.56, 0.6, 0.73), False),
    ],
    ids=["similar_same_position", "similar_far_away", "dissimilar_same_position"],
)
def test_stationary_plate_filter_matches_similar_text_by_position(text, box, stationary):
    plate_filter = StationaryPlateFilter(60)
    parked = _plate("ABC1234", 0.95, None)
    read = dataclasses.replace(parked, text=text, box_norm=box)

    plate_filter.record_plates("gate", [parked], now=0)
    assert plate_filter.is_stationary("gate", read, now=1) is stationary
    assert plate_filter.filter_plates("gate", [read], now=1) == (
        ([], [read]) if stationary else ([read], [])
    )


def test_stationary_plate_filter_learns_reporter_variants():
    plate_filter = StationaryPlateFilter(60)
    first = _plate("LAB1DCE", 0.77, None)
    plate_filter.record_plates("gate", [first], now=0)
    distant_spelling = _plate("LAB1CD1", 0.67, None)
    assert not plate_filter.is_stationary("gate", distant_spelling, now=1)
    variants = ["LAB1CCE", "LAB1CDE", "LAB1CD1", "LAB1CCE", "LAB1DCE", "LAB1CDE"]
    for now, text in enumerate(variants, start=1):
        read = _plate(text, 0.8, None)
        assert plate_filter.filter_plates("gate", [read], now=now) == ([], [read])


@pytest.mark.parametrize(
    "first,second,stationary",
    [
        ("AB", "AC", False),
        ("ABC12", "ABCX12", True),
        ("ABCX12", "ABC12", True),
        ("ABCX13", "ABC12", False),
        ("ABC1234", "ABX1235", True),
        ("ABC123456", "ABD124457", False),
    ],
)
def test_stationary_plate_filter_limits_edits_by_shorter_text(first, second, stationary):
    plate_filter = StationaryPlateFilter(60)
    plate_filter.record_plates("gate", [_plate(first, 0.8, None)], now=0)
    assert plate_filter.is_stationary("gate", _plate(second, 0.8, None), now=1) is stationary


@pytest.mark.parametrize(("cooldown", "camera", "text"), [(0, "gate", "ABC1234"), (60, " ", "ABC1234"), (60, "gate", "")])
def test_stationary_plate_filter_passes_through_when_disabled_or_key_is_missing(cooldown, camera, text):
    plate_filter = StationaryPlateFilter(cooldown)
    read = _plate(text, 0.95, None)

    assert plate_filter.filter_plates(camera, [read], now=0) == ([read], [])
    assert plate_filter.filter_plates(camera, [read], now=1) == ([read], [])


def test_stationary_plate_filter_evicts_least_recently_seen_plate():
    plate_filter = StationaryPlateFilter(60, max_entries=2)
    first = _plate("ABC1234", 0.95, None)
    second = _plate("DEF5678", 0.95, None)
    third = _plate("GHI9012", 0.95, None)

    assert plate_filter.filter_plates("gate", [first, second], now=0) == ([first, second], [])
    assert plate_filter.filter_plates("gate", [first], now=1) == ([], [first])
    assert plate_filter.filter_plates("gate", [third], now=2) == ([third], [])
    assert plate_filter.filter_plates("gate", [first, second], now=3) == ([second], [first])


# ----------------------------------------------------------------------------------------------
# Payload contract
# ----------------------------------------------------------------------------------------------


def test_build_lpr_inference_payload_matches_protect_schema():
    plates = [_plate("ABC1234", 0.92, 12345), _plate("7TRJ921", 0.81, 777)]
    payload, images = build_lpr_inference_payload(
        "cam1",
        "evt1",
        plates,
        infer_ms=45,
        pre_process_ms=10,
        vehicle_attrs={12345: {"color": {"val": "gray", "confidence": 75}}},
    )
    validate_lpr_inference_schema(payload)
    assert payload["cameraId"] == "cam1" and payload["eventId"] == "evt1"
    assert payload["timeElapsedMs"] == 55

    # Both the existing vehicle trackers and the 920_000+ plate snapshot trackers are present
    assert set(payload["lprAttrs"]) == {"12345", "777", "920001", "920002"}
    veh = payload["lprAttrs"]["12345"]
    assert veh["objectType"] == "vehicle" and veh["matchedName"] == "ABC1234"
    assert veh["namesTopK"] == ["ABC1234", "0.920000", "ABC1238", "0.050000"]
    assert veh["topKCandidate"][0] == {"name": "ABC1234", "confidence": 0.92}
    assert veh["color"] == {"val": "gray", "confidence": 75}
    assert "color" not in payload["lprAttrs"]["920001"]
    assert payload["lprAttrs"]["920001"]["objectType"] == "licensePlate"
    assert payload["lprAttrs"]["920001"]["confidence"] == 92
    assert payload["lprAttrs"]["920002"]["matchedName"] == "7TRJ921"
    assert payload["lprAttrs"]["920002"]["confidence"] == 81

    # Multipart image keys == str(plate tracker) and never collide with face (910_000+) keys
    assert [name for name, _ in images] == ["920001", "920002"]
    assert all(int(name) > 910_000 + 9_999 for name, _ in images)
    assert all(data.startswith(b"\xff\xd8") for _, data in images)
    snaps = payload["lprSnapshots"]
    assert [s["trackerID"] for s in snaps] == [920001, 920002]
    assert snaps[0]["smartDetectSnapshotName"] == "ABC1234"
    assert payload["eventTracks"][0]["descriptors"][0]["coord"] == [400, 560, 200, 170]
    assert payload["eventTracks"][0]["descriptors"][0]["confidenceLevel"] == 92


def test_build_lpr_payload_without_vehicle_tracker_and_empty():
    payload, images = build_lpr_inference_payload("c", "e", [_plate("XYZ789", 0.7, None, ts=5)])
    validate_lpr_inference_schema(payload)
    assert set(payload["lprAttrs"]) == {"920001"}
    assert payload["lprSnapshots"][0]["clockBestWall"] == 5
    assert len(images) == 1
    empty, no_images = build_lpr_inference_payload("c", "e", [])
    assert empty["lprAttrs"] == {} and no_images == []


def test_vehicle_attrs_from_vlm_maps_to_protect_values():
    assert vehicle_attrs_from_vlm({"vehicle_color": "Silver", "vehicle_type": "SUV"}) == {
        "color": {"val": "gray", "confidence": 75},
        "vehicleType": {"val": "car", "confidence": 75},
    }
    assert vehicle_attrs_from_vlm({"vehicle_color": "chartreuse", "vehicle_type": ""}) == {}
    assert vehicle_attrs_from_vlm(None) == {}


# ----------------------------------------------------------------------------------------------
# Text normalization + OCR decoding
# ----------------------------------------------------------------------------------------------


def test_normalize_plate_text_filters_noise():
    assert normalize_plate_text(" abc-1234 ") == "ABC1234"
    assert normalize_plate_text("7trj 921") == "7TRJ921"
    assert normalize_plate_text("AB") == ""  # too short
    assert normalize_plate_text("ABCDEFGHIJK") == ""  # too long
    assert normalize_plate_text("1111111") == ""  # repeated single char noise
    assert normalize_plate_text("ÄB C123") == "BC123"  # non-ASCII dropped
    assert normalize_plate_text("AB", min_chars=2) == "AB"
    assert normalize_plate_text("ABCDEFGH", max_chars=6) == ""


def _slot_probs(text: str, conf: float = 0.98, alt: dict[int, tuple[str, float]] | None = None) -> np.ndarray:
    """Per-slot softmax with ``conf`` on the intended char and the rest spread evenly."""
    n = len(OCR_ALPHABET)
    probs = np.zeros((10, n), dtype=np.float32)
    for i, ch in enumerate(text.ljust(10, "_")):
        alt_ch, alt_p = (alt or {}).get(i, ("", 0.0))
        rest = max(0.0, 1.0 - conf - alt_p)
        probs[i, :] = rest / (n - (2 if alt_ch else 1))
        probs[i, OCR_ALPHABET.index(ch)] = conf
        if alt_ch:
            probs[i, OCR_ALPHABET.index(alt_ch)] = alt_p
    return probs


def test_decode_plate_slots_top_k_and_confidence():
    cands = decode_plate_slots(_slot_probs("ABC1234", conf=0.98, alt={3: ("I", 0.015)}))
    assert cands[0][0] == "ABC1234"
    assert cands[0][1] == pytest.approx(0.98, abs=1e-3)  # geometric mean of slot probs
    assert any(t == "ABCI234" for t, _ in cands[1:])
    assert all(c1 >= c2 for (_, c1), (_, c2) in zip(cands, cands[1:], strict=False))
    # All-pad output decodes to nothing
    assert decode_plate_slots(_slot_probs("")) == []
    with pytest.raises(ValueError):
        decode_plate_slots(np.zeros((10, 5)))


# ----------------------------------------------------------------------------------------------
# SHA-256 verification (download + load)
# ----------------------------------------------------------------------------------------------


def _spec(payload: bytes, name: str = "m.onnx") -> lpr_mod.LprModelSpec:
    return lpr_mod.LprModelSpec(
        key="t", filename=name, url="https://example.invalid/m.onnx",
        sha256=hashlib.sha256(payload).hexdigest(), size=len(payload), license="MIT", source="t",
    )  # fmt: skip


def test_ensure_lpr_model_atomic_download_and_hash_rejection(tmp_path: Path):
    good = b"onnx-good-bytes"
    spec = _spec(good)
    seen_parts: list[Path] = []

    def bad_download(url: str, dest: Path) -> None:
        seen_parts.append(dest)
        dest.write_bytes(b"tampered")

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_lpr_model(spec, tmp_path, auto_download=True, downloader=bad_download)
    assert seen_parts[0].name == "m.onnx.part"
    assert not (tmp_path / "m.onnx").exists() and not seen_parts[0].exists()

    def good_download(url: str, dest: Path) -> None:
        assert dest.suffix == ".part" and not (tmp_path / "m.onnx").exists()
        dest.write_bytes(good)

    path = ensure_lpr_model(spec, tmp_path, auto_download=True, downloader=good_download)
    assert path.read_bytes() == good and not (tmp_path / "m.onnx.part").exists()

    # Corrupted cached file is re-fetched; without auto_download it is refused.
    path.write_bytes(b"corrupt")
    with pytest.raises(FileNotFoundError):
        ensure_lpr_model(spec, tmp_path, auto_download=False)
    assert not path.exists()


def test_recognizer_reverifies_sha256_before_session_load(tmp_path: Path, monkeypatch):
    cfg = LprConfig(enabled=True, model_dir=str(tmp_path))
    created: list[Path] = []
    rec = LicensePlateRecognizer(cfg, session_factory=lambda p, t: created.append(p))
    swapped = tmp_path / rec.detector_spec.filename
    swapped.write_bytes(b"swapped after the download check")
    monkeypatch.setattr(lpr_mod, "ensure_lpr_model", lambda spec, *a, **k: swapped)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        rec._load_sync()
    assert created == [] and not rec.ready


def test_recognizer_gpu_rebuild_reverifies_sha256(tmp_path: Path, monkeypatch):
    model = tmp_path / "det.onnx"
    model.write_bytes(b"pinned model")
    rec = LicensePlateRecognizer(LprConfig(enabled=True, model_dir=str(tmp_path)))
    spec = dataclasses.replace(
        rec.detector_spec, filename=model.name, sha256=hashlib.sha256(b"pinned model").hexdigest()
    )
    seen: dict[str, Any] = {}
    monkeypatch.setattr(lpr_mod, "ensure_lpr_model", lambda *a, **k: model)
    monkeypatch.setattr(lpr_mod, "create_onnx_session", lambda path, **kw: (seen.update(kw), (None, "CPU"))[1])
    rec._load_verified(spec, label="lpr:detector")
    seen["verify"]()  # the file the session was built from still passes
    model.write_bytes(b"swapped after load")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        seen["verify"]()


def test_pinned_models_are_permissive_and_immutable():
    for spec in [*lpr_mod.PLATE_DETECTORS.values(), *lpr_mod.PLATE_OCR_MODELS.values()]:
        assert spec.license in {"MIT", "Apache-2.0", "BSD-3-Clause"}
        assert len(spec.sha256) == 64 and int(spec.sha256, 16) >= 0
        assert spec.url.startswith("https://")
        if "huggingface.co" in spec.url:
            assert "/resolve/main/" not in spec.url  # commit-pinned
    assert "yolo-v9" not in json.dumps([s.url for s in lpr_mod.PLATE_DETECTORS.values()])


# ----------------------------------------------------------------------------------------------
# Recognizer pipeline with fake ONNX sessions (no model download)
# ----------------------------------------------------------------------------------------------


class _Arg:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeDetSession:
    """Decoded YOLOX output: one plate at the centre of whatever crop it is given."""

    def __init__(self, score: float = 0.9) -> None:
        self.score = score
        self.calls = 0

    def get_inputs(self):
        return [_Arg("images")]

    def run(self, _outs, feeds):
        self.calls += 1
        blob = feeds["images"]
        assert blob.shape == (1, 3, 640, 640) and blob.dtype == np.float32
        # Letterboxed content occupies the top-left; find its extent (pad value 114).
        content = np.argwhere(blob[0, 0] != 114.0)
        h, w = content.max(axis=0) + 1
        out = np.zeros((1, 8400, 6), dtype=np.float32)
        out[0, 0] = [w * 0.5, h * 0.7, w * 0.3, h * 0.15, 1.0, self.score]
        return [out]


class _FakeOcrSession:
    def __init__(self, text: str = "ABC1234", conf: float = 0.98) -> None:
        self.text = text
        self.conf = conf

    def get_inputs(self):
        return [_Arg("input")]

    def run(self, _outs, feeds):
        batch = feeds["input"]
        assert batch.dtype == np.uint8 and batch.shape[1:] == (64, 128, 3)
        probs = np.stack([_slot_probs(self.text, self.conf) for _ in range(batch.shape[0])])
        return [probs, np.zeros((batch.shape[0], 66), dtype=np.float32)]


def _ready_recognizer(text: str = "ABC1234", conf: float = 0.98, **cfg_kw: Any) -> LicensePlateRecognizer:
    rec = LicensePlateRecognizer(LprConfig(enabled=True, min_plate_px=8, **cfg_kw))
    rec._det_session = _FakeDetSession()
    rec._ocr_session = _FakeOcrSession(text, conf)
    return rec


def _frame(w: int = 1280, h: int = 720) -> bytes:
    return _jpeg((w, h), (90, 100, 110))


def test_detect_plates_maps_boxes_back_to_frame_and_reads_text():
    rec = _ready_recognizer()
    region = (0.25, 0.25, 0.75, 0.85)
    dets = rec.detect_plates_in_frame_sync(
        _frame(), [region], timestamp_ms=42, vehicle_tracker_ids=[1001]
    )
    assert len(dets) == 1
    det = dets[0]
    assert det.text == "ABC1234" and det.vehicle_tracker_id == 1001 and det.timestamp_ms == 42
    # Plate centre is inside the vehicle region, mapped to full-frame coordinates
    cx = (det.box_norm[0] + det.box_norm[2]) / 2
    assert region[0] < cx < region[2]
    x, y, w, h = det.box_1000
    assert 0 <= x < 1000 and w > 0 and h > 0
    assert det.crop_jpeg.startswith(b"\xff\xd8")
    assert rec.status()["platesRecognized"] == 1

    # Full-frame fallback (no vehicle regions) has no tracker
    full = rec.detect_plates_in_frame_sync(_frame(), None)
    assert full and full[0].vehicle_tracker_id is None


def test_detect_plates_filters_low_ocr_confidence_and_det_score():
    low_ocr = _ready_recognizer(conf=0.3, min_ocr_confidence=0.65)
    assert low_ocr.detect_plates_in_frame_sync(_frame(), None) == []
    low_det = _ready_recognizer(min_det_score=0.95)
    assert low_det.detect_plates_in_frame_sync(_frame(), None) == []
    tiny = _ready_recognizer()
    tiny.config.min_plate_px = 400
    assert tiny.detect_plates_in_frame_sync(_frame(), None) == []


@pytest.mark.parametrize(
    ("box_px", "kept"),
    [
        ((60, 4, 110, 18), False),  # date crop in a top-left overlay (#419)
        ((900, 704, 950, 716), False),  # bottom overlay
        ((60, 40, 110, 54), True),  # just below the overlay strip
    ],
)
def test_detect_plates_skips_the_camera_overlay_strip(monkeypatch, box_px, kept):
    rec = _ready_recognizer()
    monkeypatch.setattr(rec, "_detect_plates_raw", lambda crop: [(box_px, 0.9)])
    dets = rec.detect_plates_in_frame_sync(_frame(), None)
    assert bool(dets) is kept


async def test_analyze_frames_votes_per_vehicle_and_locks():
    rec = _ready_recognizer()
    frames = [
        (1000 + i, _frame(), [(55, (0.2, 0.2, 0.8, 0.9))]) for i in range(4)
    ]
    result = await rec.analyze_frames(frames)
    assert isinstance(result, PlateEventResult)
    assert [p.text for p in result.plates] == ["ABC1234"]
    assert result.plates[0].vehicle_tracker_id == 55
    # Locked after the first confident read -> remaining frames skipped
    assert result.frames_scanned == 1 and rec._det_session.calls == 1
    assert result.plates[0].candidates[0][0] == "ABC1234"


async def test_analyze_frames_majority_vote_without_lock():
    rec = _ready_recognizer(conf=0.8)
    reads = iter(["ABC1234", "ABC1Z34", "ABC1234"])

    class _Seq(_FakeOcrSession):
        def run(self, outs, feeds):
            self.text = next(reads)
            return super().run(outs, feeds)

    rec._ocr_session = _Seq(conf=0.8)
    frames = [(i, _frame(), [(9, (0.2, 0.2, 0.8, 0.9))]) for i in range(3)]
    result = rec.analyze_frames_sync(frames)
    assert result.frames_scanned == 3
    assert [p.text for p in result.plates] == ["ABC1234"]
    assert result.plates[0].confidence < LPR_LOCK_CONFIDENCE


@pytest.mark.parametrize(
    "second_text,trackers,expected",
    [
        ("ARNSRNG", (None, None), ["ARMSRNG"]),
        ("ARNSRNG", (31, 32), ["ARMSRNG"]),
        ("XYZ9876", (None, None), ["ARMSRNG", "XYZ9876"]),
    ],
    ids=["trackerless_split", "tracker_churn", "occluding_plate"],
)
def test_analyze_frames_merges_similar_reads_at_same_position(monkeypatch, second_text, trackers, expected):
    rec = _ready_recognizer()
    parked = _plate("ARMSRNG", 0.84, trackers[0])
    other = dataclasses.replace(
        _plate(second_text, 0.76, trackers[1]), box_norm=(0.405, 0.56, 0.605, 0.73)
    )
    reads = iter([[parked], [other]])
    monkeypatch.setattr(rec, "detect_plates_in_frame_sync", lambda *args, **kwargs: next(reads))
    roi = (0.2, 0.2, 0.8, 0.9)
    frames = [(None, b"frame", [(tid, roi)] if tid is not None else []) for tid in trackers]

    plates = rec.analyze_frames_sync(frames).plates

    assert [p.text for p in plates] == expected
    if len(expected) == 1:
        assert plates[0].observed_boxes == (parked.box_norm, other.box_norm)


def test_analyze_frames_merged_trackers_use_only_best_read_from_each_frame(monkeypatch):
    rec = _ready_recognizer()
    duplicate = dataclasses.replace(_plate("ARMSRNG", 0.83, 31), crop_jpeg=_jpeg(color=(255, 0, 0)))
    best = dataclasses.replace(_plate("ARNSRNG", 0.86, 32), crop_jpeg=_jpeg(color=(0, 255, 0)))
    next_read = dataclasses.replace(_plate("ARMSRNG", 0.84, 31), crop_jpeg=_jpeg(color=(0, 0, 255)))
    reads = iter([[next_read], [duplicate, best]])
    monkeypatch.setattr(rec, "detect_plates_in_frame_sync", lambda *args, **kwargs: next(reads))
    roi = (0.2, 0.2, 0.8, 0.9)
    frames = [(None, b"frame", [(31, roi), (32, roi)]), (None, b"frame", [(31, roi)])]

    plates = rec.analyze_frames_sync(frames).plates

    expected = lpr_mod.aggregate_plate_reads([next_read, best], rec.plate_formats)
    boxes = (next_read.box_norm, duplicate.box_norm, best.box_norm)
    assert plates == [dataclasses.replace(expected, observed_boxes=boxes)]
    assert plates[0].vote_crops == (best.crop_jpeg, next_read.crop_jpeg)
    assert "vote_crops" not in plates[0].to_dict()


def test_merged_spellings_keep_every_read_position_for_the_stationary_filter(monkeypatch):
    rec = _ready_recognizer()
    plate_filter = StationaryPlateFilter(60)
    anchor = dataclasses.replace(_plate("ABC1234", 0.9, None), box_norm=(0.38, 0.56, 0.58, 0.73))
    plate_filter.record_plates("gate", [anchor], now=0)
    near = dataclasses.replace(_plate("ABC1234", 0.86, None), box_norm=(0.40, 0.56, 0.60, 0.73))
    drifted = dataclasses.replace(_plate("ABX1235", 0.80, None), box_norm=(0.44, 0.56, 0.64, 0.73))
    reads = iter([[near], [drifted]])
    monkeypatch.setattr(rec, "detect_plates_in_frame_sync", lambda *args, **kwargs: next(reads))

    plates = rec.analyze_frames_sync([(None, b"frame", []), (None, b"frame", [])]).plates

    # The outvoted spelling's box is past the anchor, so the plate counts as moved.
    assert [p.text for p in plates] == ["ABC1234"]
    assert plates[0].observed_boxes == (near.box_norm, drifted.box_norm)
    assert plate_filter.filter_plates("gate", plates, now=1) == (plates, [])


def test_analyze_frames_keeps_a_track_with_an_outvoted_far_read_separate(monkeypatch):
    rec = _ready_recognizer()
    parked = _plate("ARMSRNG", 0.8, 1)
    passing = [
        dataclasses.replace(_plate("ARMSRNG", 0.8, 2), box_norm=(0.41, 0.56, 0.61, 0.73)),
        dataclasses.replace(_plate("ARMSRNG", 0.8, 2), box_norm=(0.39, 0.56, 0.59, 0.73)),
        dataclasses.replace(_plate("ARMSRNGX", 0.7, 2), box_norm=(0.70, 0.56, 0.90, 0.73)),
    ]
    reads = iter([[parked], *([read] for read in passing)])
    monkeypatch.setattr(rec, "detect_plates_in_frame_sync", lambda *args, **kwargs: next(reads))
    roi = (0.2, 0.2, 0.95, 0.9)
    frames = [(None, b"frame", [(1, roi)])] + [(None, b"frame", [(2, roi)])] * 3

    plates = rec.analyze_frames_sync(frames).plates

    # Track 2's vote leaves its far read out of observed_boxes, but that read still shows it moved.
    assert sorted(p.vehicle_tracker_id for p in plates) == [1, 2]


def test_collect_vehicle_regions_and_timestamp_selection():
    body = {
        "vehicleMeta": [
            {"ts": 100, "roi": [{"trackerId": 7, "coord": [100, 200, 300, 300], "confidence": 0.6}]},
            {"ts": 200, "roi": [{"trackerId": 7, "coord": [100, 200, 400, 400], "confidence": 0.9}]},
        ],
        "thumbnailMeta": [
            {"ts": 300, "roi": [{"trackerId": 8, "coord": [0, 0, 500, 500], "objectType": "vehicle", "confidence": 0.7}]},
            {"ts": 300, "roi": [{"trackerId": 9, "coord": [0, 0, 100, 500], "objectType": "person", "confidence": 0.99}]},
        ],
    }
    regions = collect_vehicle_regions(body, 0, 1000)
    assert sorted(regions) == [100, 200, 300]
    assert regions[200][0][0] == 7 and regions[200][0][1] == pytest.approx((0.1, 0.2, 0.5, 0.6))
    assert [r[0] for r in regions[300]] == [8]  # person ROI excluded
    assert select_lpr_timestamps(regions, 2) == [200, 300]  # best frame per tracker first
    assert select_lpr_timestamps(regions, 6) == [100, 200, 300]


# ----------------------------------------------------------------------------------------------
# AI Key worker: recognizeKeyFrames -> one multipart POST with ram + lpr + plate JPEGs
# ----------------------------------------------------------------------------------------------


class _Store:
    mac = "02AABBCCDDEE"


class _Vocab:
    def map_event_tags(self, **_: Any) -> list[dict]:
        return []


class _Notifier:
    async def notify(self, **kwargs: Any) -> None:
        return None


class _Vision:
    enabled = True

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def describe(self, images, **kwargs):
        from keystone.vlm import VisionResult

        self.calls.append(kwargs)
        return VisionResult(
            description="Colin's Tesla pulls into the driveway.",
            tags=["car"],
            attributes={"vehicle_color": "gray", "vehicle_type": "sedan"},
        )


class _Embedder:
    async def embed_image_crops(self, image_bytes, regions):
        return [[1.0] + [0.0] * 767 for _ in regions]

    async def embed_text(self, text):
        return [1.0] + [0.0] * 767


class _FakeLpr:
    ready = True
    last_error = None

    def __init__(self, plates: list[PlateDetection]) -> None:
        self.plates = plates
        self.frames: list[Any] = []

    async def analyze_frames(self, frames, **_kw):
        self.frames = list(frames)
        return PlateEventResult(plates=list(self.plates), frames_scanned=len(frames), infer_ms=40)

    async def detect_plates_in_frame(self, image_bytes, vehicle_regions=None, **kw):
        self.frames.append((kw, vehicle_regions))
        return [
            dataclasses.replace(p, vehicle_tracker_id=kw["vehicle_tracker_ids"][0]) for p in self.plates
        ]


def _vehicle_body(ram_type: str = "videoWithRecognition") -> dict[str, Any]:
    return {
        "camera": "gate",
        "event": "evt-lpr-1",
        "start": 1_000_000,
        "end": 1_004_000,
        "keyMoments": [1_001_000],
        "ramType": ram_type,
        "reqUrl": "/internal/aiprocessors/video/export?camera=x&start=1&end=2&format=ubv",
        "vehicleMeta": [
            {"ts": 1_001_000, "roi": [{"trackerId": 12345, "coord": [200, 250, 500, 600], "confidence": 0.9}]}
        ],
    }


def _lpr_worker(
    tmp_path: Path,
    plates: list[PlateDetection],
    *,
    native: bool = True,
    stationary_cooldown_seconds: int = 3600,
    openai_url: str | None = None,
):
    config = Config(state_dir=tmp_path / "state")
    config.embeddings.enabled = False
    config.lpr.enabled = True
    config.lpr.native_protect = native
    config.lpr.stationary_cooldown_seconds = stationary_cooldown_seconds
    if openai_url is not None:
        config.lpr.reader = "openai"
        config.lpr.openai_base_url = openai_url
        config.lpr.openai_model = "test-vision"
    config.vehicles = {"ABC1234": "Colin's Tesla"}
    config.resolve_defaults()
    fake = _FakeLpr(plates)
    vision = _Vision()
    worker = WorkerService(
        config, _Store(), vision, _Embedder(), _Vocab(), _Notifier(),  # type: ignore[arg-type]
        client_ssl_context=None, media_fingerprint="", lpr=fake,  # type: ignore[arg-type]
    )

    async def fake_fetch(url):
        return b"mp4"

    async def fake_extract(mp4, offset, *, max_side=None):
        return _jpeg((320, 180))

    worker._fetch_bytes = fake_fetch  # type: ignore[method-assign]
    worker._extract_frame = fake_extract  # type: ignore[method-assign]
    return worker, fake, vision


@pytest.fixture
async def lpr_callback_server():
    received: list[dict[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        parts: dict[str, Any] = {}
        reader = await request.multipart()
        while (part := await reader.next()) is not None:
            data = await part.read()
            parts[part.name] = {
                "filename": part.filename,
                "type": part.headers.get("Content-Type"),
                "data": bytes(data),
            }
        received.append({"path": request.path, "parts": parts})
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/internal/aiprocessors/recognize-anything", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    host, port = runner.addresses[0]
    try:
        yield f"http://{host}:{port}/internal/aiprocessors/recognize-anything", received
    finally:
        await runner.cleanup()


@pytest.fixture
async def openai_plate_server():
    requests = []
    answer = None

    async def handler(request):
        payload = await request.json()
        requests.append((request.headers.get("Authorization"), payload))
        if request.path == "/fixture/chat/completions":
            return web.Response(status=404)
        assert answer is not None
        outcome = await answer(payload)
        if isinstance(outcome, web.Response):
            return outcome
        return web.json_response({"choices": [{"message": {"content": outcome}}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    app.router.add_post("/fixture/chat/completions", handler)
    app.router.add_post("/fixture/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    host, port = runner.addresses[0]

    def serve(reply):
        nonlocal answer
        answer = reply
        return f"http://{host}:{port}/v1", requests

    try:
        yield serve
    finally:
        await runner.cleanup()


def _reader_image(payload):
    images = [
        part["image_url"]["url"]
        for message in payload["messages"]
        if isinstance(message["content"], list)
        for part in message["content"] if part["type"] == "image_url"
    ]
    [image] = images
    prefix, encoded = image.split(",", 1)
    return prefix.removeprefix("data:").removesuffix(";base64"), base64.b64decode(encoded, validate=True)


@pytest.mark.parametrize(
    ("replies", "expected", "outcome", "errors"),
    [
        (['```json\n{"plate":"abc-1234"}\n```', '{"plate":"ABC1234"}'], "ABC1234", "corrected", 0),
        (['{"plate":null}', '{"plate":1234}'], None, "unreadable", 0),
        (['{"plate":"ABC1234"}', '{"plate":"XYZ9876"}'], None, "conflict", 0),
        (['{"plate":"ABC1234"}', 500], "ABC1234", "corrected", 1),
        ([500, 500], "ABC1Z34", "fallback", 2),
        (['{"plate":"x"}', 500], None, "unreadable", 1),
    ],
)
async def test_openai_plate_reader_outcomes(
    openai_plate_server, caplog, replies, expected, outcome, errors,
):
    crops = tuple(_jpeg((160, 48), color=c) for c in ((230, 0, 0), (0, 230, 0), (0, 0, 230)))
    plate = dataclasses.replace(_plate("ABC1Z34", 0.8, 12345), crop_jpeg=crops[0], vote_crops=crops)
    both_arrived = asyncio.Event()
    arrived = set()

    async def answer(payload):
        _, crop = _reader_image(payload)
        arrived.add(crop)
        if len(arrived) == 2:
            both_arrived.set()
        await asyncio.wait_for(both_arrived.wait(), 2)
        reply = replies[crops.index(crop)]
        if isinstance(reply, int):
            return web.Response(status=reply, text="provider echo of fixture-api-key")
        return reply

    url, requests = openai_plate_server(answer)
    reader = OpenAIPlateReader(LprConfig(
        reader="openai", openai_base_url=url, openai_model="test-vision",
        openai_api_key="fixture-api-key", openai_max_crops=2, openai_timeout_seconds=3,
        min_plate_chars=6, max_plate_chars=8,
    ))
    try:
        with caplog.at_level(logging.INFO, logger="keystone.lpr_reader"):
            result = await reader.read(plate)
    finally:
        await reader.close()

    assert (result.text if result else None) == expected
    if outcome == "corrected":
        assert "corrected ABC1Z34 -> ABC1234" in caplog.text
        assert result.candidates[:2] == [("ABC1234", 0.8), ("ABC1Z34", 0.8)]
        assert dataclasses.replace(result, text=plate.text, candidates=plate.candidates) == plate
    if outcome == "fallback":
        assert result is plate
        assert any(r.levelno == logging.WARNING and "HTTP 500" in r.message for r in caplog.records)
    assert sum(r.levelno == logging.INFO and outcome in r.message for r in caplog.records) == 1
    assert "fixture-api-key" not in caplog.text
    assert reader.status() == {
        "reader": "openai", "openaiModel": "test-vision", "openaiRequests": 2,
        "openaiErrors": errors, "openaiLastError": "HTTP 500" if errors else None,
        "openaiOutcomes": {outcome: 1},
    }
    assert {_reader_image(payload) for _, payload in requests} == {("image/jpeg", c) for c in crops[:2]}
    for authorization, payload in requests:
        assert authorization == "Bearer fixture-api-key"
        assert payload["model"] == "test-vision"
        assert payload["max_tokens"] == 1024
        assert payload["temperature"] == 0
        assert payload["response_format"] == {"type": "json_object"}
        assert any("plate" in m["content"] for m in payload["messages"] if isinstance(m["content"], str))


@pytest.mark.parametrize("use_fallback", [False, True], ids=["direct", "fallback"])
async def test_openai_plate_reader_reuses_successful_parameters(openai_plate_server, use_fallback):
    async def answer(payload):
        for param in ("max_tokens", "temperature", "response_format"):
            if param in payload:
                return web.json_response({"error": {"param": param}}, status=400)
        return '{"plate":"ABC1234"}'

    url, requests = openai_plate_server(answer)
    if use_fallback:
        url = url.removesuffix("/v1") + "/fixture"
    plate = dataclasses.replace(_plate("ABC1234", 0.8, 12345), crop_jpeg=_jpeg((160, 48)))
    second_crop = dataclasses.replace(plate, crop_jpeg=_jpeg((160, 48), color=(0, 230, 0)))
    reader = OpenAIPlateReader(LprConfig(openai_base_url=url, openai_model="test-vision"))
    try:
        assert await reader.read(plate) is plate
        first_request_count = len(requests)
        assert first_request_count == (5 if use_fallback else 4)
        assert await reader.read(second_crop) is second_crop
    finally:
        await reader.close()
    assert len(requests) == first_request_count + 1
    assert all(auth is None for auth, _ in requests)
    first_payloads = [payload for _, payload in requests[:first_request_count]]
    assert all(_reader_image(payload) == ("image/jpeg", plate.crop_jpeg) for payload in first_payloads)
    assert first_payloads[-3]["max_completion_tokens"] == first_payloads[0]["max_tokens"]
    assert "temperature" not in first_payloads[-2]
    assert "response_format" not in first_payloads[-1]
    second_payload = requests[-1][1]
    assert _reader_image(second_payload) == ("image/jpeg", second_crop.crop_jpeg)
    assert second_payload["max_completion_tokens"] == first_payloads[-1]["max_completion_tokens"]
    assert not {"max_tokens", "temperature", "response_format"} & second_payload.keys()
    assert reader.status()["openaiRequests"] == first_request_count + 1
    assert reader.status()["openaiErrors"] == 0


async def test_openai_plate_reader_upscales_small_crops(openai_plate_server):
    async def answer(_payload):
        return '{"plate":"ABC1234"}'

    url, requests = openai_plate_server(answer)
    small, large = _jpeg((64, 32)), _jpeg((160, 48))
    plate = dataclasses.replace(_plate("ABC1234", 0.8, 12345), crop_jpeg=small, vote_crops=(small, large))
    reader = OpenAIPlateReader(LprConfig(openai_base_url=url, openai_model="test-vision", openai_max_crops=2))
    try:
        assert await reader.read(plate) is plate
    finally:
        await reader.close()
    sent = dict(_reader_image(payload) for _, payload in requests)
    assert sent.keys() == {"image/jpeg", "image/png"}
    assert sent["image/jpeg"] == large
    with Image.open(io.BytesIO(sent["image/png"])) as image:
        assert (image.format, image.size) == ("PNG", (192, 96))


async def test_openai_plate_reader_treats_cut_off_answers_as_errors(openai_plate_server, caplog):
    async def answer(_payload):
        return web.json_response({
            "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
            "usage": {"completion_tokens_details": {"reasoning_tokens": 1024}},
        })

    url, requests = openai_plate_server(answer)
    crops = tuple(_jpeg((160, 48), color=c) for c in ((230, 0, 0), (0, 230, 0)))
    plate = dataclasses.replace(_plate("ABC1234", 0.8, 12345), crop_jpeg=crops[0], vote_crops=crops)
    reader = OpenAIPlateReader(LprConfig(openai_base_url=url, openai_model="test-vision", openai_max_crops=2))
    try:
        assert await reader.read(plate) is plate
    finally:
        await reader.close()
    assert len(requests) == 2
    status = reader.status()
    assert status["openaiErrors"] == 2 and status["openaiOutcomes"] == {"fallback": 1}
    assert status["openaiLastError"] == "model used all 1024 output tokens before answering"
    assert "keeping local read" in caplog.text


async def test_openai_plate_reader_timeout_keeps_local_read(openai_plate_server, caplog):
    release = asyncio.Event()

    async def answer(_payload):
        await release.wait()
        return '{"plate":null}'

    url, requests = openai_plate_server(answer)
    plate = _plate("ABC1234", 0.8, 12345)
    reader = OpenAIPlateReader(LprConfig(
        openai_base_url=url, openai_model="test-vision", openai_timeout_seconds=0.2,
    ))
    try:
        assert await reader.read(plate) is plate
    finally:
        release.set()
        await reader.close()
    assert len(requests) == 1
    assert reader.status()["openaiLastError"] == "request timed out"
    assert "keeping local read" in caplog.text


async def test_openai_plate_reader_reports_provider_error_message(openai_plate_server, caplog):
    async def answer(_payload):
        message = "The model `missing-vision` does not exist. Key fixture-api-key was used."
        return web.json_response({"error": {"message": message}}, status=404)

    url, requests = openai_plate_server(answer)
    plate = _plate("ABC1234", 0.8, 12345)
    reader = OpenAIPlateReader(LprConfig(
        openai_base_url=url, openai_model="missing-vision", openai_api_key="fixture-api-key",
    ))
    try:
        assert await reader.read(plate) is plate
    finally:
        await reader.close()
    expected = "HTTP 404: The model `missing-vision` does not exist. Key [redacted] was used."
    assert len(requests) == 1
    assert reader.status()["openaiLastError"] == expected
    assert expected in caplog.text and "fixture-api-key" not in caplog.text


@pytest.mark.parametrize("model_plate", ["XYZ9876", None], ids=["corrected", "dropped"])
async def test_openai_plate_reader_records_stationary_reads(
    tmp_path, lpr_callback_server, openai_plate_server, model_plate,
):
    async def answer(_payload):
        return json.dumps({"plate": model_plate})

    base, requests = openai_plate_server(answer)
    url, callbacks = lpr_callback_server
    local = _plate("ABC1Z34", 0.9, 12345)
    worker, _, vision = _lpr_worker(tmp_path, [local], openai_url=base)
    worker.config.vehicles["XYZ9876"] = "Known Car"
    ineligible = _vehicle_body("video")
    ineligible["roiMeta"] = ineligible.pop("vehicleMeta")
    ineligible["roiMeta"][0]["roi"][0]["objectType"] = "vehicle"

    assert worker.lpr_reader is not None
    worker.lpr_reader.start()
    reader_session = worker.lpr_reader._session
    assert reader_session is not None and not reader_session.closed
    try:
        async with aiohttp.ClientSession() as session:
            worker._session = session
            await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", ineligible, url, 0.0, 1e12))
            assert not requests
            for seq in (1, 2):
                eligible = {**_vehicle_body(), "event": f"eligible-{seq}"}
                await worker._run_recognize_keyframes(_QueuedJob(2, seq, "recognizeKeyFrames", eligible, url, 0.0, 1e12))
    finally:
        await worker.stop()

    assert reader_session.closed
    assert len(requests) == 1
    assert set(callbacks[0]["parts"]) == set(callbacks[2]["parts"]) == {"ram"}
    assert worker._stationary_plates.is_stationary("gate", local)
    assert vision.calls[-1]["vehicles"] == []
    assert worker.recent_events[0]["identities"] == []
    if model_plate is None:
        assert set(callbacks[1]["parts"]) == {"ram"}
        assert vision.calls[1]["vehicles"] == []
        assert worker.recent_events[1]["identities"] == []
    else:
        lpr = json.loads(callbacks[1]["parts"]["lpr"]["data"])
        validate_lpr_inference_schema(lpr)
        assert lpr["lprAttrs"]["12345"]["matchedName"] == model_plate
        assert worker._stationary_plates.is_stationary("gate", dataclasses.replace(local, text=model_plate))
        assert vision.calls[1]["vehicles"] == [f"Known Car (vehicle identified by license plate {model_plate})"]
        assert worker.recent_events[1]["identities"][0]["plate"] == model_plate


async def test_openai_plate_reader_keeps_local_reads_when_job_time_runs_out(
    tmp_path, lpr_callback_server, openai_plate_server, caplog,
):
    release = asyncio.Event()

    async def answer(_payload):
        await release.wait()
        return '{"plate":"XYZ9876"}'

    base, requests = openai_plate_server(answer)
    url, callbacks = lpr_callback_server
    worker, _, _ = _lpr_worker(tmp_path, [_plate("ABC1234", 0.9, 12345)], openai_url=base)
    deadline = time.monotonic() + _PLATE_READER_HEADROOM_S + 0.3
    try:
        async with aiohttp.ClientSession() as session:
            worker._session = session
            started = time.monotonic()
            await worker._run_recognize_keyframes(
                _QueuedJob(2, 0, "recognizeKeyFrames", _vehicle_body(), url, 0.0, deadline)
            )
            elapsed = time.monotonic() - started
    finally:
        release.set()
        await worker.stop()

    assert requests and elapsed < 5
    assert "ran out of time" in caplog.text
    lpr = json.loads(callbacks[0]["parts"]["lpr"]["data"])
    assert lpr["lprAttrs"]["12345"]["matchedName"] == "ABC1234"


async def test_recognize_keyframes_uploads_ram_lpr_and_plate_crops_in_one_post(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, lpr_callback_server,
):
    caplog.set_level(logging.DEBUG, logger="keystone.worker")
    url, received = lpr_callback_server
    worker, fake, vision = _lpr_worker(tmp_path, [_plate("ABC1234", 0.93, 12345)])
    async with aiohttp.ClientSession() as session:
        worker._session = session
        job = _QueuedJob(2, 0, "recognizeKeyFrames", _vehicle_body(), url, 0.0, 1e12)
        await worker._run_recognize_keyframes(job)

    assert len(received) == 1, "ram + lpr + crops must arrive in a single POST"
    parts = received[0]["parts"]
    assert set(parts) == {"ram", "lpr", "920001"}
    assert parts["ram"]["filename"] == "description.json"
    assert parts["lpr"]["filename"] == "lpr.json" and parts["lpr"]["type"] == "application/json"
    assert parts["920001"]["type"] == "image/jpeg" and parts["920001"]["data"].startswith(b"\xff\xd8")
    ram = json.loads(parts["ram"]["data"])
    lpr = json.loads(parts["lpr"]["data"])
    assert ram["eventId"] == lpr["eventId"] == "evt-lpr-1"
    assert ram["cameraId"] == lpr["cameraId"] == "gate"
    assert [
        message
        for logger, level, message in caplog.record_tuples
        if logger == "keystone.worker" and level == logging.DEBUG and message.startswith("LPR callback ")
    ] == [f"LPR callback event=evt-lpr-1 cam=gate payload={parts['lpr']['data'].decode()}"]
    validate_lpr_inference_schema(lpr)
    assert lpr["lprAttrs"]["12345"]["matchedName"] == "ABC1234"
    assert lpr["lprAttrs"]["12345"]["objectType"] == "vehicle"
    # Lone vehicle -> VLM colour/type attached to the vehicle tracker only
    assert lpr["lprAttrs"]["12345"]["color"] == {"val": "gray", "confidence": 75}
    assert lpr["lprAttrs"]["12345"]["vehicleType"] == {"val": "car", "confidence": 75}
    assert lpr["lprAttrs"]["920001"]["objectType"] == "licensePlate"
    assert lpr["lprAttrs"]["920001"]["confidence"] == 93
    # LPR scanned the vehicle region, and the known plate named the VLM subject
    assert fake.frames[0][2] == [(12345, pytest.approx((0.2, 0.25, 0.7, 0.85)))]
    assert vision.calls[0]["people"] == []
    assert vision.calls[0]["vehicles"] == ["Colin's Tesla (vehicle identified by license plate ABC1234)"]
    assert worker.status()["lprUploads"] == 1
    assert worker.recent_events[0]["identities"][0] == {
        "name": "Colin's Tesla", "source": "lpr", "kind": "vehicle", "plate": "ABC1234", "similarity": 0.93,
    }  # fmt: skip


@pytest.mark.parametrize(
    "case,cooldown,expected_plates",
    [("repeat", 3600, []), ("visitor", 3600, ["VIS789"]), ("moved", 3600, ["ABC1234"]), ("repeat", 0, ["ABC1234"])],
    ids=["stationary", "parked_and_visitor", "moved", "disabled"],
)
async def test_recognize_keyframes_filters_stationary_plates(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, lpr_callback_server, case, cooldown, expected_plates,
):
    caplog.set_level(logging.DEBUG, logger="keystone.worker")
    parked = _plate("ABC1234", 0.93, 12345)
    worker, recognizer, vision = _lpr_worker(tmp_path, [parked], stationary_cooldown_seconds=cooldown)
    url, received = lpr_callback_server
    first, second = _vehicle_body(), _vehicle_body()
    second_event = first["event"] + "-next"
    for key in ("start", "end"):
        second[key] += 5_000
    second["keyMoments"] = [second["start"] + 1_000]
    second["vehicleMeta"][0]["ts"] = second["keyMoments"][0]
    second["event"] = second_event
    next_reads = [dataclasses.replace(parked, timestamp_ms=second["keyMoments"][0])]
    if case == "visitor":
        next_reads.append(_plate("VIS789", 0.93, 12346, ts=second["keyMoments"][0]))
    if case == "moved":
        next_reads[0] = dataclasses.replace(
            next_reads[0], box_norm=(0.7, 0.56, 0.9, 0.73), box_1000=(700, 560, 200, 170),
        )

    async with aiohttp.ClientSession() as session:
        worker._session = session
        await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", first, url, 0.0, 1e12))
        recognizer.plates = next_reads
        await worker._run_recognize_keyframes(_QueuedJob(2, 1, "recognizeKeyFrames", second, url, 0.0, 1e12))

    assert len(received) == 2
    assert set(received[0]["parts"]) == {"ram", "lpr", "920001"}
    assert json.loads(received[0]["parts"]["lpr"]["data"])["lprSnapshots"][0]["smartDetectSnapshotName"] == "ABC1234"
    parts = received[1]["parts"]
    assert json.loads(parts["ram"]["data"])["eventId"] == second_event
    if expected_plates:
        assert set(parts) == {"ram", "lpr", "920001"}
        lpr = json.loads(parts["lpr"]["data"])
        validate_lpr_inference_schema(lpr)
        assert [snap["smartDetectSnapshotName"] for snap in lpr["lprSnapshots"]] == expected_plates
        assert {attrs["matchedName"] for attrs in lpr["lprAttrs"].values()} == set(expected_plates)
        if case == "visitor":
            assert "color" not in lpr["lprAttrs"]["12346"]
            assert "vehicleType" not in lpr["lprAttrs"]["12346"]
        elif case == "moved":
            assert lpr["lprAttrs"]["12345"]["color"] == {"val": "gray", "confidence": 75}
            assert lpr["lprAttrs"]["12345"]["vehicleType"] == {"val": "car", "confidence": 75}
    else:
        assert set(parts) == {"ram"}

    prompt_labels = {
        "ABC1234": "Colin's Tesla (vehicle identified by license plate ABC1234)",
        "VIS789": "the vehicle with license plate VIS789 (read by license plate recognition)",
    }
    assert vision.calls[-1]["people"] == []
    assert vision.calls[-1]["vehicles"] == [prompt_labels[plate] for plate in expected_plates]
    recent = worker.recent_events[0]
    assert [identity["plate"] for identity in recent["identities"]] == expected_plates
    assert [entry["plate"] for entry in recent["plates"]["plates"]] == expected_plates
    assert worker.status()["lprEvents"] == 2
    assert worker.status()["lprPlates"] == 1 + len(expected_plates)
    assert worker.status()["lprUploads"] == 1 + bool(expected_plates)
    if cooldown and case != "moved":
        assert f"LPR suppressed stationary event={second_event} cam=gate plates=['ABC1234:0.93']" in caplog.messages


@pytest.mark.parametrize(
    "enabled, key, raw, changes, skip",
    [
        (False, "matchedName", "ABC1234", {}, False),
        (True, "matchedName", "ABC1234", {}, True),
        (True, "plateName", "ABC1234", {"trackerId": "12345"}, True),
        (True, "licensePlateName", "ABC1234", {}, True),
        (True, "groupName", "ABC1234", {}, False),
        (True, "faceName", "ABC1234", {}, False),
        (True, "matchedName", "abc-1234", {}, False),
        (True, "matchedName", " ABC1234 ", {}, False),
        (True, "matchedName", "Parked van", {}, False),
        (True, "matchedName", "ABC1234", {"coord": None}, False),
        (True, "matchedName", "ABC1234", {"coord": [200, 250, 500, math.nan]}, False),
        (True, "matchedName", "ABC1234", {"coord": [200, 250, 500, 1000]}, False),
        (True, "matchedName", "ABC1234", {"coord": [200, 250, 500, 400]}, False),
        (True, "matchedName", "ABC1234", {"objectType": "person"}, False),
        (True, "matchedName", "ABC1234", {"trackerID": 77}, False),
        (True, "matchedName", "ABC1234", {"trackerId": 12346}, False),
        (True, "matchedName", "ABC1234", {"trackerId": None}, False),
        (True, "matchedName", "ABC1234", {"trackerId": True}, False),
    ],
)
async def test_stationary_protect_name(
    tmp_path, lpr_callback_server, caplog, enabled, key, raw, changes, skip,
):
    caplog.set_level(logging.DEBUG, logger="keystone.worker")
    body = _vehicle_body()
    parked = _plate("ABC1234", 0.93, 12345, body["vehicleMeta"][0]["ts"])
    worker, _, vision = _lpr_worker(tmp_path, [parked], native=False)
    worker.config.vehicles[parked.text] = "Parked van"
    worker.config.lpr.stationary_apply_to_protect = enabled
    url, _ = lpr_callback_server
    rois = body["vehicleMeta"][0]["roi"]
    async with aiohttp.ClientSession() as session:
        worker._session = session
        await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", body, url, 0.0, 1e12))
        body["event"] = "repeat"
        named = {**rois[0], **changes}
        fields = named if key == "plateName" else named.setdefault("attributes", {})
        fields[key] = raw
        rois.append(named)
        await worker._run_recognize_keyframes(_QueuedJob(2, 1, "recognizeKeyFrames", body, url, 0.0, 1e12))

    recent = worker.recent_events[0]
    assert recent["plates"]["plates"] == []
    expected = {"name": worker.config.vehicles[parked.text], "kind": "vehicle", "source": "protect"}
    assert recent["identities"] == ([] if skip else [expected])
    assert bool(vision.calls[-1]["vehicles"]) is not skip
    lines = [msg for msg in caplog.messages if msg.startswith("Protect vehicle ROI")]
    if key in ("faceName", "groupName"):
        assert not lines
    else:
        assert len(lines) == 1
        assert f"local_suppressed={raw == parked.text}" in lines[0]


@pytest.mark.parametrize("conflict", ["other_roi", "kept_read", "kept_tracker", "person"])
async def test_stationary_protect_preserves_independent_evidence(
    tmp_path, lpr_callback_server, named_parked_vehicle, conflict,
):
    body, parked = named_parked_vehicle
    worker, recognizer, _ = _lpr_worker(tmp_path, [parked], native=False)
    worker.config.lpr.stationary_apply_to_protect = True
    url, _ = lpr_callback_server
    rois = body["vehicleMeta"][0]["roi"]
    async with aiohttp.ClientSession() as session:
        worker._session = session
        await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", body, url, 0.0, 1e12))
        assert worker.recent_events[0]["identities"][0]["source"] == "protect"
        body["event"] = "repeat"
        if conflict == "other_roi":
            rois.append({**rois[0], "coord": [0, 0, 100, 100], "trackerId": 77})
        elif conflict == "kept_tracker":
            recognizer.plates.append(_plate("VIS789", 0.93, 12345))
        elif conflict == "kept_read":
            recognizer.plates.append(dataclasses.replace(
                parked, vehicle_tracker_id=77, box_norm=(0.1, 0.1, 0.2, 0.2), box_1000=(100, 100, 100, 100),
            ))
        else:
            body["personMeta"] = [{"ts": 1_001_000, "roi": {**rois[0], "objectType": "person"}}]
        await worker._run_recognize_keyframes(_QueuedJob(2, 1, "recognizeKeyFrames", body, url, 0.0, 1e12))

    identities = worker.recent_events[0]["identities"]
    if conflict == "person":
        assert identities == [{"name": "ABC1234", "source": "protect"}]
    else:
        assert identities[0] == {
            "name": worker.config.vehicles[parked.text], "kind": "vehicle", "source": "protect",
        }


@pytest.fixture
def named_parked_vehicle():
    body = _vehicle_body()
    first = body["vehicleMeta"][0]
    roi = first["roi"][0]
    parked = _plate("ABC1234", 0.93, roi["trackerId"], ts=first["ts"])
    roi["matchedName"] = parked.text
    return body, parked


async def _run_stationary_protect_event(worker, body, parked, url, *, enabled=True):
    worker.config.lpr.stationary_apply_to_protect = enabled
    worker._stationary_plates.record_plates(body["camera"], [parked])
    if worker.lpr_reader is not None:
        worker.lpr_reader.start()
    try:
        async with aiohttp.ClientSession() as session:
            worker._session = session
            await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", body, url, 0.0, 1e12))
    finally:
        await worker.stop()


def _assert_parked_identity(worker, vision, parked, keep):
    assert worker.recent_events[0]["plates"]["plates"] == []
    name = worker.config.vehicles[parked.text]
    identity = {"name": name, "kind": "vehicle", "source": "protect"}
    label = f"{name} (vehicle identified by UniFi Protect license plate)"
    assert (worker.recent_events[0]["identities"], vision.calls[-1]["vehicles"]) == (
        ([identity], [label]) if keep else ([], [])
    )


def _plate_at(plate, coord, **changes):
    return dataclasses.replace(
        plate, box_norm=worker_mod._pad_xywh_1000(coord, margin=0), box_1000=tuple(coord), **changes,
    )


@pytest.mark.parametrize(
    "case, offset, coord, keep",
    [
        ("pullout", 2000, [750, 250, 200, 600], True),
        ("unsampled", 2000, [300, 250, 500, 600], True),
        ("same_timestamp", 0, [750, 250, 200, 600], True),
        ("stationary", 2000, [205, 250, 500, 600], False),
        ("unrelated", 2000, [750, 250, 200, 600], False),
    ],
)
async def test_stationary_protect_vehicle_motion(
    tmp_path, lpr_callback_server, named_parked_vehicle, case, offset, coord, keep,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    later = {"trackerId": parked.vehicle_tracker_id, "coord": coord, "confidence": 0.5}
    if case == "unrelated":
        later["trackerId"] = 77
        first["roi"].append({**later, "coord": [0, 250, 150, 600]})
    if case == "unsampled":
        later["matchedName"] = parked.text
    body["vehicleMeta"].append({"ts": first["ts"] + offset, "roi": [later]})

    worker, recognizer, vision = _lpr_worker(tmp_path, [parked])
    worker.config.lpr.max_frames = 1 if case == "unsampled" else 2
    await _run_stationary_protect_event(worker, body, parked, lpr_callback_server[0])

    expected_ts = [first["ts"]]
    if offset and case != "unsampled":
        expected_ts.append(first["ts"] + offset)
    assert [ts for ts, _, _ in recognizer.frames] == expected_ts
    _assert_parked_identity(worker, vision, parked, keep)


@pytest.mark.parametrize("edge,bound", [(0, 0.2), (1, 0.25), (2, 0.7), (3, 0.85)])
@pytest.mark.parametrize("overflow", [False, True])
async def test_stationary_protect_containment(
    tmp_path, lpr_callback_server, named_parked_vehicle, edge, bound, overflow,
):
    body, parked = named_parked_vehicle
    box = list(parked.box_norm)
    box[edge] = bound
    if overflow:
        box[edge] += 0.0004 if edge >= 2 else -0.0004
    parked = dataclasses.replace(parked, box_norm=tuple(box), box_1000=lpr_mod._box_to_1000(box))
    worker, _, vision = _lpr_worker(tmp_path, [parked])
    await _run_stationary_protect_event(worker, body, parked, lpr_callback_server[0])
    _assert_parked_identity(worker, vision, parked, overflow)


@pytest.mark.parametrize(
    "case,roi_fields,keep",
    [
        ("missing_time", {"name": " vehicle "}, True),
        ("string_time", {"attributes": {"objectType": " Vehicle "}}, True),
        ("jitter", {"objectType": "Vehicle", "coord": [205, 250, 500, 600]}, False),
        ("endpoints", {"objectType": "vehicle"}, True),
        ("other_kind", {"objectType": "person"}, False),
        ("mixed_types", {"objectType": "person", "attributes": {"objectType": "vehicle"}}, True),
        ("name_fallback", {"name": "person"}, True),
        ("aliases", {"objectType": "vehicle", "trackerId": 77}, True),
        ("bad_geometry", {"objectType": "vehicle", "coord": [200, 250, 970, 600]}, True),
        ("unattributed", {"objectType": "vehicle", "trackerId": None}, True),
        ("other_gap", {"objectType": "vehicle", "trackerId": 77, "coord": None}, False),
        ("entry_overflow", {"objectType": "vehicle"}, True),
        ("region_overflow", {"objectType": "vehicle"}, True),
    ],
)
async def test_stationary_protect_evidence(
    tmp_path, lpr_callback_server, named_parked_vehicle, case, roi_fields, keep,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    named = first["roi"][0]
    other = {"trackerId": parked.vehicle_tracker_id, "coord": [340, 250, 500, 600], **roi_fields}
    entry = {"roi": [other]}
    body["roiMeta"] = [entry]
    if case == "string_time":
        entry["ts"] = str(first["ts"])
    elif case == "jitter":
        named["objectType"] = " VEHICLE "
    elif case == "endpoints":
        entry["roi"] = [{**other, "coord": [x, 250, 500, 600]} for x in (170, 230)]
    elif case == "name_fallback":
        named.update(roi_fields)
        body.pop("roiMeta")
    elif case == "aliases":
        other["trackerID"] = parked.vehicle_tracker_id
    elif case == "entry_overflow":
        body["roiMeta"] = [{"roi": []}] * 256 + [entry]
    elif case == "region_overflow":
        entry["roi"] = [{**other, "coord": named["coord"]}] * 64 + [other]

    worker, recognizer, vision = _lpr_worker(tmp_path, [parked])
    await _run_stationary_protect_event(worker, body, parked, lpr_callback_server[0])
    assert [ts for ts, _, _ in recognizer.frames] == [first["ts"]]
    _assert_parked_identity(worker, vision, parked, keep)


@pytest.mark.parametrize(
    "kind", [{"objectType": " Vehicle "}, {"attributes": {"objectType": " VEHICLE "}}, {"name": "vehicle"}],
)
@pytest.mark.parametrize("source", ["roiMeta", "thumbnailMeta", "vehicleMeta"])
@pytest.mark.parametrize(
    "changes, keep",
    [
        pytest.param({}, False, id="parked"),
        pytest.param({"coord": [340, 250, 500, 600]}, True, id="moving"),
        pytest.param({"coord": None}, True, id="missing_box"),
    ],
)
async def test_stationary_protect_normalized_vehicle_name(
    tmp_path, lpr_callback_server, named_parked_vehicle, kind, source, changes, keep,
):
    body, parked = named_parked_vehicle
    roi = body["vehicleMeta"][0]["roi"][0]
    body.setdefault(source, []).append({"roi": [{**roi, **kind, **changes}]})
    del roi["matchedName"]
    worker, _, vision = _lpr_worker(tmp_path, [parked])
    await _run_stationary_protect_event(worker, body, parked, lpr_callback_server[0])
    _assert_parked_identity(worker, vision, parked, keep)
    assert vision.calls[-1]["people"] == []


@pytest.mark.parametrize(
    "enabled, changes",
    [
        (False, {}),
        (True, {"trackerId": 77}),
        (True, {"matchedName": "abc1234"}),
    ],
)
def test_stationary_protect_unmatched_normalized_name(caplog, named_parked_vehicle, enabled, changes):
    caplog.set_level(logging.DEBUG, logger="keystone.worker")
    body, parked = named_parked_vehicle
    body["roiMeta"] = body.pop("vehicleMeta")
    named = body["roiMeta"][0]["roi"][0]
    named.update(name="vehicle", **changes)
    skip = worker_mod._protect_vehicle_name_filter(
        body, PlateEventResult(suppressed_plates=[parked]), enabled=enabled,
        dropped_plates=[], local_plate_aliases=[],
    )
    identities = extract_native_identities(
        body, known_vehicles={parked.text: "Parked van"}, skip_vehicle_name=skip,
    )
    assert [i.to_dict() for i in identities] == [{"name": named["matchedName"], "source": "protect"}]


@pytest.mark.parametrize("overlap", [True, False], ids=["duplicate_detection", "merged_reads"])
async def test_stationary_protect_ambiguous_trackers(
    tmp_path, lpr_callback_server, named_parked_vehicle, overlap,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    worker, _, vision = _lpr_worker(tmp_path, [])
    worker.lpr = _ready_recognizer()
    worker.config.lpr.stationary_apply_to_protect = True
    url, _ = lpr_callback_server
    async with aiohttp.ClientSession() as session:
        worker._session = session
        await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", body, url, 0.0, 1e12))
        assert len(worker.recent_events[0]["plates"]["plates"]) == 1
        body["event"] = "repeat"
        other = {"trackerId": 77, "coord": first["roi"][0]["coord"]}
        if overlap:
            first["roi"].append(other)
        else:
            body["vehicleMeta"].append({"ts": first["ts"] + 1000, "roi": [other]})
        await worker._run_recognize_keyframes(_QueuedJob(2, 1, "recognizeKeyFrames", body, url, 0.0, 1e12))
    await worker.stop()
    assert worker.lpr._det_session.calls == 3
    assert worker.recent_events[0]["plates"]["detections"] == (1 if overlap else 2)
    _assert_parked_identity(worker, vision, parked, True)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("offset", [0, 30])
async def test_stationary_protect_shared_read_loses_frame_vote(
    tmp_path, lpr_callback_server, named_parked_vehicle, monkeypatch, native, reverse, offset,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    tid = parked.vehicle_tracker_id
    other = tid - 1 if reverse else tid + 1
    ts = first["ts"] + 1000
    # The second crop overlaps the plate but doesn't fully contain it. Both detectors saw it.
    body["vehicleMeta"].append({"ts": ts, "roi": [
        {"trackerId": tid, "coord": first["roi"][0]["coord"]},
        {"trackerId": other, "coord": [420 + offset, 250, 500, 600]},
    ]})
    # At opposite 30-unit offsets each read matches the parked reference, but not the other read.
    dx = offset / 1000
    initial = dataclasses.replace(
        parked, confidence=0.86, box_norm=(0.4 - dx, 0.56, 0.6 - dx, 0.73), box_1000=(400 - offset, 560, 200, 170),
    )
    shared = dataclasses.replace(
        parked, confidence=0.70, timestamp_ms=ts, vehicle_tracker_id=min(tid, other),
        box_norm=(0.4 + dx, 0.56, 0.6 + dx, 0.73), box_1000=(400 + offset, 560, 200, 170),
        _other_trackers=frozenset({max(tid, other)}),
    )
    rival = dataclasses.replace(
        _plate("VIS789", 0.80, tid, ts), box_norm=(0.3, 0.3, 0.5, 0.4), box_1000=(300, 300, 200, 100),
    )
    assert lpr_mod._vote_weight(shared) < lpr_mod._vote_weight(rival) < lpr_mod._vote_weight(initial)
    reads = iter([[initial], [shared, rival]])
    worker, _, vision = _lpr_worker(tmp_path, [], native=native)
    worker.lpr = _ready_recognizer()
    monkeypatch.setattr(worker.lpr, "detect_plates_in_frame_sync", lambda *args, **kw: next(reads))
    url, received = lpr_callback_server
    await _run_stationary_protect_event(worker, body, parked, url)
    result = worker.recent_events[0]["plates"]
    assert result["framesScanned"] == 2 and result["detections"] == 3
    assert set(received[0]["parts"]) == {"ram"}
    _assert_parked_identity(worker, vision, parked, True)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("case", ["aligned", "late_start", "end_fallback"])
async def test_stationary_protect_frame_time(
    tmp_path, lpr_callback_server, named_parked_vehicle, cached, case,
):
    body, parked = named_parked_vehicle
    ts = parked.timestamp_ms
    body["reqUrl"] = f"/internal/aiprocessors/video/export?camera=gate&start={body['start']}&end={body['end']}"
    # Only the requested time has a unique owner. A shifted frame can show two vehicles.
    rival_ts = ts - 500 if case == "end_fallback" else ts + 1000
    body["vehicleMeta"].append({"ts": rival_ts, "roi": [
        {"trackerId": 22345, "coord": [200, 250, 500, 600], "confidence": 0.45},
    ]})
    worker, recognizer, vision = _lpr_worker(tmp_path, [parked])
    worker.config.vision.max_frames = worker.config.lpr.max_frames = 1
    if cached:
        # Face recognition makes the native-size caption frame reusable by LPR.
        gallery = SimpleNamespace(names=[], mentioned_names=lambda _: set(), redact_names=lambda text: text)
        worker.faces = SimpleNamespace(ready=True, gallery=gallery)
    del worker._fetch_bytes
    start = rival_ts if case == "late_start" else body["start"]
    worker._fetch_media = AsyncMock(return_value=(b"mp4", {"x-start-timestamp": str(start)}))
    frame = _frame()
    if case == "end_fallback":
        frame = worker_mod._EndOfClipFrame(frame)
    worker._extract_frame = AsyncMock(return_value=frame)
    url, received = lpr_callback_server
    await _run_stationary_protect_event(worker, body, parked, url)
    assert [when for when, _, _ in recognizer.frames] == [ts]
    assert worker._extract_frame.await_count == (1 if cached and case != "end_fallback" else 2)
    assert set(received[0]["parts"]) == {"ram"}
    _assert_parked_identity(worker, vision, parked, case != "aligned")


@pytest.mark.parametrize("overlap", ["first", "second", "neither"])
@pytest.mark.parametrize("text", [None, "VIS789", "XYZ9876", "ABC1234"])
async def test_stationary_protect_name_time_support(
    tmp_path, lpr_callback_server, named_parked_vehicle, monkeypatch, overlap, text,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]["roi"][0]
    ts = parked.timestamp_ms + 1000
    # The two reads are each near the parked anchor but fit in different rival boxes.
    rival = {"first": [100, 250, 340, 600], "second": [350, 250, 350, 600], "neither": [0, 250, 200, 600]}
    body["vehicleMeta"].append({"ts": ts, "roi": [dict(first), {"trackerId": 77, "coord": rival[overlap]}]})
    del first["matchedName"]
    anchor = _plate_at(parked, [330, 560, 120, 80])
    initial = _plate_at(parked, [300, 560, 120, 80], confidence=0.86)
    later = [_plate_at(_plate(text, 0.75, parked.vehicle_tracker_id, ts), [360, 560, 120, 80])] if text else []
    reads = iter([[initial], later])
    worker, _, vision = _lpr_worker(tmp_path, [])
    worker.lpr = _ready_recognizer()
    monkeypatch.setattr(worker.lpr, "detect_plates_in_frame_sync", lambda *args, **kw: next(reads))
    await _run_stationary_protect_event(worker, body, anchor, lpr_callback_server[0])
    assert worker.recent_events[0]["plates"]["detections"] == (2 if text else 1)
    keep = (overlap == "first" and text != parked.text) or (overlap == "second" and text is not None)
    _assert_parked_identity(worker, vision, parked, keep)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("second_wins", [False, True])
@pytest.mark.parametrize("case", ["miss", "later_name", "other_position", "outside"])
async def test_stationary_protect_vote_times(
    tmp_path, lpr_callback_server, named_parked_vehicle, monkeypatch, native, second_wins, case,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    named = first["roi"][0]
    ts = first["ts"]
    second = {"ts": ts + 1000, "roi": [{"trackerId": parked.vehicle_tracker_id, "coord": named["coord"]}]}
    body["vehicleMeta"].append(second)
    # Only the second plate fits inside this other vehicle. Its detector misses the plate.
    other = {"trackerId": 77, "coord": [420, 250, 500, 600]}
    if case == "later_name":
        body["vehicleMeta"].append({"ts": ts + 2000, "roi": [named.copy(), other]})
        del named["matchedName"]
    elif case == "other_position":
        first["roi"].append(other)
    else:
        if case == "outside":
            other["coord"] = [710, 250, 260, 600]
        second["roi"].append(other)

    def read(x, timestamp, score):
        return dataclasses.replace(
            parked, timestamp_ms=timestamp, det_score=score, confidence=0.86,
            box_norm=(x / 1000, 0.653, (x + 84) / 1000, 0.719), box_1000=(x, 653, 84, 66),
        )

    anchor = read(408, ts, 0.99)
    left = read(386, ts, 0.91 if second_wins else 0.99)
    right = read(430, ts + 1000, 0.99 if second_wins else 0.91)
    assert not lpr_mod._is_stationary_plate_box(left.box_norm, right.box_norm)
    reads = iter([[left], [right], []])
    worker, _, vision = _lpr_worker(tmp_path, [], native=native)
    worker.lpr = _ready_recognizer()
    monkeypatch.setattr(worker.lpr, "detect_plates_in_frame_sync", lambda *args, **kw: next(reads))
    await _run_stationary_protect_event(worker, body, anchor, lpr_callback_server[0])
    assert worker.recent_events[0]["plates"]["detections"] == 2
    _assert_parked_identity(worker, vision, parked, case in {"miss", "later_name"})


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("case", ["late", "repeated", "unsampled", "untimed", "unrelated_time"])
async def test_stationary_protect_name_after_lock(
    tmp_path, lpr_callback_server, named_parked_vehicle, monkeypatch, native, case,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    roi = first["roi"][0]
    if case != "repeated":
        del roi["matchedName"]
    later = {**roi, "attributes": {"licensePlateName": parked.text}}
    ts = first["ts"] + 1000
    entry = {"roi": [later]}
    if case != "untimed":
        entry["ts"] = ts
    other = {"trackerId": 77, "coord": [210, 250, 500, 600]}
    body["vehicleMeta"].extend([entry, {"ts": ts + (1000 if case == "unrelated_time" else 0), "roi": [other]}])
    worker, _, vision = _lpr_worker(tmp_path, [], native=native)
    worker.config.lpr.max_frames = 1 if case == "unsampled" else 3
    worker.lpr = _ready_recognizer()
    reads = iter([[parked], []])
    monkeypatch.setattr(worker.lpr, "detect_plates_in_frame_sync", lambda *args, **kw: next(reads))
    await _run_stationary_protect_event(worker, body, parked, lpr_callback_server[0])
    result = worker.recent_events[0]["plates"]
    assert result["detections"] == 1 and result["framesScanned"] == (1 if case == "unsampled" else 2)
    _assert_parked_identity(worker, vision, parked, case != "unrelated_time")


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("case", ["left", "right", "inside", "no_time", "no_owner"])
async def test_stationary_protect_owner_at_read_time(
    tmp_path, lpr_callback_server, named_parked_vehicle, monkeypatch, native, case,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    roi = first["roi"][0]
    later = {**roi, "coord": [180 if case == "left" else 220, 250, 500, 600]}
    del roi["matchedName"]
    body["vehicleMeta"].append({"ts": first["ts"] + 1000, "roi": [later]})
    # The first scan can see beyond the vehicle through the search padding.
    x = {"left": 190, "right": 600}.get(case, 400)
    parked = _plate_at(parked, [x, 560, 110, 75])
    if case == "no_time":
        parked.timestamp_ms = None
    elif case == "no_owner":
        parked.timestamp_ms -= 1000
    worker, _, vision = _lpr_worker(tmp_path, [], native=native)
    worker.lpr = _ready_recognizer()
    monkeypatch.setattr(worker.lpr, "detect_plates_in_frame_sync", lambda *args, **kw: [parked])
    await _run_stationary_protect_event(worker, body, parked, lpr_callback_server[0])
    assert worker.recent_events[0]["plates"]["framesScanned"] == 1
    _assert_parked_identity(worker, vision, parked, case != "inside")


@pytest.mark.parametrize("late_name", [False, True], ids=["box", "name"])
@pytest.mark.parametrize("offset,x,keep", [
    pytest.param(None, 268, True, id="unknown"),
    pytest.param(0, 268, True, id="same"),
    pytest.param(1000, 268, False, id="different"),
    pytest.param(None, 265, False, id="contained"),
])
async def test_stationary_protect_possible_owner_times(
    tmp_path, lpr_callback_server, named_parked_vehicle, late_name, offset, x, keep,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    roi = first["roi"][0]
    parked = _plate_at(parked, [266, 525, 110, 55])
    # The second box shifts the center by only 34 units but can exclude the plate's left edge.
    box = {"trackerId": roi["trackerId"], "coord": [x, 250, 700 - x, 600], "objectType": "vehicle"}
    entry = {"roi": [box]}
    body["roiMeta"] = [entry]
    ts = first["ts"]
    if late_name:
        ts += 1000
        entry["ts"] = ts
        entry = {"roi": [dict(roi)]}
        del roi["matchedName"]
        body["vehicleMeta"].append(entry)
    if offset is not None:
        entry["ts"] = ts + offset

    worker, _, vision = _lpr_worker(tmp_path, [parked])
    await _run_stationary_protect_event(worker, body, parked, lpr_callback_server[0])
    _assert_parked_identity(worker, vision, parked, keep)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("same_track,text,x,keep", [
    pytest.param(True, "ABC1234", 480, True, id="moved"),
    pytest.param(True, "ABC1234", 400, False, id="stationary"),
    pytest.param(False, "ABC1234", 400, True, id="exact"),
    pytest.param(False, "ABC123X", 400, True, id="near"),
    pytest.param(False, "XYZ9876", 400, False, id="unrelated"),
    pytest.param(False, "ABC123X", 480, False, id="near_elsewhere"),
])
async def test_stationary_protect_losing_read(
    tmp_path, lpr_callback_server, named_parked_vehicle, monkeypatch, native, same_track, text, x, keep,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    roi = first["roi"][0]
    ts = first["ts"] + 1000
    tracker = parked.vehicle_tracker_id if same_track else 77
    later = {"trackerId": tracker, "coord": roi["coord"]}
    if same_track:
        later["matchedName"] = roi.pop("matchedName")
    body["vehicleMeta"].append({"ts": ts, "roi": [later]})

    initial = _plate_at(parked, [400, 560, 100, 80], confidence=0.86)
    loser = _plate_at(_plate(text, 0.76, tracker, ts), [x, 560, 100, 80])
    rival = _plate_at(_plate("VIS789", 0.80, tracker, ts), [320, 350, 100, 80])
    assert lpr_mod._vote_weight(loser) < lpr_mod._vote_weight(rival) < lpr_mod._vote_weight(initial)
    reads = iter([[initial], [loser, rival]])
    worker, _, vision = _lpr_worker(tmp_path, [], native=native)
    worker.lpr = _ready_recognizer()
    monkeypatch.setattr(worker.lpr, "detect_plates_in_frame_sync", lambda *args, **kw: next(reads))
    url, received = lpr_callback_server
    await _run_stationary_protect_event(worker, body, initial, url)
    recent = worker.recent_events[0]
    assert recent["plates"]["detections"] == 3
    assert [p["plate"] for p in recent["plates"]["plates"]] == ([] if same_track else [rival.text])
    assert ("lpr" in received[0]["parts"]) == (native and not same_track)
    name = worker.config.vehicles[parked.text]
    assert any(i["source"] == "protect" and i["name"] == name for i in recent["identities"]) == keep
    assert (f"{name} (vehicle identified by UniFi Protect license plate)" in vision.calls[-1]["vehicles"]) == keep


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("case", ["enclosing", "outside", "different_time", "lower_confidence", "untimed"])
async def test_stationary_protect_single_detection_ownership(
    tmp_path, lpr_callback_server, named_parked_vehicle, native, case,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    outside = [710, 250, 260, 600]
    other = {"trackerId": 77, "coord": outside if case == "outside" else [210, 250, 500, 600]}
    entry = {"ts": first["ts"], "roi": [other]}
    if case == "different_time":
        entry["ts"] += 500
    elif case == "untimed":
        del entry["ts"]
    elif case == "lower_confidence":
        entry["roi"].append({**other, "coord": outside, "confidence": 0.98})
    body["vehicleMeta"].extend([entry, {"ts": first["ts"] + 1000, "roi": [
        {**other, "coord": [730, 50, 200, 300]},
    ]}])
    worker, _, vision = _lpr_worker(tmp_path, [parked], native=native)
    await _run_stationary_protect_event(worker, body, parked, lpr_callback_server[0])
    _assert_parked_identity(worker, vision, parked, case not in {"outside", "different_time"})


@pytest.mark.parametrize("case", ["shared", "separate", "budget"])
def test_stationary_protect_ownership_across_results(named_parked_vehicle, case):
    body, parked = named_parked_vehicle
    result = PlateEventResult(suppressed_plates=[parked])
    if case == "budget":
        body["vehicleMeta"].extend(
            {"ts": parked.timestamp_ms, "roi": [
                {"trackerId": i * 64 + j, "coord": [730, 50, 200, 300]} for j in range(64)
            ]} for i in range(1, 140)
        )
    else:
        box = parked.box_norm if case == "shared" else (0.1, 0.1, 0.2, 0.2)
        result.suppressed_plates.append(dataclasses.replace(
            parked, box_norm=box, vehicle_tracker_id=77, _other_trackers=frozenset({parked.vehicle_tracker_id}),
        ))
    skip = worker_mod._protect_vehicle_name_filter(
        body, result, enabled=True, dropped_plates=[], local_plate_aliases=[],
    )
    assert bool(extract_native_identities(body, skip_vehicle_name=skip)) is (case != "separate")


@pytest.mark.parametrize("x,y,axis,width,cutoff", [
    (170, 250, 0, 500, 35), (200, 250, 0, 500, 35), (100, 137, 1, 500, 35),
    (200, 250, 0, 180, 20), (220, 250, 0, 180, 20),
    (340, 250, 0, 270, 30), (350, 250, 0, 270, 30),
])
@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_vehicle_motion_boundary(named_parked_vehicle, x, y, axis, width, cutoff, offset, reverse, enabled):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    tid = parked.vehicle_tracker_id
    start = [x, y, width, 600]
    distance = cutoff + offset
    end = start.copy()
    end[axis] += distance
    if reverse:
        start, end = end, start
    first["roi"][0]["coord"] = start
    body["vehicleMeta"].append({"ts": first["ts"] + 1000, "roi": [{"trackerId": tid, "coord": end}]})
    regions = collect_vehicle_regions(body, body["start"], body["end"])
    jpeg = _frame(320, 180)
    frames = [(ts, jpeg, [(tid, boxes[0][1])]) for ts, boxes in regions.items()]
    rec = _ready_recognizer(stationary_apply_to_protect=enabled)
    cooldown = StationaryPlateFilter(3600)
    seed = rec.analyze_frames_sync(frames[:1])
    cooldown.record_plates("gate", seed.plates)
    result = rec.analyze_frames_sync(frames, is_stationary=lambda p: cooldown.is_stationary("gate", p))
    # A shift of width/9 leaves exactly 80% overlap. Unlike the center shift, that limit is strict.
    moving = distance >= 35 or distance > cutoff
    assert result.frames_scanned == 1 + moving
    # Use only the initial plate read to exercise the unsampled box independently of the lock.
    seed.plates, seed.suppressed_plates = cooldown.filter_plates("gate", seed.plates)
    assert len(seed.suppressed_plates) == 1
    skip = worker_mod._protect_vehicle_name_filter(
        body, seed, enabled=enabled, dropped_plates=[], local_plate_aliases=[],
    )
    identities = extract_native_identities(body, skip_vehicle_name=skip)
    people, vehicles = worker_mod._split_identity_prompt_labels(identities)
    assert not people and bool(identities) == bool(vehicles) == (moving or not enabled)


def test_vehicle_motion_fractional_boundary():
    start = (0.17, 0.25, 0.67, 0.85)
    for dx, dy, moving in [(0.03499999999, 0, False), (0.03500000001, 0, True), (0.021, 0.028, True)]:
        end = tuple(v + (dx if i % 2 == 0 else dy) for i, v in enumerate(start))
        assert lpr_mod.vehicle_boxes_show_motion(start, end) is moving
        assert lpr_mod.vehicle_boxes_show_motion(end, start) is moving
    start = (0.2, 0.25, 0.38, 0.85)
    for dx in (0.01999999999, 0.02, 0.02000000001):
        end = (0.2 + dx, 0.25, 0.38 + dx, 0.85)
        assert lpr_mod.vehicle_boxes_show_motion(start, end) is (dx > 0.02)


@pytest.mark.parametrize("width", [16.79, 16.8, 16.81])
@pytest.mark.parametrize("origin", [12, 496, 782])
def test_narrow_vehicle_overlap(width, origin):
    for axis in (0, 1):
        wide = [250, 250, 40, 40]
        wide[axis], wide[axis + 2] = origin, 21
        narrow = wide.copy()
        narrow[axis + 2] = width
        a, b = (worker_mod._pad_xywh_1000(box, margin=0) for box in (wide, narrow))
        assert lpr_mod.vehicle_boxes_show_motion(a, b) is (width < 16.8)
        assert lpr_mod.vehicle_boxes_show_motion(b, a) is (width < 16.8)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("start,end,plate_box,shift,moving", [
    ([200, 250, 300, 180], [200, 270, 300, 180], [300, 300, 70, 50], (0, 20), False),
    ([170, 250, 500, 600], [205, 250, 500, 600], [350, 520, 70, 60], (35, 0), True),
    *[([496, 250, 21, 40], [496, 250, w, 40], [498, 253, 12, 11], (0, 22), w < 16.8)
      for w in (16.79, 16.8, 16.81)],
])
async def test_vehicle_motion_multipart_default_off(
    tmp_path, lpr_callback_server, named_parked_vehicle, monkeypatch, reverse, start, end, plate_box, shift, moving,
):
    body, parked = named_parked_vehicle
    x, y, w, h = plate_box
    shifted = [x + shift[0], y + shift[1], w, h]
    if reverse:
        start, end = end, start
        plate_box, shifted = shifted, plate_box
    first = body["vehicleMeta"][0]
    roi = first["roi"][0]
    del roi["matchedName"]
    roi["coord"] = start
    ts = first["ts"] + 1000
    body["vehicleMeta"].append({"ts": ts, "roi": [{**roi, "coord": end}]})
    initial = _plate_at(parked, plate_box)
    reads = iter([[initial], [_plate_at(parked, shifted, timestamp_ms=ts)]])
    worker, _, _ = _lpr_worker(tmp_path, [])
    assert not worker.config.lpr.stationary_apply_to_protect
    worker.lpr = _ready_recognizer()
    monkeypatch.setattr(worker.lpr, "detect_plates_in_frame_sync", lambda *args, **kw: next(reads))
    url, received = lpr_callback_server
    await _run_stationary_protect_event(worker, body, initial, url, enabled=False)
    assert worker.recent_events[0]["plates"]["framesScanned"] == 1 + moving
    parts = received[0]["parts"]
    if moving:
        assert set(parts) == {"ram", "lpr", "920001"}
        assert parts["920001"]["data"].startswith(b"\xff\xd8")
        payload = json.loads(parts["lpr"]["data"])
        assert payload["lprAttrs"][str(parked.vehicle_tracker_id)]["matchedName"] == parked.text
    else:
        assert set(parts) == {"ram"}


@pytest.mark.parametrize(
    "case", ["disabled", "unnamed", "wrong_text", "wrong_tracker", "outside", "conflict", "repeated", "dense"],
)
def test_stationary_protect_lazy_comparisons(monkeypatch, named_parked_vehicle, case):
    body, parked = named_parked_vehicle
    named = body["vehicleMeta"][0]["roi"][0]
    body["vehicleMeta"] = [
        {"ts": parked.timestamp_ms + i, "roi": [{**named, "coord": [200 + i / 100, 250, 500, 600]}]}
        for i in range(100)
    ]
    result = PlateEventResult(suppressed_plates=[parked])
    for entry in body["vehicleMeta"]:
        roi = entry["roi"][0]
        if case == "unnamed":
            del roi["matchedName"]
        elif case == "wrong_text":
            roi["matchedName"] = parked.text.lower()
        elif case == "wrong_tracker":
            roi["trackerId"] = 77
        elif case == "outside":
            roi["coord"][2] = 350
    if case == "conflict":
        result.plates.append(dataclasses.replace(parked, text="VIS789"))
    elif case == "dense":
        other = _plate_at(_plate("VIS789", 0.93, 77, parked.timestamp_ms), [760, 560, 120, 80])
        result.suppressed_plates.append(other)
        for i, entry in enumerate(body["vehicleMeta"]):
            entry["roi"].append({"coord": [710 + i / 100, 250, 260, 600], "trackerId": 77, "matchedName": other.text})

    calls = 0
    motion = worker_mod.vehicle_boxes_show_motion

    def count(a, b):
        nonlocal calls
        calls += 1
        return motion(a, b)

    monkeypatch.setattr(worker_mod, "vehicle_boxes_show_motion", count)
    skip = worker_mod._protect_vehicle_name_filter(
        body, result, enabled=case != "disabled", dropped_plates=[], local_plate_aliases=[],
    )
    identities = extract_native_identities(body, skip_vehicle_name=skip)
    if case == "dense":
        # Each track needs 4,950 pairs. Only the first fits the shared budget.
        assert calls == math.comb(100, 2)
        assert [identity.name for identity in identities] == [other.text]
    else:
        assert bool(identities) is (case not in {"unnamed", "repeated"})
        assert calls == (math.comb(100, 2) if case == "repeated" else 0)


@pytest.mark.parametrize(
    "local_text, model_text",
    [
        pytest.param("ABC1234", "XYZ9876", id="corrected"),
        pytest.param("ABC1234", None, id="rejected"),
        pytest.param("XYZ9876", "ABC1234", id="introduced"),
    ],
)
async def test_stationary_protect_second_reader_conflict(
    tmp_path, lpr_callback_server, openai_plate_server, named_parked_vehicle, local_text, model_text,
):
    async def answer(_payload):
        return json.dumps({"plate": model_text})

    base, requests = openai_plate_server(answer)
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    visitor = dataclasses.replace(
        _plate(local_text, 0.9, 77, ts=first["ts"]),
        box_norm=(0.1, 0.1, 0.2, 0.2), box_1000=(100, 100, 100, 100),
    )
    first["roi"].append({"trackerId": visitor.vehicle_tracker_id, "coord": [0, 0, 300, 300]})
    worker, _, vision = _lpr_worker(tmp_path, [parked, visitor], openai_url=base)
    await _run_stationary_protect_event(worker, body, parked, lpr_callback_server[0])

    assert len(requests) == 1
    recent = worker.recent_events[0]
    assert [p["plate"] for p in recent["plates"]["plates"]] == ([model_text] if model_text else [])
    name = worker.config.vehicles[parked.text]
    identity = {"name": name, "kind": "vehicle", "source": "protect"}
    labels = [f"{name} (vehicle identified by UniFi Protect license plate)"]
    if model_text and model_text != parked.text:
        labels.append(f"the vehicle with license plate {model_text} (read by license plate recognition)")
    assert (recent["identities"][:1], vision.calls[-1]["vehicles"]) == ([identity], labels)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("replies,keep", [
    (("XYZ9876", "ABC1234"), True), (("ABC1234", "XYZ9876"), True), (("XYZ9876", "VIS789"), False),
])
async def test_stationary_protect_rejected_crop_evidence(
    tmp_path, lpr_callback_server, openai_plate_server, named_parked_vehicle, native, replies, keep,
):
    responses = iter(replies)

    async def answer(_payload):
        return json.dumps({"plate": next(responses)})

    base, requests = openai_plate_server(answer)
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    first["roi"].append({"trackerId": 77, "coord": [0, 0, 300, 300]})
    visitor = _plate_at(
        _plate("XYZ9876", 0.9, 77, first["ts"]), [100, 100, 100, 100], vote_crops=(_jpeg(), _jpeg((72, 36))),
    )
    worker, _, vision = _lpr_worker(tmp_path, [parked, visitor], native=native, openai_url=base)
    url, received = lpr_callback_server
    await _run_stationary_protect_event(worker, body, parked, url)
    assert len(requests) == 2
    assert worker.lpr_reader.status()["openaiOutcomes"] == {"conflict": 1}
    assert set(received[0]["parts"]) == {"ram"}
    assert worker._stationary_plates.is_stationary(body["camera"], visitor)
    assert not worker._stationary_plates.is_stationary(body["camera"], dataclasses.replace(visitor, text=parked.text))
    _assert_parked_identity(worker, vision, parked, keep)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("case,keep", [
    ("conflict", True), ("corrected", True), ("partial", True), ("unrelated", False),
])
async def test_stationary_protect_reader_deadline(
    tmp_path, lpr_callback_server, openai_plate_server, named_parked_vehicle, monkeypatch, native, case, keep,
):
    body, parked = named_parked_vehicle
    first = body["vehicleMeta"][0]
    first["roi"].extend([
        {"trackerId": 77, "coord": [0, 0, 300, 300]},
        {"trackerId": 88, "coord": [700, 0, 300, 300]},
    ])
    crops = [_jpeg((width, 48)) for width in (160, 170, 180)]
    visitor = _plate_at(
        _plate("XYZ9876", 0.9, 77, first["ts"]), [100, 100, 100, 80],
        vote_crops=tuple(crops[:1] if case == "corrected" else crops[:2]),
    )
    third = _plate_at(_plate("VIS789", 0.9, 88, first["ts"]), [750, 100, 100, 80], crop_jpeg=crops[2])
    slow_crop = crops[1 if case == "partial" else 2]
    replies = [visitor.text if case == "unrelated" else parked.text, "ALT456", third.text]
    deadline = asyncio.timeout(None)
    visitor_reply = asyncio.Event()
    completed = asyncio.Event()
    release = asyncio.Event()

    async def answer(payload):
        _, crop = _reader_image(payload)
        if crop == slow_crop:
            # Expire the real batch timeout only after the client has processed
            # the fast replies, including the first crop of an unfinished vote.
            await visitor_reply.wait()
            await completed.wait()
            deadline.reschedule(asyncio.get_running_loop().time())
            await release.wait()
        return json.dumps({"plate": replies[crops.index(crop)]})

    base, requests = openai_plate_server(answer)
    url, received = lpr_callback_server
    worker, _, vision = _lpr_worker(tmp_path, [parked, visitor, third], native=native, openai_url=base)
    read = worker.lpr_reader.read_with_evidence

    async def observe(plate, *, on_legible):
        def record(text):
            on_legible(text)
            if plate.vehicle_tracker_id == visitor.vehicle_tracker_id:
                visitor_reply.set()

        result = await read(plate, on_legible=record)
        completed.set()
        return result

    monkeypatch.setattr(worker.lpr_reader, "read_with_evidence", observe)
    try:
        async with asyncio.timeout(5):
            with patch.object(worker_mod, "asyncio", wraps=asyncio) as clock:
                clock.timeout.side_effect = lambda delay: asyncio.timeout(delay) if deadline.expired() else deadline
                await _run_stationary_protect_event(worker, body, parked, url)
    finally:
        release.set()

    assert deadline.expired()
    assert len(requests) == len(visitor.vote_crops) + 1
    outcome = {"partial": "confirmed", "unrelated": "conflict"}.get(case, case)
    assert worker.lpr_reader.status()["openaiOutcomes"] == {outcome: 1}
    recent = worker.recent_events[0]
    assert [p["plate"] for p in recent["plates"]["plates"]] == [visitor.text, third.text]
    parts = received[0]["parts"]
    if native:
        attrs = json.loads(parts["lpr"]["data"])["lprAttrs"]
        assert (attrs["77"]["matchedName"], attrs["88"]["matchedName"]) == (visitor.text, third.text)
    else:
        assert set(parts) == {"ram"}
    name = worker.config.vehicles[parked.text]
    assert ({"name": name, "kind": "vehicle", "source": "protect"} in recent["identities"]) is keep
    assert (f"{name} (vehicle identified by UniFi Protect license plate)" in vision.calls[-1]["vehicles"]) is keep


async def test_protect_vehicle_roi_debug_is_bounded_and_private(tmp_path, lpr_callback_server, caplog):
    worker, _, _ = _lpr_worker(tmp_path, [], native=False)
    worker.config.lpr.enabled = False
    url, _ = lpr_callback_server
    body = _vehicle_body()
    secret = "PRIVATE\nINJECT"
    body["event"] = "private-event"
    body["camera"] = "private-camera"
    rois = body["vehicleMeta"][0]["roi"]
    rois[0].update(matchedName=secret, untrusted=secret)
    rois.extend([{"plateName": secret}, {"licensePlateName": secret, "coord": [0, 0, 1, secret]}])
    rois.extend([dict(rois[0], trackerId=secret) for _ in range(50)])
    async with aiohttp.ClientSession() as session:
        worker._session = session
        for level in (logging.INFO, logging.DEBUG):
            caplog.set_level(level, logger="keystone.worker")
            await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", body, url, 0.0, 1e12))
            lines = [msg for msg in caplog.messages if msg.startswith("Protect vehicle ROI")]
            if level == logging.INFO:
                assert not lines
    assert len(lines) == 16
    assert "matchedName" in lines[0] and "200, 250, 500, 600" in lines[0]
    assert "plateName" in lines[1] and "missing" in lines[1]
    assert "licensePlateName" in lines[2] and "invalid" in lines[2]
    for line in lines:
        assert "vehicleMeta" in line and "local_suppressed=False" in line
        assert "private" not in line.lower() and "INJECT" not in line
        assert line.isprintable() and len(line) < 512


async def test_stationary_cooldown_waits_for_eligible_delivered_upload(tmp_path: Path, lpr_callback_server):
    parked = _plate("ABC1234", 0.93, 12345)
    url, received = lpr_callback_server

    # Failed first callback must not suppress the first successful LPR upload.
    worker, _fake, _vision = _lpr_worker(tmp_path / "failed", [parked])
    async with aiohttp.ClientSession() as session:
        worker._session = session
        first = _vehicle_body()
        await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", first, "http://127.0.0.1:1/fail", 0.0, 0.0))
        assert worker.recent_events[0]["protectCallbackDelivered"] is False
        second = _vehicle_body()
        second["event"] = "evt-lpr-2"
        await worker._run_recognize_keyframes(_QueuedJob(2, 1, "recognizeKeyFrames", second, url, 0.0, 1e12))
    assert len(received) == 1 and set(received[0]["parts"]) == {"ram", "lpr", "920001"}
    assert worker.status()["lprUploads"] == 1

    # Ineligible plain "video" roiMeta-only event must not suppress the next eligible upload.
    received.clear()
    worker2, _fake2, _vision2 = _lpr_worker(tmp_path / "ineligible", [parked])
    ineligible = _vehicle_body("video")
    ineligible["roiMeta"] = ineligible.pop("vehicleMeta")
    ineligible["roiMeta"][0]["roi"][0]["objectType"] = "vehicle"
    eligible = _vehicle_body("videoWithRecognition")
    eligible["event"] = "evt-lpr-eligible"
    async with aiohttp.ClientSession() as session:
        worker2._session = session
        await worker2._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", ineligible, url, 0.0, 1e12))
        await worker2._run_recognize_keyframes(_QueuedJob(2, 1, "recognizeKeyFrames", eligible, url, 0.0, 1e12))
    assert [set(item["parts"]) for item in received] == [{"ram"}, {"ram", "lpr", "920001"}]

    # Caption-only mode (native_protect=False) still suppresses stationary repeats.
    received.clear()
    worker3, _fake3, vision3 = _lpr_worker(tmp_path / "caption_only", [parked], native=False)
    async with aiohttp.ClientSession() as session:
        worker3._session = session
        await worker3._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", _vehicle_body(), url, 0.0, 1e12))
        repeat = _vehicle_body()
        repeat["event"] = "evt-lpr-repeat"
        await worker3._run_recognize_keyframes(_QueuedJob(2, 1, "recognizeKeyFrames", repeat, url, 0.0, 1e12))
    assert vision3.calls[0]["people"] == []
    assert vision3.calls[0]["vehicles"] == ["Colin's Tesla (vehicle identified by license plate ABC1234)"]
    assert vision3.calls[1]["people"] == []
    assert vision3.calls[1]["vehicles"] == []


async def test_analyze_frames_unlocks_moving_vehicle_track_for_stationary_plate():
    rec = _ready_recognizer()
    plate_filter = StationaryPlateFilter(3600)
    parked_region = (0.10, 0.20, 0.40, 0.60)
    moved_region = (0.55, 0.20, 0.85, 0.60)

    first = await rec.analyze_frames([(1000, _frame(), [(55, parked_region)])])
    kept, suppressed = plate_filter.filter_plates("gate", first.plates, now=0)
    assert [p.text for p in kept] == ["ABC1234"] and not suppressed

    # Truly stationary tracker still locks after one frame.
    still = await rec.analyze_frames(
        [(2000, _frame(), [(55, parked_region)]), (3000, _frame(), [(55, parked_region)])],
        is_stationary=lambda p: plate_filter.is_stationary("gate", p, now=5),
    )
    assert still.frames_scanned == 1
    assert plate_filter.filter_plates("gate", still.plates, now=5, record=False)[0] == []

    # Pulling-out tracker starts parked on frame 1 and moves on frame 2 -> scans frame 2 and reports.
    pullout = await rec.analyze_frames(
        [(4000, _frame(), [(55, parked_region)]), (5000, _frame(), [(55, moved_region)])],
        is_stationary=lambda p: plate_filter.is_stationary("gate", p, now=10),
    )
    assert pullout.frames_scanned == 2
    assert len(pullout.plates) == 1 and len(pullout.plates[0].observed_boxes) == 2
    kept2, suppressed2 = plate_filter.filter_plates("gate", pullout.plates, now=10)
    assert [p.text for p in kept2] == ["ABC1234"] and not suppressed2


async def test_analyze_frames_unlocks_moving_track_for_a_format_corrected_stationary_plate():
    """The parked plate is recorded under its corrected text, so the check uses it too."""
    rec = _ready_recognizer(plate_formats=["de"])
    rec._ocr_session = _RegionOcrSession("BA0123", {2: ("O", 0.05)}, True)
    plate_filter = StationaryPlateFilter(3600)
    parked_region = (0.10, 0.20, 0.40, 0.60)
    moved_region = (0.55, 0.20, 0.85, 0.60)

    first = await rec.analyze_frames([(1000, _frame(), [(55, parked_region)])])
    kept, _ = plate_filter.filter_plates("gate", first.plates, now=0)
    assert [p.text for p in kept] == ["BAO123"]

    pullout = await rec.analyze_frames(
        [(4000, _frame(), [(55, parked_region)]), (5000, _frame(), [(55, moved_region)])],
        is_stationary=lambda p: plate_filter.is_stationary("gate", p, now=10),
    )
    assert pullout.frames_scanned == 2
    kept2, suppressed2 = plate_filter.filter_plates("gate", pullout.plates, now=10)
    assert [p.text for p in kept2] == ["BAO123"] and not suppressed2


async def test_suppressed_stationary_plate_blocks_cross_camera_vehicle_propagation(
    tmp_path: Path, lpr_callback_server,
):
    plate_a = _plate("PLATEA1", 0.95, 10)
    plate_b = _plate("PLATEB2", 0.95, 20)
    url, _received = lpr_callback_server
    worker, fake, vision = _lpr_worker(tmp_path, [plate_a])
    worker.config.embeddings.enabled = True
    worker.config.faces.propagate = True
    worker.config.faces.propagation_seconds = 90
    worker.config.vision.cross_camera_context_seconds = 90
    worker.config.vehicles = {}

    def _event(cam: str, event_id: str, start: int, tid: int) -> dict[str, Any]:
        return {
            "camera": cam,
            "event": event_id,
            "start": start,
            "end": start + 4_000,
            "keyMoments": [start + 1_000],
            "ramType": "videoWithRecognition",
            "reqUrl": "/internal/aiprocessors/video/export?camera=x&start=1&end=2&format=ubv",
            "vehicleMeta": [
                {"ts": start + 1_000, "roi": [{"trackerId": tid, "coord": [200, 250, 500, 600], "confidence": 0.9}]}
            ],
        }

    async with aiohttp.ClientSession() as session:
        worker._session = session
        await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", _event("cam_a", "e1", 1_000_000, 10), url, 0.0, 1e12))
        fake.plates = [plate_b]
        await worker._run_recognize_keyframes(_QueuedJob(2, 1, "recognizeKeyFrames", _event("cam_b", "e2", 1_010_000, 20), url, 0.0, 1e12))
        fake.plates = [dataclasses.replace(plate_a, timestamp_ms=1_021_000)]
        await worker._run_recognize_keyframes(_QueuedJob(2, 2, "recognizeKeyFrames", _event("cam_a", "e3", 1_020_000, 10), url, 0.0, 1e12))

    assert vision.calls[-1]["people"] == []
    assert vision.calls[-1]["vehicles"] == []
    assert worker.recent_events[0]["identities"] == []


@pytest.mark.parametrize("first_succeeds", [True, False], ids=["first_delivered", "first_failed"])
@pytest.mark.parametrize("second_text", ["ABC1234", "ABC123X"], ids=["exact_plate", "similar_plate"])
async def test_concurrent_jobs_coordinate_stationary_plate_suppression(
    tmp_path: Path, lpr_callback_server, first_succeeds: bool, second_text: str,
):
    import asyncio

    parked = _plate("ABC1234", 0.93, 12345)
    url, received = lpr_callback_server
    worker, fake, vision = _lpr_worker(tmp_path / str(first_succeeds), [parked])
    worker.config.vision.max_concurrency = 2
    worker._vlm_gate = type(worker._vlm_gate)(2)

    first_in_vlm = asyncio.Event()
    release_first_vlm = asyncio.Event()
    orig_describe = vision.describe

    async def gated_describe(images, **kwargs):
        if not first_in_vlm.is_set():
            first_in_vlm.set()
            await release_first_vlm.wait()
        return await orig_describe(images, **kwargs)

    vision.describe = gated_describe  # type: ignore[method-assign]

    first = _vehicle_body()
    second = _vehicle_body()
    second["event"] = "evt-lpr-concurrent-2"
    first_url = url if first_succeeds else "http://127.0.0.1:1/fail"
    first_deadline = 1e12 if first_succeeds else 0.0

    async with aiohttp.ClientSession() as session:
        worker._session = session
        t1 = asyncio.create_task(
            worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", first, first_url, 0.0, first_deadline))
        )
        await first_in_vlm.wait()
        fake.plates = [dataclasses.replace(parked, text=second_text)]
        t2 = asyncio.create_task(
            worker._run_recognize_keyframes(_QueuedJob(2, 1, "recognizeKeyFrames", second, url, 0.0, 1e12))
        )
        try:
            await asyncio.sleep(0.05)
            # Job 2 must wait for Job 1's in-flight plate claim before invoking the VLM.
            assert len(vision.calls) == 0
        finally:
            release_first_vlm.set()
            await asyncio.gather(t1, t2)

    if first_succeeds:
        assert [set(item["parts"]) for item in received] == [{"ram", "lpr", "920001"}, {"ram"}]
        assert vision.calls[0]["people"] == []
        assert vision.calls[0]["vehicles"] == ["Colin's Tesla (vehicle identified by license plate ABC1234)"]
        assert vision.calls[1]["people"] == []
        assert vision.calls[1]["vehicles"] == []
        assert worker.status()["lprUploads"] == 1
    else:
        assert [set(item["parts"]) for item in received] == [{"ram", "lpr", "920001"}]
        assert vision.calls[1]["people"] == []
        expected = (
            "Colin's Tesla (vehicle identified by license plate ABC1234)"
            if second_text == "ABC1234"
            else f"the vehicle with license plate {second_text} (read by license plate recognition)"
        )
        assert vision.calls[1]["vehicles"] == [expected]
        assert worker.status()["lprUploads"] == 1


async def test_lpr_part_omitted_without_plates_or_native_protect(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG, logger="keystone.worker")
    calls: list[dict[str, Any]] = []

    async def capture(url, payload, images=None, extra_json_parts=None):
        calls.append({"payload": payload, "images": images, "extra": extra_json_parts})

    # No plate recognized -> no lpr part
    worker, _fake, _v = _lpr_worker(tmp_path / "a", [])
    worker._post_ram_callback = capture  # type: ignore[method-assign]
    await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", _vehicle_body(), "u", 0.0, 1e12))
    assert calls[-1]["extra"] is None and calls[-1]["images"] == []

    # native_protect off -> plate still names the vehicle for captions, but no lpr part
    worker, _fake, vision = _lpr_worker(tmp_path / "b", [_plate("ABC1234", 0.93, 12345)], native=False)
    worker._post_ram_callback = capture  # type: ignore[method-assign]
    await worker._run_recognize_keyframes(_QueuedJob(2, 0, "recognizeKeyFrames", _vehicle_body(), "u", 0.0, 1e12))
    assert calls[-1]["extra"] is None
    assert vision.calls[0]["people"] == []
    assert vision.calls[0]["vehicles"] == ["Colin's Tesla (vehicle identified by license plate ABC1234)"]
    assert not any(message.startswith("LPR callback ") for message in caplog.messages)

    # Plain "video" ramType with vehicleMeta still carries the lpr part
    worker, _fake, _v = _lpr_worker(tmp_path / "c", [_plate("XYZ789", 0.9, 12345)])
    worker._post_ram_callback = capture  # type: ignore[method-assign]
    await worker._run_recognize_keyframes(
        _QueuedJob(2, 0, "recognizeKeyFrames", _vehicle_body("video"), "u", 0.0, 1e12)
    )
    assert set(calls[-1]["extra"]) == {"lpr"}
    assert [n for n, _ in calls[-1]["images"]] == ["920001"]


# ----------------------------------------------------------------------------------------------
# Feature flags + config
# ----------------------------------------------------------------------------------------------


def _control(cfg: Config, tmp_path: Path) -> ControlService:
    async def handler(env):
        return {"status": "queued"}

    return ControlService(
        cfg,
        DeviceStateStore(tmp_path / "ctl"),
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=handler,
        queue_status=lambda: {"queued": 0, "active": 0},
    )


def test_control_get_info_support_license_plate_recognition(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "s").resolve_defaults()
    flags = _control(cfg, tmp_path).get_info()["featureFlags"]
    assert flags["supportLicensePlateRecognition"] == {"enabled": False, "version": "v1"}
    cfg.lpr.enabled = True
    flags = _control(cfg, tmp_path).get_info()["featureFlags"]
    assert flags["supportLicensePlateRecognition"] == {"enabled": True, "version": "v1"}
    cfg.lpr.native_protect = False
    flags = _control(cfg, tmp_path).get_info()["featureFlags"]
    assert flags["supportLicensePlateRecognition"]["enabled"] is False


def test_stationary_apply_to_protect_config(tmp_path, monkeypatch):
    env = "KEYSTONE_LPR_STATIONARY_APPLY_TO_PROTECT"
    monkeypatch.delenv(env, raising=False)
    assert LprConfig().stationary_apply_to_protect is False
    path = tmp_path / "config.yaml"
    for value, expected in (("true", True), ('"off"', False), ('"yes"', True)):
        path.write_text(f"state_dir: {tmp_path}\nlpr:\n  stationary_apply_to_protect: {value}\n")
        assert load_config(path).lpr.stationary_apply_to_protect is expected
    for value, expected in (("0", False), ("ON", True)):
        monkeypatch.setenv(env, value)
        assert load_config(path).lpr.stationary_apply_to_protect is expected


def test_lpr_config_defaults_validation_and_env(tmp_path: Path, monkeypatch):
    cfg = Config(state_dir=tmp_path / "s").resolve_defaults()
    assert cfg.lpr.enabled is False and cfg.lpr.native_protect is True
    assert cfg.lpr.model_dir == str(cfg.state_dir / "models" / "lpr")
    assert (cfg.lpr.detector, cfg.lpr.ocr_model) == ("yolox_tiny", "cct_s_v2")
    assert cfg.lpr.stationary_cooldown_seconds == 3600
    assert (cfg.lpr.min_det_score, cfg.lpr.min_ocr_confidence) == (0.45, 0.65)
    assert (cfg.lpr.min_plate_chars, cfg.lpr.max_plate_chars, cfg.lpr.min_plate_px, cfg.lpr.max_frames) == (
        3, 10, 24, 6,
    )  # fmt: skip

    for key, bad in (
        ("threads", 0),
        ("min_det_score", 1.5),
        ("min_ocr_confidence", 0.0),
        ("min_plate_chars", 11),
        ("min_plate_px", 2),
        ("max_frames", 0),
        ("detector", "yolo-v9-t-384"),
        ("ocr_model", "nope"),
    ):
        bad_cfg = Config(state_dir=tmp_path / "s")
        setattr(bad_cfg.lpr, key, bad)
        with pytest.raises(ValueError):
            bad_cfg.resolve_defaults()

    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path / "env"))
    monkeypatch.setenv("KEYSTONE_LPR_ENABLED", "true")
    monkeypatch.setenv("KEYSTONE_LPR_NATIVE_PROTECT", "0")
    monkeypatch.setenv("KEYSTONE_LPR_DETECTOR", "YOLOX-S")
    monkeypatch.setenv("KEYSTONE_LPR_OCR_MODEL", "cct_xs_v2")
    monkeypatch.setenv("KEYSTONE_LPR_THREADS", "3")
    monkeypatch.setenv("KEYSTONE_LPR_MIN_OCR_CONFIDENCE", "0.8")
    monkeypatch.setenv("KEYSTONE_LPR_MAX_FRAMES", "4")
    monkeypatch.setenv("KEYSTONE_LPR_STATIONARY_COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("KEYSTONE_LPR_MODEL_DIR", str(tmp_path / "m"))
    env_cfg = load_config()
    assert env_cfg.lpr.enabled is True and env_cfg.lpr.native_protect is False
    assert env_cfg.lpr.detector == "yolox_s" and env_cfg.lpr.ocr_model == "cct_xs_v2"
    assert env_cfg.lpr.threads == 3 and env_cfg.lpr.min_ocr_confidence == 0.8
    assert env_cfg.lpr.max_frames == 4 and env_cfg.lpr.model_dir == str(tmp_path / "m")
    assert env_cfg.lpr.stationary_cooldown_seconds == 0


@pytest.mark.parametrize("invalid", [True, False, -1, -0.5, "-5"])
def test_lpr_config_rejects_invalid_stationary_cooldowns(invalid):
    cfg = Config(lpr=LprConfig(stationary_cooldown_seconds=invalid))
    with pytest.raises(ValueError, match=r"^lpr\.stationary_cooldown_seconds must be >= 0$"):
        cfg.validate_lpr()


def test_lpr_config_from_yaml(tmp_path: Path, monkeypatch):
    for key in list(__import__("os").environ):
        if key.startswith("KEYSTONE_"):
            monkeypatch.delenv(key, raising=False)
    path = tmp_path / "c.yaml"
    path.write_text(
        f"state_dir: {tmp_path / 'y'}\nlpr:\n  enabled: true\n  min_plate_px: 30\n"
        '  detector: yolox_s\n  stationary_cooldown_seconds: "90"\n',
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.lpr.enabled is True and cfg.lpr.min_plate_px == 30 and cfg.lpr.detector == "yolox_s"
    assert cfg.lpr.stationary_cooldown_seconds == 90


# ----------------------------------------------------------------------------------------------
# AI Port: licensePlate feature, ChangeSmartDetectSettings, EventSmartDetect leave payload
# ----------------------------------------------------------------------------------------------


class _FakeDetector:
    async def prepare(self) -> None:
        return None

    async def detect(
        self, image_bytes: bytes, *, confidence_threshold: float | None = None
    ) -> list[Detection]:
        return []


def _aiport(tmp_path: Path, *, lpr: Any = None, enabled: bool = True, native: bool = True) -> AiPortService:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.lpr.enabled = enabled
    cfg.lpr.native_protect = native
    cfg.resolve_defaults()
    return AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector(), lpr=lpr)  # type: ignore[arg-type]


def test_aiport_features_advertise_license_plate(tmp_path: Path):
    shared = _FakeLpr([])
    assert "licensePlate" in _aiport(tmp_path / "a", lpr=shared)._features_payload()["smartDetect"]
    assert "licensePlate" not in _aiport(tmp_path / "b", lpr=None)._features_payload()["smartDetect"]
    assert "licensePlate" not in _aiport(tmp_path / "c", lpr=shared, native=False)._features_payload()["smartDetect"]
    assert "licensePlate" not in _aiport(tmp_path / "d", lpr=shared, enabled=False)._features_payload()["smartDetect"]
    svc = _aiport(tmp_path / "e", lpr=shared)
    assert svc.lpr is shared  # same instance as the AI Key worker: no duplicate model RAM


def test_aiport_change_smart_detect_settings_keeps_license_plate(tmp_path: Path):
    svc = _aiport(tmp_path, lpr=_FakeLpr([]))
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    assert cam.enabled_types == {"person", "vehicle", "animal"}
    svc._cameras["CAM1"] = cam
    cam.tracker = SmartDetectTracker(
        device_id="CAM1", snapshots=SnapshotRingBuffer(), allowed_types=svc._tracker_types(cam)
    )
    assert not cam.tracker.lpr_enabled
    svc._handle_smart_detect_settings(
        {"deviceID": "CAM1", "objectTypes": ["person", "vehicle", "licensePlate", "bogus"]}
    )
    assert cam.enabled_types == {"person", "vehicle", "licensePlate"}
    assert cam.tracker.lpr_enabled
    # licensePlate alone still tracks vehicles (plates are read off vehicle tracks)
    svc._handle_smart_detect_settings({"deviceID": "CAM1", "objectTypes": ["licensePlate"]})
    assert cam.enabled_types == {"licensePlate"}
    assert cam.tracker.allowed_types == {"licensePlate", "vehicle"}
    svc._handle_smart_detect_settings({"deviceID": "CAM1", "objectTypes": ["vehicle"]})
    assert not cam.tracker.lpr_enabled
    # Without a shared recognizer, licensePlate is retained but does not force vehicle tracking
    plain = _aiport(tmp_path / "plain", lpr=None)
    cam2 = PairedCameraState(device_id="CAM2", stream_url="rtsp://127.0.0.1/s2", enabled_types={"licensePlate"})
    assert plain._tracker_types(cam2) == {"licensePlate"}


def test_aiport_change_smart_detect_settings_logs_payload_at_debug(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    svc = _aiport(tmp_path)
    payload = {"deviceID": "CAM1", "enableSmartDetect": [], "zones": {"1": {"objectTypes": ["person"]}}}
    with caplog.at_level(logging.INFO, logger="keystone.aiport"):
        svc._handle_smart_detect_settings(payload)
    assert "ChangeSmartDetectSettings payload" not in caplog.text
    with caplog.at_level(logging.DEBUG, logger="keystone.aiport"):
        svc._handle_smart_detect_settings(payload)
    assert f"ChangeSmartDetectSettings payload: {json.dumps(payload)}" in caplog.text


def _vehicle_det(x: float = 0.2) -> Detection:
    return Detection(
        object_type="vehicle",
        confidence=0.9,
        box_1000=(int(x * 1000), 200, 400, 500),
        box_norm=(x, 0.2, x + 0.4, 0.7),
        vehicle_type="car",
    )


def _frame_jpeg() -> bytes:
    return _jpeg((320, 180), (120, 30, 30))


async def test_aiport_lpr_attaches_plate_to_vehicle_leave_payload(tmp_path: Path):
    plate = _plate("ARMSRNG", 0.91, None)
    plate.candidates = [("ARMSRNG", 0.91), ("ARMSRN6", 0.04)]
    fake = _FakeLpr([plate])
    svc = _aiport(tmp_path, lpr=fake)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    cam.enabled_types = {"person", "vehicle", "licensePlate"}
    svc._cameras["CAM1"] = cam
    cam.tracker = SmartDetectTracker(
        device_id="CAM1", snapshots=SnapshotRingBuffer(), allowed_types=svc._tracker_types(cam), confirm_hits=1
    )
    frame = _frame_jpeg()

    enter = cam.tracker.update([_vehicle_det()], frame, wall_ms=1000, stream_ms=0)
    assert enter[0]["edgeType"] == "enter" and enter[0]["descriptors"][0]["name"] == ""
    assert svc._lpr_ready_for(cam)
    await svc._run_lpr(cam, frame, 1000)
    assert cam.plates_recognized == 1
    kw, regions = fake.frames[-1]
    assert kw["vehicle_tracker_ids"] == [1000] and regions == [pytest.approx((0.2, 0.2, 0.6, 0.7))]

    moving = cam.tracker.update([_vehicle_det(0.3)], frame, wall_ms=1600, stream_ms=600)
    assert moving[0]["descriptors"][0]["name"] == "ARMSRNG"

    # Locked (>= 0.88): no re-scan of this vehicle track
    assert cam.tracker.lpr_candidates(1600, lock_conf=LPR_LOCK_CONFIDENCE) == []

    leave = cam.tracker.update([], frame, wall_ms=9000, stream_ms=8000)[0]
    assert leave["edgeType"] == "leave"
    snap = leave["smartDetectSnapshots"][0]
    assert snap["smartDetectSnapshotType"] == "vehicle"
    assert snap["smartDetectSnapshotName"] == "ARMSRNG"
    attrs = leave["trackerIDAttrMap"]["1000"]
    assert attrs["trackerId"] == 1000 and attrs["objectType"] == "vehicle"
    assert attrs["confidence"] == 90 and attrs["zone"] == [1]
    assert attrs["matchedName"] == "ARMSRNG"
    assert attrs["namesTopK"] == ["ARMSRNG", "0.910000", "ARMSRN6", "0.040000"]
    assert all(type(v) is str for v in attrs["namesTopK"])
    assert attrs["topKCandidate"] == [
        {"name": "ARMSRNG", "confidence": 0.91},
        {"name": "ARMSRN6", "confidence": 0.04},
    ]
    validate_attribute_schema({k: v for k, v in attrs.items() if k not in {"trackerId", "confidence", "zone"}})
    assert leave["descriptors"][0]["name"] == "ARMSRNG"


async def test_aiport_lpr_gated_by_settings_and_readiness(tmp_path: Path):
    fake = _FakeLpr([_plate("ARMSRNG", 0.95, None)])
    svc = _aiport(tmp_path, lpr=fake)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    svc._cameras["CAM1"] = cam
    cam.tracker = SmartDetectTracker(
        device_id="CAM1", snapshots=SnapshotRingBuffer(), allowed_types=svc._tracker_types(cam), confirm_hits=1
    )
    # licensePlate not enabled by Protect -> no LPR, and no plate fields on leave
    assert not svc._lpr_ready_for(cam)
    cam.tracker.update([_vehicle_det()], _frame_jpeg(), wall_ms=1000, stream_ms=0)
    assert cam.tracker.lpr_candidates(1000, lock_conf=LPR_LOCK_CONFIDENCE) == []
    leave = cam.tracker.update([], _frame_jpeg(), wall_ms=9000, stream_ms=8000)[0]
    assert "smartDetectSnapshotName" not in leave["smartDetectSnapshots"][0]
    assert "matchedName" not in leave["trackerIDAttrMap"]["1000"]

    cam.enabled_types = {"vehicle", "licensePlate"}
    assert svc._lpr_ready_for(cam)
    fake.ready = False
    assert not svc._lpr_ready_for(cam)


def test_tracker_set_plate_keeps_best_read():
    tracker = SmartDetectTracker(
        device_id="C", snapshots=SnapshotRingBuffer(), allowed_types={"vehicle", "licensePlate"}, confirm_hits=1
    )
    tracker.update([_vehicle_det()], _frame_jpeg(), wall_ms=1, stream_ms=0)
    assert tracker.set_plate(1000, "ABC123", 0.7, [("ABC123", 0.7)])
    assert not tracker.set_plate(1000, "ABC128", 0.6, [("ABC128", 0.6)])
    assert tracker.set_plate(1000, "ABC123", 0.8, [("ABC123", 0.8)])
    assert tracker._tracks[1000].plate_text == "ABC123" and tracker._tracks[1000].plate_conf == 0.8
    assert not tracker.set_plate(4242, "ZZZ999", 0.99, [])
    for _ in range(20):
        tracker.note_lpr_attempt(1000)
    assert tracker.lpr_candidates(1, lock_conf=0.99) == []  # attempt budget exhausted


def test_consensus_boosts_repeated_reads_and_keeps_observed_geometry():
    reads = [_plate(s, 0.94, 9, i) for i, s in enumerate(["6RTM197", "6RTML97", "6RTML97"])]
    result = lpr_mod.aggregate_plate_reads(reads)
    assert result.text == "6RTML97" and result.confidence > 0.94
    assert result.candidates[0] == (result.text, result.confidence)
    assert result.timestamp_ms in (1, 2) and reads[1].confidence == 0.94

    tracker = lpr_mod.PlateVoteTracker(max_reads=2)
    assert tracker.consensus() is None
    for read in reads:
        tracker.add(read)
    assert tracker.consensus().text == "6RTML97"


def test_positional_vote_can_reconstruct_unseen_text():
    reads = [_plate(t, 0.82, None) for t in ["8PQT809", "8PQX803", "8PAT803"]]
    assert lpr_mod.aggregate_plate_reads(reads).text == "8PQT803"


@pytest.mark.parametrize(("original", "corrected"), [
    ("8PQTO03", "8PQT003"), ("9XCHI79", "9XCH179"), ("ABC1B34", "ABC1834"),
    ("9QS1S34", "9QS1534"), ("9X12Z45", "9X12245"), ("AB61234", "ABG1234"),
])
def test_format_requires_close_positional_evidence(original, corrected):
    read = _plate(original, 0.9, None)
    read.candidates = [(original, 0.9), (corrected, 0.895)]
    assert lpr_mod.aggregate_plate_reads([read]).text == corrected
    read.candidates[1] = (corrected, 0.8)
    assert lpr_mod.aggregate_plate_reads([read]).text == original
    assert lpr_mod.aggregate_plate_reads([_plate("ARMSRNG", 0.99, 1)]).text == "ARMSRNG"


def test_crop_quality_weights_can_overturn_count():
    poor = _plate("ABC1234", 0.70, 9)
    poor.det_score = 0.55
    good = _plate("ABC1284", 0.92, 9)
    buf = io.BytesIO()
    sharp = np.indices((48, 160)).sum(axis=0) % 2
    Image.fromarray((sharp * 255).astype(np.uint8)).save(buf, "JPEG")
    good.crop_jpeg = buf.getvalue()
    assert lpr_mod.aggregate_plate_reads([poor, poor, poor, good]).text == good.text


@pytest.mark.parametrize("higher", [0, 1])
def test_small_plate_ocr_compares_raw_and_enhanced_once(monkeypatch, higher):
    rec = _ready_recognizer()
    sizes = []

    def ocr(crops):
        sizes.extend(c.size for c in crops)
        return [
            lpr_mod.OcrRead([(name, 0.97 if i == higher else 0.73)])
            for i, name in enumerate(["RAW123", "SR123"])
        ]

    monkeypatch.setattr(rec, "_ocr", ocr)
    detections = rec.detect_plates_in_frame_sync(_frame(240, 160))
    assert len(detections) == 1 and detections[0].text == ["RAW123", "SR123"][higher]
    assert sizes[1] == tuple(3 * v for v in sizes[0])
    assert Image.open(io.BytesIO(detections[0].crop_jpeg)).size == sizes[0]


async def test_recognize_frames_voted_skips_ambiguous_frames(monkeypatch):
    rec = _ready_recognizer()
    a = _plate("ARMSRNG", 0.95, None)
    b = _plate("9XCH879", 0.99, None)
    detections = iter([[], [a], [b, a], [a]])

    async def detect(data, regions):
        return next(detections)

    monkeypatch.setattr(rec, "detect_plates_in_frame", detect)
    result = await rec.recognize_frames_voted([b"frame"] * 4)
    assert result.text == a.text and result.confidence > a.confidence
    assert await rec.recognize_frames_voted([]) is None


def test_same_frame_does_not_corroborate_its_own_read(monkeypatch):
    rec = _ready_recognizer()
    a = _plate("ABC1234", 0.8, 3)
    monkeypatch.setattr(rec, "detect_plates_in_frame_sync", lambda *args, **kwargs: [a, a])
    result = rec.analyze_frames_sync([(10, b"frame", [(3, (0, 0, 1, 1))])])
    assert result.best.confidence == pytest.approx(a.confidence)


def test_consensus_excludes_other_lengths_from_positional_vote():
    reads = [_plate(s, 0.8, 1) for s in ["ARMSRNG", "ARMSRNG", "ARMSRN"]]
    result = lpr_mod.aggregate_plate_reads(reads)
    assert result.text == "ARMSRNG" and "ARMSRN" in dict(result.candidates)


# ----------------------------------------------------------------------------------------------
# Plate formats: one registry, gated by the OCR region head, ranked by slot probabilities
# ----------------------------------------------------------------------------------------------

_DE = lpr_mod.resolve_plate_formats(["de"])


def _regional(
    text: str, region: str = "Germany", alt: dict[int, tuple[str, float]] | None = None, **kw: Any
) -> PlateDetection:
    read = _plate(text, 0.9, kw.pop("vid", None))
    read.candidates = [(text, 0.9)]
    read.char_probs = _slot_probs(text, 0.9, alt)[: len(text)]
    read.region, read.region_confidence = region, 0.99
    return dataclasses.replace(read, **kw)


@pytest.mark.parametrize(
    ("ocr_text", "alt", "expected"),
    [
        ("BA0123", {2: ("O", 0.05)}, "BAO123"),  # the report: O before the number read as 0
        ("DDX01", {3: ("O", 0.05)}, "DDXO1"),  # a regular number never starts at 0
        ("S1A123", {1: ("I", 0.05)}, "SIA123"),  # digit inside the letter block
        ("6AB123", {0: ("G", 0.05)}, "GAB123"),  # 6 can be G or B: the OCR probability decides
        ("6AB123", {0: ("B", 0.05)}, "BAB123"),
        ("BA0123", None, "BA0123"),  # O and D equally likely: leave it
        ("HHAB1234E", None, "HHAB1234E"),  # nine characters: no single fix is legal
    ],
)
def test_german_format_fixes_impossible_reads(ocr_text, alt, expected):
    assert lpr_mod.aggregate_plate_reads([_regional(ocr_text, alt=alt)], _DE).text == expected


def test_implied_fix_must_be_the_ocrs_runner_up():
    """An impossible read is fixed only to the OCR's most likely letter at that spot."""
    # A confident misread: the O gets 0.05%, still the likeliest letter (typical of real reads).
    sure = _regional("BA0123", alt={2: ("O", 0.0005)})
    sure.char_probs = _slot_probs("BA0123", 0.9994, {2: ("O", 0.0005)})[:6]
    assert lpr_mod.aggregate_plate_reads([sure], _DE).text == "BAO123"
    # Another letter is likelier than the look-alike: leave the read alone.
    other = _regional("BA0123", alt={2: ("O", 0.01)})
    other.char_probs[2, OCR_ALPHABET.index("Q")] = 0.03
    assert lpr_mod.aggregate_plate_reads([other], _DE).text == "BA0123"
    # The look-alike has next to nothing: below the floor.
    nothing = _regional("BA0123")
    nothing.char_probs = _slot_probs("BA0123", 0.99995, {2: ("O", 0.00005)})[:6]
    assert lpr_mod.aggregate_plate_reads([nothing], _DE).text == "BA0123"
    no_probs = _regional("BA0123", alt={2: ("O", 0.05)}, char_probs=None)
    assert lpr_mod.aggregate_plate_reads([no_probs], _DE).text == "BA0123"
    # A close beam alternative is evidence of its own, whatever the averaged probability.
    nothing.candidates = [("BA0123", 0.9), ("BAO123", 0.895)]
    assert lpr_mod.aggregate_plate_reads([nothing], _DE).text == "BAO123"


@pytest.mark.parametrize(
    "valid",
    [
        "B04123",  # short-term plate (03/04)
        "M06123",  # red dealer plate
        "K07123",  # red classic plate
        "B1234",  # authority plate: district and digits only
        "BP12345",  # federal police
        "THW81234",
        "Y123456",  # Bundeswehr
        "Y1234",
        "Y81234",
        "MA81234",  # could be MAB1234, but MA 81234 is a legal authority plate
        "HHA8123E",  # electric suffix
        "B1234A",  # export plate
        "01234",  # diplomatic corps
    ],
)
def test_german_format_keeps_legal_special_plates(valid):
    assert lpr_mod.aggregate_plate_reads([_regional(valid, alt={1: ("O", 0.05)})], _DE).text == valid


def test_format_only_applies_to_its_region():
    """Foreign plates keep their text, and without a region a fix needs evidence from the reads."""
    for plate, region in (
        ("1ABC123", "Belgium"),
        ("1AB1234", "Czech Republic"),
        ("ZH12345", "Switzerland"),
        ("WA12345", "Poland"),
    ):
        read = _regional(plate, region, alt={0: ("I", 0.05)})
        assert lpr_mod.aggregate_plate_reads([read], lpr_mod.resolve_plate_formats(["us", "de"])).text == plate
    assert lpr_mod.aggregate_plate_reads([_regional("BA0123", "Austria")], _DE).text == "BA0123"
    assert lpr_mod.aggregate_plate_reads([_regional("BA0123", "")], _DE).text == "BA0123"
    evidenced = _regional("BA0123", "", alt={2: ("O", 0.05)})
    evidenced.candidates = [("BA0123", 0.9), ("BAO123", 0.895)]
    assert lpr_mod.aggregate_plate_reads([evidenced], _DE).text == "BAO123"
    # A region the format does not cover switches the US rules off as well.
    us = _regional("ABC1B34", "Germany")
    us.candidates = [("ABC1B34", 0.9), ("ABC1834", 0.895)]
    assert lpr_mod.aggregate_plate_reads([us]).text == "ABC1B34"
    us.region = "United States"
    assert lpr_mod.aggregate_plate_reads([us]).text == "ABC1834"


def test_region_needs_most_of_the_vote():
    reads = [_regional("BA0123", "Germany", alt={2: ("O", 0.05)}), _regional("BA0123", "Poland")]
    assert lpr_mod.aggregate_plate_reads(reads, _DE).text == "BA0123"
    # Two thirds of the vote picks the German formats, so a swap the beams support applies.
    reads.append(_regional("BA0123", "Germany", alt={2: ("O", 0.05)}))
    for read in reads:
        read.candidates = [("BA0123", 0.9), ("BAO123", 0.895)]
    assert lpr_mod.aggregate_plate_reads(reads, _DE).text == "BAO123"


def test_no_evidence_fix_needs_a_confident_region():
    """Two thirds is enough to pick the formats, not to rewrite a read without evidence."""
    mixed = [_regional("BA0123", alt={2: ("O", 0.05)}) for _ in range(2)] + [_regional("BA0123", "Poland")]
    assert lpr_mod.aggregate_plate_reads(mixed, _DE).text == "BA0123"
    mostly = [_regional("BA0123", alt={2: ("O", 0.05)}) for _ in range(20)] + [_regional("BA0123", "Poland")]
    assert lpr_mod.aggregate_plate_reads(mostly, _DE).text == "BAO123"
    # The head's own confidence counts: a lone read labelled Germany at 0.85 stays as read.
    for plate, alt in (("BA0123", {2: ("O", 0.05)}), ("W12345A", {1: ("I", 0.05)}), ("1AB1234", {0: ("I", 0.05)})):
        unsure = _regional(plate, alt=alt, region_confidence=0.85)
        assert lpr_mod.aggregate_plate_reads([unsure], _DE).text == plate
    sure = _regional("BA0123", alt={2: ("O", 0.05)}, region_confidence=0.95)
    assert lpr_mod.aggregate_plate_reads([sure], _DE).text == "BAO123"


def test_contested_us_read_keeps_mains_confidence():
    """A fix the reads support is scored against the corrected text, as on main."""
    reads = [_plate("ABC1B34", 0.85, 7) for _ in range(5)] + [_plate("ABC1834", 0.86, 7) for _ in range(4)]
    for read in reads:
        read.candidates = [(read.text, read.confidence)]
    result = lpr_mod.aggregate_plate_reads(reads)
    assert result.text == "ABC1834"
    assert result.confidence == pytest.approx(0.792, abs=1e-3)
    assert result.confidence < LPR_LOCK_CONFIDENCE


@pytest.mark.parametrize(
    ("text", "beams", "region", "expected"),
    [
        ("ABC1B34", {"ABC1834": 0.895}, "", "ABC1834"),  # US serial fix with a close beam
        ("ABC1B34", {}, "", "ABC1B34"),  # no evidence, no region: left as read
        ("AB61234", {"ABG1234": 0.895, "ABB1234": 0.895}, "", "AB61234"),  # G or B: no clear winner
        ("ABCD234", {"ABC0234": 0.895}, "", "ABC0234"),  # D and 0 are look-alikes now
        ("ABC1B34", {"ABC1834": 0.895}, "Canada", "ABC1B34"),  # another region: no US rules
    ],
)
def test_default_us_behaviour(text, beams, region, expected):
    """Pin the default ``[us]`` path, with and without a region label."""
    read = _plate(text, 0.9, None)
    read.candidates = [(text, 0.9), *beams.items()]
    read.region, read.region_confidence = region, (0.99 if region else 0.0)
    assert lpr_mod.aggregate_plate_reads([read]).text == expected


def test_format_fix_keeps_the_ai_port_lock():
    """Unanimous reads keep their corroborated confidence after the format fix."""
    reads = [_regional("BA0123", alt={2: ("O", 0.05)}, vid=7) for _ in range(3)]
    result = lpr_mod.aggregate_plate_reads(reads, _DE)
    assert result.text == "BAO123" and result.confidence >= LPR_LOCK_CONFIDENCE
    tracker = lpr_mod.PlateVoteTracker(formats=_DE)
    for read in reads:
        tracker.add(read)
    assert tracker.consensus().text == "BAO123"


def test_plate_formats_config(tmp_path: Path, monkeypatch):
    assert len(lpr_mod.OCR_REGIONS) == 66 and lpr_mod.OCR_REGIONS[23] == "Germany"
    assert Config(state_dir=tmp_path / "s").resolve_defaults().lpr.plate_formats == ["us"]
    assert lpr_mod.normalize_plate_formats(" DE, us,de ") == ["de", "us"]
    assert lpr_mod.normalize_plate_formats([]) == []
    bad = Config(state_dir=tmp_path / "s")
    bad.lpr.plate_formats = ["de", "xx"]
    with pytest.raises(ValueError):
        bad.resolve_defaults()
    for key in list(__import__("os").environ):
        if key.startswith("KEYSTONE_"):
            monkeypatch.delenv(key, raising=False)
    path = tmp_path / "c.yaml"
    path.write_text(f"state_dir: {tmp_path / 'y'}\nlpr:\n  plate_formats: [de]\n", encoding="utf-8")
    assert load_config(path).lpr.plate_formats == ["de"]
    monkeypatch.setenv("KEYSTONE_LPR_PLATE_FORMATS", "us,DE")
    assert load_config(path).lpr.plate_formats == ["us", "de"]
    rec = LicensePlateRecognizer(LprConfig(enabled=True, plate_formats=["de"]))
    assert rec.plate_formats == _DE


class _RegionOcrSession(_FakeOcrSession):
    def __init__(self, text: str, alt: dict[int, tuple[str, float]], region_logits: bool) -> None:
        super().__init__(text, 0.9)
        self.alt = alt
        self.region_logits = region_logits

    def run(self, _outs, feeds):
        n = feeds["input"].shape[0]
        regions = np.zeros((n, 66), dtype=np.float32)
        regions[:, 23] = 8.0 if self.region_logits else 1.0
        probs = np.stack([_slot_probs(self.text, self.conf, self.alt) for _ in range(n)])
        return [probs, regions]


@pytest.mark.parametrize("region_logits", [False, True])
def test_ocr_region_and_char_probs_reach_the_vote(region_logits):
    rec = _ready_recognizer(plate_formats=["de"])
    rec._ocr_session = _RegionOcrSession("BA0123", {2: ("O", 0.05)}, region_logits)
    read = rec.detect_plates_in_frame_sync(_frame())[0]
    assert read.text == "BA0123" and read.region == "Germany" and read.region_confidence > 0.9
    assert read.char_probs.shape == (6, len(OCR_ALPHABET))
    assert read.char_probs[2, OCR_ALPHABET.index("O")] == pytest.approx(0.05)
    frames = [(1000 + i, _frame(), [(5, (0.0, 0.0, 1.0, 1.0))]) for i in range(2)]
    assert [p.text for p in rec.analyze_frames_sync(frames).plates] == ["BAO123"]


def test_fake_ocr_without_region_leaves_region_unknown():
    read = _ready_recognizer().detect_plates_in_frame_sync(_frame())[0]
    assert lpr_mod._plate_region([(read, 1.0)]) == ("", 0.0)


async def test_aiport_uses_the_recognizer_formats(tmp_path: Path):
    fake = _FakeLpr([_regional("BA0123", alt={2: ("O", 0.05)})])
    fake.plate_formats = _DE
    svc = _aiport(tmp_path, lpr=fake)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    cam.enabled_types = {"person", "vehicle", "licensePlate"}
    svc._cameras["CAM1"] = cam
    cam.tracker = SmartDetectTracker(
        device_id="CAM1", snapshots=SnapshotRingBuffer(), allowed_types=svc._tracker_types(cam), confirm_hits=1
    )
    frame = _frame_jpeg()
    cam.tracker.update([_vehicle_det()], frame, wall_ms=1000, stream_ms=0)
    await svc._run_lpr(cam, frame, 1000)
    moving = cam.tracker.update([_vehicle_det(0.3)], frame, wall_ms=1600, stream_ms=600)
    assert moving[0]["descriptors"][0]["name"] == "BAO123"


async def test_recognize_frames_voted_uses_the_recognizer_formats(monkeypatch):
    rec = _ready_recognizer(plate_formats=["de"])
    reads = iter([[_regional("BA0123", alt={2: ("O", 0.05)})] for _ in range(2)])

    async def detect(data, regions):
        return next(reads)

    monkeypatch.setattr(rec, "detect_plates_in_frame", detect)
    assert (await rec.recognize_frames_voted([b"frame"] * 2)).text == "BAO123"


def test_trackerless_reads_that_converge_are_reported_once(monkeypatch):
    rec = _ready_recognizer(plate_formats=["de"])
    reads = iter(
        [
            [_regional("BA0123", alt={2: ("O", 0.05)})],
            [dataclasses.replace(_regional("BAO123"), confidence=0.95)],
        ]
    )
    monkeypatch.setattr(rec, "detect_plates_in_frame_sync", lambda *a, **kw: next(reads))
    plates = rec.analyze_frames_sync([(1000, b"a", []), (1001, b"b", [])]).plates
    assert [(p.text, p.confidence) for p in plates] == [("BAO123", 0.95)]
