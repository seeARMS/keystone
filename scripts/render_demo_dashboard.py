#!/usr/bin/env python3
"""Render a 100% sanitized Keystone demo dashboard HTML for documentation screenshots.

The output is a static snapshot of the real dashboard bundle (open it straight from disk).
``--json`` also refreshes the fixture the dashboard's TypeScript tests run against.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from keystone.brand import APP_NAME, APP_VERSION  # noqa: E402
from keystone.web_ui import _render_dashboard  # noqa: E402


def _encode_thumb(img: Image.Image) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _synthetic_plate_thumb(plate_text: str = "7ABC123") -> str:
    """Draw a tiny crisp synthetic license plate crop (100% non-real demo asset)."""
    img = Image.new("RGB", (96, 96), (17, 22, 31))
    draw = ImageDraw.Draw(img)
    # Dark bumper framing
    draw.rectangle([0, 0, 95, 95], fill=(15, 21, 31))
    # Plate chassis
    draw.rounded_rectangle([8, 25, 88, 71], radius=5, fill=(235, 240, 246), outline=(56, 189, 248), width=2)
    draw.rectangle([10, 27, 86, 36], fill=(24, 59, 98))
    # Crisp synthetic registration text centered on plate
    draw.text((22, 45), plate_text, fill=(15, 23, 42))
    # Mounting bolts
    for cx in (16, 80):
        draw.ellipse([cx - 2, 30, cx + 2, 34], fill=(148, 163, 184))
    return _encode_thumb(img)


def _synthetic_face_thumb(accent: tuple[int, int, int] = (56, 189, 248)) -> str:
    """Draw a clean synthetic biometric scan tile (no real person photo)."""
    img = Image.new("RGB", (96, 96), (16, 23, 34))
    draw = ImageDraw.Draw(img)
    # Subtle depth rings
    draw.ellipse([10, 10, 86, 86], outline=(36, 46, 61), width=1)
    # Stylized head & shoulders silhouette
    draw.ellipse([32, 20, 64, 52], fill=(51, 65, 85), outline=accent, width=2)
    draw.pieslice([18, 54, 78, 106], start=180, end=360, fill=(38, 50, 68), outline=accent, width=2)
    # Detection corner brackets
    c = accent
    for x, y, dx, dy in ((14, 14, 12, 12), (82, 14, -12, 12), (14, 82, 12, -12), (82, 82, -12, -12)):
        draw.line([(x, y), (x + dx, y)], fill=c, width=2)
        draw.line([(x, y), (x, y + dy)], fill=c, width=2)
    return _encode_thumb(img)


# Fixed UTC reference timestamp: 2026-06-15T14:22:00Z. The snapshot is rendered "as of"
# this instant so relative times ("18s ago") read naturally in screenshots.
DEMO_BASE_TS = 1_781_533_320_000


def _demo_peer(url: str, name: str, ts: int, cameras: dict[str, tuple[str, int]]) -> dict[str, Any]:
    """One AI Port dashboard as the AI Key summarizes it in ``status.peers``."""
    cams = [{"deviceId": d, "name": n, "framesAnalyzed": f} for d, (n, f) in cameras.items()]
    return {
        "url": url,
        "name": name,
        "role": "aiport",
        "source": "mdns",
        "reachable": True,
        "error": None,
        "connected": True,
        "pairedCameras": len(cams),
        "framesAnalyzed": sum(c["framesAnalyzed"] for c in cams),
        "cameras": cams,
        "updatedAt": ts,
    }


def build_demo_data() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return realistic, strictly sanitized (demo_status, demo_events, demo_activity)."""
    base_ts = DEMO_BASE_TS

    cameras = {
        "021122334401": "Front Porch",
        "021122334402": "Driveway East",
        "021122334403": "Side Gate",
        "021122334404": "Backyard Patio",
        "021122334405": "Garage Entry",
        "021122334406": "Street View",
        "021122334407": "Courtyard",
    }

    demo_status: dict[str, Any] = {
        "app": APP_NAME,
        "version": APP_VERSION,
        "mac": "02AA11BB22CC",
        "advertiseIp": "192.0.2.10",
        "controllerHost": "192.0.2.1",
        "cameras": cameras,
        "acceleration": {
            "backend": "openvino",
            "provider": "OpenVINOExecutionProvider",
            "device": "GPU",
            "label": "OpenVINO · GPU",
            "precision": "FP16",
            "activeProviders": {
                "embeddingsVision": "OpenVINOExecutionProvider(GPU)",
                "embeddingsText": "OpenVINOExecutionProvider(GPU)",
                "aiportDetector": "OpenVINOExecutionProvider(GPU)",
                "faceDetector": "OpenVINOExecutionProvider(GPU)",
                "faceRecognizer": "OpenVINOExecutionProvider(GPU)",
                "lprDetector": "OpenVINOExecutionProvider(GPU)",
                "lprOcr": "OpenVINOExecutionProvider(GPU)",
                "faceEnhancer": "unloaded",
                "sttEncoder": "CPUExecutionProvider",
                "sttDecoder": "CPUExecutionProvider",
            },
        },
        "control": {
            "adopted": True,
            "connected": True,
            "connections": 1,
            "lastError": None,
            "consoleName": "Home NVR",
            "protectVersion": "7.4.112",
            "commands": {
                "recognizeKeyFrames": 412,
                "getTaskQueueInfo": 964,
                "speechToText": 22,
                "enhanceImage": 19,
                "RequestAI": 65,
            },
        },
        "search": {
            "connected": True,
            "lastError": None,
            "queriesServed": 84,
            "imageQueriesServed": 19,
        },
        "worker": {
            "queued": 0,
            "active": 0,
            "liveQueued": 0,
            "liveActive": 0,
            "completed": 186,
            "failed": 1,
            "avgLatencyMs": 4210,
            "lastLatencyMs": 3840,
            "retroactiveQueued": 18,
            "retroactiveActive": 1,
            "retroactiveCapacity": 32,
            "retroactiveCompleted": 142,
            "retroactiveFailed": 0,
            "retroactiveImagesIndexed": 412,
            "retroactiveImagesSkipped": 6,
            "enhance": 0,
            "enhanceCompleted": 19,
            "enhanceFailed": 0,
            "stt": 0,
            "sttQueued": 0,
            "sttActive": 0,
            "sttCompleted": 22,
            "sttFailed": 0,
            "sttSegments": 48,
            "sttEmpty": 4,
            "lprEvents": 49,
            "lprPlates": 34,
            "lprUploads": 29,
        },
        "vision": {
            "provider": "ollama",
            "model": "qwen3.5:9b",
            "baseUrl": "http://192.0.2.20:11434",
            "maxFrames": 3,
            "frameLayout": "3-frame strip",
        },
        "embeddings": {
            "enabled": True,
            "backend": "clip",
            "provider": "OpenVINOExecutionProvider",
            "device": "GPU",
            "quantization": "int8",
            "textModelLoaded": True,
            "lazyTextModel": True,
            "retroactiveProcessing": True,
            "retroactiveMaxQueued": 32,
        },
        "faces": {
            "enabled": True,
            "ready": True,
            "detector": "scrfd_2.5g",
            "recognizer": "w600k_r50",
            "minSimilarity": 0.45,
            "minMargin": 0.10,
            "nativeProtect": True,
            "eventsScanned": 128,
            "facesMatched": 47,
            "rejectedReasons": {
                "blurry": 14,
                "small": 9,
                "low_score": 4,
                "yaw": 3,
            },
            "lastError": None,
            "gallery": {
                "people": 2,
                "templates": 16,
                "perPerson": {"Alex": 9, "Sam": 7},
            },
        },
        "lpr": {
            "enabled": True,
            "ready": True,
            "nativeProtect": True,
            "detector": "yolox_tiny (faisalthaheem/open-lpr-models@aed0df35ec28, Apache-2.0)",
            "ocr": "cct_s_v2 (ankandrew/fast-plate-ocr@arg-plates, MIT)",
            "framesScanned": 214,
            "platesDetected": 39,
            "platesRecognized": 34,
            "eventsAnalyzed": 49,
            "aiKeyEvents": 49,
            "aiKeyPlates": 34,
            "aiKeyUploads": 29,
            "lastInferMs": 44,
            "lastError": None,
        },
        "stt": {
            "enabled": True,
            "backend": "onnx",
            "model": "whisper-base",
            "quantization": "int8",
            "ready": True,
            "transcriptions": 22,
            "completed": 22,
            "segments": 48,
            "empty": 4,
            "lastElapsedMs": 540,
            "avgElapsedMs": 580,
            "lastError": None,
        },
        "enhance": {
            "enabled": True,
            "backend": "gfpgan",
            "model": "GFPGANv1.4",
            "modelLoaded": True,
            "enhanced": 19,
            "failed": 0,
            "lastBackend": "gfpgan",
            "lastElapsedMs": 840,
            "lastError": None,
        },
        "aiport": {
            "enabled": True,
            "hostname": "keystone-aiport",
            "model": "UP AI PORT X",
            "sysid": "0xa5f5",
            "mac": "02DD33EE44FF",
            "adopted": True,
            "connected": True,
            "authenticated": True,
            "connections": 1,
            "lastError": None,
            "totalSmartEvents": 312,
            "totalAudioEvents": 24,
            "totalFaces": 19,
            "totalPlates": 14,
            "totalPackages": 8,
            "analyzeMaxWidth": 960,
            "audioVadEnabled": True,
            "audioVad": {"model": "snakers4/silero-vad@63d4a2a", "ready": True, "framesInferred": 148200},
            "audioClassifier": {"enabled": True, "ready": True, "model": "yamnet", "eventsEmitted": 9},
            "packageDetector": {"enabled": True, "ready": True, "model": "D-FINE-s", "detections": 8},
            "nativeFaces": True,
            "licensePlateRecognition": True,
            "pairedCameras": [
                {
                    "deviceId": "021122334401",
                    "name": "Front Porch",
                    "width": 1920,
                    "height": 1080,
                    "fps": 25,
                    "relayRunning": True,
                    "bytesSent": 1_782_000_000,
                    "channels": {
                        "video1": {"streamName": "cam01_high", "connected": True, "bytesSent": 1_240_000_000},
                        "video2": {"streamName": "cam01_med", "connected": True, "bytesSent": 424_000_000},
                        "video3": {"streamName": "cam01_low", "connected": True, "bytesSent": 118_000_000},
                    },
                    "enabledTypes": ["person", "vehicle", "animal", "face", "package"],
                    "audioSpeakEnabled": True,
                    "audioVadRunning": True,
                    "audioTypes": ["alrmSpeak", "alrmGlassBreak"],
                    "framesAnalyzed": 48_120,
                    "eventsEmitted": 64,
                    "audioEventsEmitted": 11,
                    "facesDetected": 9,
                    "platesRecognized": 0,
                    "packagesDetected": 6,
                },
                {
                    "deviceId": "021122334402",
                    "name": "Driveway East",
                    "width": 2560,
                    "height": 1440,
                    "fps": 20,
                    "relayRunning": True,
                    "bytesSent": 2_310_000_000,
                    "channels": {
                        "video1": {"streamName": "cam02_high", "connected": True, "bytesSent": 1_790_000_000},
                        "video2": {"streamName": "cam02_med", "connected": True, "bytesSent": 520_000_000},
                        "video3": {"streamName": "cam02_low", "connected": False, "bytesSent": 0},
                    },
                    "enabledTypes": ["person", "vehicle", "animal", "face", "licensePlate"],
                    "licensePlateEnabled": True,
                    "audioSpeakEnabled": False,
                    "framesAnalyzed": 44_890,
                    "eventsEmitted": 82,
                    "audioEventsEmitted": 0,
                    "facesDetected": 4,
                    "platesRecognized": 10,
                    "packagesDetected": 0,
                },
                {
                    "deviceId": "021122334403",
                    "name": "Side Gate",
                    "width": 1920,
                    "height": 1080,
                    "fps": 20,
                    "relayRunning": True,
                    "bytesSent": 918_000_000,
                    "channels": {
                        "video1": {"streamName": "cam03_high", "connected": True, "bytesSent": 698_000_000},
                        "video2": {"streamName": "cam03_med", "connected": True, "bytesSent": 220_000_000},
                    },
                    "enabledTypes": ["person", "animal", "face", "package"],
                    "audioSpeakEnabled": True,
                    "audioVadRunning": True,
                    "framesAnalyzed": 39_410,
                    "eventsEmitted": 37,
                    "audioEventsEmitted": 4,
                    "facesDetected": 3,
                    "platesRecognized": 0,
                    "packagesDetected": 2,
                },
                {
                    "deviceId": "021122334404",
                    "name": "Backyard Patio",
                    "width": 1920,
                    "height": 1080,
                    "fps": 20,
                    "relayRunning": True,
                    "bytesSent": 864_000_000,
                    "channels": {
                        "video1": {"streamName": "cam04_high", "connected": True, "bytesSent": 674_000_000},
                        "video2": {"streamName": "cam04_med", "connected": True, "bytesSent": 190_000_000},
                    },
                    "enabledTypes": ["person", "animal"],
                    "audioSpeakEnabled": True,
                    "audioVadRunning": True,
                    "audioTypes": ["alrmSpeak", "alrmBark"],
                    "framesAnalyzed": 41_205,
                    "eventsEmitted": 29,
                    "audioEventsEmitted": 7,
                    "facesDetected": 0,
                    "platesRecognized": 0,
                    "packagesDetected": 0,
                },
                {
                    "deviceId": "021122334405",
                    "name": "Garage Entry",
                    "width": 1920,
                    "height": 1080,
                    "fps": 25,
                    "relayRunning": True,
                    "bytesSent": 742_000_000,
                    "channels": {
                        "video1": {"streamName": "cam05_high", "connected": True, "bytesSent": 584_000_000},
                        "video2": {"streamName": "cam05_med", "connected": True, "bytesSent": 158_000_000},
                    },
                    "enabledTypes": ["person", "vehicle", "face", "licensePlate"],
                    "licensePlateEnabled": True,
                    "framesAnalyzed": 36_880,
                    "eventsEmitted": 41,
                    "audioEventsEmitted": 0,
                    "facesDetected": 3,
                    "platesRecognized": 4,
                    "packagesDetected": 0,
                },
                {
                    "deviceId": "021122334406",
                    "name": "Street View",
                    "width": 1920,
                    "height": 1080,
                    "fps": 15,
                    "relayRunning": True,
                    "bytesSent": 612_000_000,
                    "channels": {
                        "video1": {"streamName": "cam06_high", "connected": True, "bytesSent": 472_000_000},
                        "video2": {"streamName": "cam06_med", "connected": True, "bytesSent": 140_000_000},
                    },
                    "enabledTypes": ["person", "vehicle", "animal"],
                    "audioTypes": ["alrmSiren"],
                    "framesAnalyzed": 31_440,
                    "eventsEmitted": 46,
                    "audioEventsEmitted": 2,
                    "facesDetected": 0,
                    "platesRecognized": 0,
                    "packagesDetected": 0,
                },
                {
                    "deviceId": "021122334407",
                    "name": "Courtyard",
                    "width": 1920,
                    "height": 1080,
                    "fps": 15,
                    "relayRunning": True,
                    "bytesSent": 488_000_000,
                    "channels": {
                        "video1": {"streamName": "cam07_high", "connected": True, "bytesSent": 382_000_000},
                        "video2": {"streamName": "cam07_med", "connected": True, "bytesSent": 106_000_000},
                    },
                    "enabledTypes": ["person", "animal"],
                    "framesAnalyzed": 28_910,
                    "eventsEmitted": 13,
                    "audioEventsEmitted": 0,
                    "facesDetected": 0,
                    "platesRecognized": 0,
                    "packagesDetected": 0,
                },
            ],
        },
        # Standalone AI Port containers the AI Key found over mDNS.
        "peers": [
            _demo_peer(
                "http://192.0.2.21:8088",
                "aiport-garage",
                base_ts,
                {
                    "021122334411": ("Workshop", 31_840),
                    "021122334412": ("Barn Door", 28_215),
                    "021122334413": ("Garden Path", 26_902),
                },
            ),
            _demo_peer(
                "http://192.0.2.22:8088",
                "aiport-pool",
                base_ts,
                {"021122334414": ("Pool Deck", 19_377), "021122334415": ("Back Alley", 22_630)},
            ),
        ],
    }

    plate_thumb = _synthetic_plate_thumb("7ABC123")
    face_thumb = _synthetic_face_thumb((56, 189, 248))
    enh_thumb = _synthetic_face_thumb((16, 185, 129))

    demo_events: list[dict[str, Any]] = [
        {
            "timestamp": base_ts - 18_000,
            "cameraId": "021122334402",
            "cameraName": "Driveway East",
            "eventId": "evt-demo-01",
            "description": "Alex's silver SUV turns into the driveway and pulls up toward the garage.",
            "tags": ["silver", "suv", "vehicle", "driveway", "turning"],
            "identities": [
                {"name": "Alex's SUV", "source": "lpr", "kind": "vehicle", "plate": "7ABC123", "similarity": 0.982},
            ],
            "plates": {
                "framesScanned": 2,
                "detections": 1,
                "plates": [{"plate": "7ABC123", "confidence": 0.982, "detScore": 0.91}],
                "elapsedMs": 44,
            },
            "faces": {
                "framesScanned": 3,
                "detections": 2,
                "qualityFaces": 0,
                "rejectedReasons": {"small": 1, "yaw": 1},
            },
            "indexedObjects": 2,
            "elapsedMs": 3840,
        },
        {
            "timestamp": base_ts - 62_000,
            "cameraId": "021122334401",
            "cameraName": "Front Porch",
            "eventId": "evt-demo-02",
            "description": "Alex walks up the porch steps carrying a canvas tote bag and unlocks the door.",
            "tags": ["person", "bag", "porch", "walking", "jacket"],
            "identities": [
                {"name": "Alex", "source": "face", "similarity": 0.742, "margin": 0.28, "faces": 2},
            ],
            "faces": {
                "framesScanned": 4,
                "detections": 3,
                "qualityFaces": 2,
                "rejectedReasons": {"blurry": 1},
                "matches": [{"name": "Alex", "similarity": 0.742, "margin": 0.28}],
            },
            "indexedObjects": 1,
            "elapsedMs": 4120,
        },
        {
            "timestamp": base_ts - 125_000,
            "cameraId": "021122334401",
            "cameraName": "Front Porch",
            "eventId": "evt-demo-03",
            "type": "speechToText",
            "description": "Speech: Could you leave the box behind the planter? Thanks!",
            "transcript": "Could you leave the box behind the planter? Thanks!",
            "sttSegments": 2,
            "elapsedMs": 540,
        },
        {
            "timestamp": base_ts - 148_000,
            "cameraId": "021122334401",
            "cameraName": "Front Porch",
            "eventId": "evt-demo-04",
            "description": "UPS courier in brown uniform sets a medium cardboard package on the porch mat and walks away.",
            "tags": ["person", "ups", "delivery", "package", "box", "porch"],
            "identities": [],
            "indexedObjects": 2,
            "elapsedMs": 4380,
        },
        {
            "timestamp": base_ts - 240_000,
            "cameraId": "021122334403",
            "cameraName": "Side Gate",
            "eventId": "evt-demo-05",
            "description": "Sam walks along the side pathway toward the backyard carrying a watering can.",
            "tags": ["person", "pathway", "walking", "gate"],
            "identities": [
                {"name": "Sam", "source": "propagated", "similarity": 0.884, "fromCamera": "Front Porch", "secondsAgo": 28},
            ],
            "indexedObjects": 1,
            "elapsedMs": 3960,
        },
        {
            "timestamp": base_ts - 360_000,
            "cameraId": "021122334406",
            "cameraName": "Street View",
            "eventId": "evt-demo-06",
            "description": "White compact sedan drives past on the street from left to right.",
            "tags": ["white", "sedan", "car", "vehicle", "driving"],
            "plates": {
                "framesScanned": 3,
                "detections": 1,
                "plates": [{"plate": "8XYZ456", "confidence": 0.914, "detScore": 0.84}],
                "elapsedMs": 51,
            },
            "identities": [],
            "indexedObjects": 1,
            "elapsedMs": 4450,
        },
    ]

    demo_activity: list[dict[str, Any]] = [
        {**demo_events[0], "kind": "caption", "thumbnail": plate_thumb},
        {**demo_events[1], "kind": "caption", "thumbnail": face_thumb},
        {
            "timestamp": base_ts - 82_000,
            "kind": "enhance",
            "cameraId": "021122334401",
            "cameraName": "Front Porch",
            "eventId": "enh-demo-01",
            "backend": "gfpgan",
            "description": "Enhanced face crop via gfpgan (GFPGAN v1.4)",
            "elapsedMs": 840,
            "thumbnail": enh_thumb,
        },
        {**demo_events[2], "kind": "stt", "audioSeconds": 4.2},
        {
            "timestamp": base_ts - 142_000,
            "kind": "package",
            "source": "aiport",
            "cameraId": "021122334401",
            "cameraName": "Front Porch",
            "eventId": "pkg-demo-01",
            "tags": ["package", "porch"],
            "packageCount": 1,
            "description": "D-FINE detected 1 cardboard package delivered inside Front Porch zone.",
            "elapsedMs": 32,
        },
        {**demo_events[3], "kind": "caption"},
        {
            "timestamp": base_ts - 195_000,
            "kind": "audio",
            "source": "aiport",
            "cameraId": "021122334404",
            "cameraName": "Backyard Patio",
            "eventId": "aud-demo-01",
            "audioType": "alrmBark",
            "audioConfidence": 0.92,
            "leveldB": -19.4,
            "description": "YAMNet classified dog bark on Backyard Patio microphone.",
            "elapsedMs": 28,
        },
        {**demo_events[4], "kind": "caption"},
        {**demo_events[5], "kind": "caption"},
    ]

    return demo_status, demo_events, demo_activity


def build_demo_queue() -> list[dict[str, Any]]:
    """Synthetic events that "arrive" one by one while a ``--demo`` page is open."""
    return [
        {
            "kind": "caption",
            "cameraId": "021122334407",
            "cameraName": "Courtyard",
            "eventId": "evt-demo-q1",
            "description": "A tabby cat crosses the courtyard and hops up onto the garden bench.",
            "tags": ["cat", "animal", "bench", "courtyard"],
            "indexedObjects": 1,
            "elapsedMs": 3720,
        },
        {
            "kind": "stt",
            "cameraId": "021122334401",
            "cameraName": "Front Porch",
            "eventId": "stt-demo-q2",
            "description": "Speech: Hi, I have a delivery for number twelve. I'll leave it by the door.",
            "transcript": "Hi, I have a delivery for number twelve. I'll leave it by the door.",
            "sttSegments": 2,
            "audioSeconds": 3.6,
            "elapsedMs": 610,
        },
        {
            "kind": "package",
            "source": "aiport",
            "cameraId": "021122334401",
            "cameraName": "Front Porch",
            "eventId": "pkg-demo-q3",
            "tags": ["package", "envelope", "porch"],
            "packageCount": 1,
            "description": "D-FINE detected 1 padded envelope left beside the Front Porch door.",
            "elapsedMs": 31,
        },
        {
            "kind": "caption",
            "cameraId": "021122334405",
            "cameraName": "Garage Entry",
            "eventId": "evt-demo-q4",
            "description": "Sam's blue hatchback backs out of the garage and turns toward the street.",
            "tags": ["blue", "hatchback", "car", "vehicle", "garage"],
            "identities": [
                {"name": "Sam's hatchback", "source": "lpr", "kind": "vehicle", "plate": "5DEF789", "similarity": 0.961},
            ],
            "plates": {"plates": [{"plate": "5DEF789", "confidence": 0.961, "detScore": 0.88}]},
            "indexedObjects": 1,
            "elapsedMs": 4060,
        },
        {
            "kind": "audio",
            "source": "aiport",
            "cameraId": "021122334406",
            "cameraName": "Street View",
            "eventId": "aud-demo-q5",
            "audioType": "alrmSiren",
            "audioConfidence": 0.88,
            "description": "YAMNet classified a passing siren on the Street View microphone.",
            "elapsedMs": 27,
        },
        {
            "kind": "caption",
            "cameraId": "021122334401",
            "cameraName": "Front Porch",
            "eventId": "evt-demo-q6",
            "description": "Alex picks up the envelope from the porch and carries it inside.",
            "tags": ["person", "envelope", "porch", "door"],
            "identities": [{"name": "Alex", "source": "face", "similarity": 0.768, "margin": 0.31}],
            "faces": {"framesScanned": 4, "detections": 2, "qualityFaces": 2, "matches": [{"name": "Alex", "similarity": 0.768}]},
            "indexedObjects": 2,
            "elapsedMs": 3950,
        },
    ]


def demo_fixture() -> dict[str, Any]:
    """Demo payload in the dashboard's seed shape, minus thumbnails (used by the web tests)."""
    demo_status, demo_events, demo_activity = build_demo_data()

    def strip(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in item.items() if k != "thumbnail"} for item in items]

    return {
        "generatedAt": DEMO_BASE_TS,
        "status": demo_status,
        "events": strip(demo_events),
        "activity": strip(demo_activity),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Write rendered HTML to this path instead of stdout.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Render as a live-looking demo: no API polling, animated counters, queued events arrive over time.",
    )
    parser.add_argument(
        "--demo-link",
        default=None,
        help="With --demo, where the footer's 'Get Keystone' link points (e.g. https://keystone.armstr.ng).",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Also write the demo payload (without thumbnails) as JSON, e.g. web/src/test/fixtures/demo.json.",
    )
    args = parser.parse_args(argv)

    demo_status, demo_events, demo_activity = build_demo_data()
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(demo_fixture(), indent=1, ensure_ascii=False), encoding="utf-8"
        )
    demo = {"link": args.demo_link, "queue": build_demo_queue()} if args.demo else None
    html_text = _render_dashboard(
        demo_status, demo_events, demo_activity, generated_at_ms=DEMO_BASE_TS, demo=demo
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(html_text, encoding="utf-8")
    else:
        sys.stdout.write(html_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
