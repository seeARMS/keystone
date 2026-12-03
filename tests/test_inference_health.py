"""Inference health: every ONNX session records its run outcomes, and face errors clear."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from keystone.config import Config
from keystone.face import FaceRecognizer
from keystone.ort_runtime import (
    CPU_EP,
    FAILING_AFTER,
    GuardedSession,
    create_onnx_session,
    guard_session,
    inference_health,
)


class _FakeSession:
    """Fails on demand; otherwise returns a fixed output."""

    def __init__(self) -> None:
        self.fail = False
        self.calls = 0

    def run(self, outputs: Any, feeds: Any) -> list[str]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("[ONNXRuntimeError] : 1 : FAIL : [GPU] CL_OUT_OF_RESOURCES exception.")
        return ["ok"]

    def get_inputs(self) -> list[str]:
        return ["input"]


def test_guarded_session_counts_runs_and_marks_failing_after_consecutive_errors() -> None:
    raw = _FakeSession()
    sess = GuardedSession(raw, label="test:counts", provider="OpenVINOExecutionProvider(GPU)")

    assert sess.run(None, {}) == ["ok"]
    assert sess.get_inputs() == ["input"]  # everything else is forwarded
    assert sess.wrapped is raw

    raw.fail = True
    for i in range(FAILING_AFTER):
        with pytest.raises(RuntimeError, match="CL_OUT_OF_RESOURCES"):
            sess.run(None, {})
        assert sess.failing is (i + 1 >= FAILING_AFTER)

    health = inference_health()["test:counts"]
    assert health["runs"] == FAILING_AFTER + 1
    assert health["failures"] == FAILING_AFTER
    assert health["consecutiveFailures"] == FAILING_AFTER
    assert health["failing"] is True
    assert health["provider"] == "OpenVINOExecutionProvider(GPU)"
    assert health["lastError"].startswith("RuntimeError: [ONNXRuntimeError]")
    assert health["lastErrorAt"] >= health["lastSuccessAt"]

    # One success clears the streak.
    raw.fail = False
    sess.run(None, {})
    health = inference_health()["test:counts"]
    assert health["consecutiveFailures"] == 0
    assert health["failing"] is False
    assert health["failures"] == FAILING_AFTER  # history is kept


def test_sessions_sharing_a_label_are_combined_and_dropped_when_released() -> None:
    a, b = _FakeSession(), _FakeSession()
    sa = guard_session(a, label="test:shared")
    sb = guard_session(b, label="test:shared")
    assert guard_session(sa, label="ignored") is sa  # idempotent

    b.fail = True
    for _ in range(FAILING_AFTER):
        with pytest.raises(RuntimeError):
            sb.run(None, {})
    sa.run(None, {})

    health = inference_health()["test:shared"]
    assert health["runs"] == FAILING_AFTER + 1
    assert health["failing"] is True  # any live session failing marks the label

    del sb, b
    gc.collect()
    assert inference_health()["test:shared"]["failing"] is False

    del sa
    gc.collect()
    assert "test:shared" not in inference_health()


def test_create_onnx_session_returns_a_guarded_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    class _Ort:
        def __init__(self, path: str, opts: Any = None, providers: Any = None, **_: Any) -> None:
            self.providers = providers

        def get_providers(self) -> list[str]:
            return list(self.providers)

        def run(self, *_: Any) -> list[int]:
            return [1]

    monkeypatch.setattr(ort, "InferenceSession", _Ort)
    monkeypatch.setattr(ort, "get_available_providers", lambda: [CPU_EP])
    sess, label = create_onnx_session(tmp_path / "m.onnx", label="test:factory")
    assert isinstance(sess, GuardedSession)
    assert label == CPU_EP
    assert sess.get_providers() == [CPU_EP]
    sess.run(None, {})
    assert inference_health()["test:factory"]["runs"] == 1


def _jpeg(width: int = 200, height: int = 200) -> bytes:
    from io import BytesIO

    buf = BytesIO()
    Image.new("RGB", (width, height), (40, 60, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def test_face_last_error_clears_after_a_successful_scan(tmp_path: Path) -> None:
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    cfg.faces.enabled = True
    rec = FaceRecognizer(cfg.faces)
    rec.analyzer.detect = lambda *_a, **_kw: []  # type: ignore[method-assign]
    rec.analyzer.embed_detections = lambda *_a, **_kw: None  # type: ignore[method-assign]
    rec.gallery.maybe_refresh = lambda: None  # type: ignore[method-assign]

    rec.last_error = "[ONNXRuntimeError] : 1 : FAIL : [GPU] CL_OUT_OF_RESOURCES exception."
    assert rec.status()["lastError"]

    result = rec.analyze_frames_sync([(1000, _jpeg(), [])])
    assert result.frames_scanned == 1
    assert rec.last_error is None
    assert rec.status()["lastError"] is None


def test_runtime_status_reports_inference_health(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from keystone.app import KeystoneRuntime

    cfg = Config(state_dir=tmp_path).resolve_defaults()
    runtime = KeystoneRuntime(cfg, embedder=SimpleNamespace(active_provider=CPU_EP))  # type: ignore[arg-type]
    keep = guard_session(_FakeSession(), label="test:status")
    keep.run(None, {})
    status = runtime.get_status()
    assert status["inference"]["test:status"]["runs"] == 1
    assert np.isscalar(status["inference"]["test:status"]["lastSuccessAt"])
