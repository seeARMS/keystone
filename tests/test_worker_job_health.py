"""Caption job health: a failure streak and its cause, not just lifetime totals."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from keystone.config import Config
from keystone.worker import WorkerService


def _worker(tmp_path: Path) -> WorkerService:
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    return WorkerService(
        cfg,
        store=SimpleNamespace(mac="02AA11BB22CC", state={}),  # type: ignore[arg-type]
        vision=SimpleNamespace(enabled=False),  # type: ignore[arg-type]
        embedder=SimpleNamespace(),  # type: ignore[arg-type]
        vocab=SimpleNamespace(),  # type: ignore[arg-type]
        notifier=SimpleNamespace(),  # type: ignore[arg-type]
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="",
    )


def test_status_reports_caption_failure_streak_and_cause(tmp_path: Path) -> None:
    worker = _worker(tmp_path)
    status = worker.status()
    assert status["captionConsecutiveFailed"] == 0
    assert status["captionLastError"] is None and status["captionLastSuccessAt"] is None

    cause = "MediaFetchError: Protect media GET /internal/aiprocessors/video/export returned HTTP 404"
    worker._record_job_failure("recognizeKeyFrames", "cam1", cause)
    worker._record_job_failure("describeImage", None, "expired before it could run")
    status = worker.status()
    assert status["captionConsecutiveFailed"] == 2
    assert status["captionLastError"] == "describeImage: expired before it could run"
    assert status["captionLastErrorAt"] is not None

    worker._record_job_success("on_demand")
    status = worker.status()
    assert status["captionConsecutiveFailed"] == 0
    assert status["captionLastSuccessAt"] >= status["captionLastErrorAt"]
    assert status["captionLastError"] == "describeImage: expired before it could run"  # kept as history


def test_other_job_types_neither_mask_nor_fake_caption_failures(tmp_path: Path) -> None:
    worker = _worker(tmp_path)
    worker._record_job_failure("recognizeKeyFrames", "cam1", "OllamaError: connection refused")
    for op in ("speechToText", "enhanceImage", "indexImages", "segment", "reverify"):
        worker._record_job_success(op)  # an unrelated success must not clear the caption streak
    assert worker.status()["captionConsecutiveFailed"] == 1

    worker._record_job_success("recognizeKeyFrames")
    for _ in range(5):
        worker._record_job_failure("speechToText", "cam1", "boom")  # nor fake one
    status = worker.status()
    assert status["captionConsecutiveFailed"] == 0
    assert status["captionLastError"] == "recognizeKeyFrames (camera=cam1): OllamaError: connection refused"
