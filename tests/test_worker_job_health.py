"""Worker job health: a failure streak and its cause, not just lifetime totals."""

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


def test_status_reports_failure_streak_and_cause(tmp_path: Path) -> None:
    worker = _worker(tmp_path)
    status = worker.status()
    assert status["consecutiveFailed"] == 0
    assert status["lastError"] is None and status["lastSuccessAt"] is None

    cause = "MediaFetchError: Protect media GET /internal/aiprocessors/video/export returned HTTP 404"
    worker._record_job_failure("recognizeKeyFrames", "cam1", cause)
    worker._record_job_failure("recognizeKeyFrames", None, "expired before it could run")
    status = worker.status()
    assert status["consecutiveFailed"] == 2
    assert status["lastError"] == "recognizeKeyFrames: expired before it could run"
    assert status["lastErrorAt"] is not None

    worker._record_job_success()
    status = worker.status()
    assert status["consecutiveFailed"] == 0
    assert status["lastSuccessAt"] >= status["lastErrorAt"]
    assert status["lastError"] == "recognizeKeyFrames: expired before it could run"  # kept as history
