"""Shared ONNX Runtime / OpenVINO acceleration and FFmpeg VA-API probing helpers."""

from __future__ import annotations

import logging
import os
import threading
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import AccelerationConfig

LOG = logging.getLogger(__name__)

ACCEL_PROVIDERS = ("auto", "cpu", "openvino")
OPENVINO_PRECISIONS = ("FP16", "FP32", "ACCURACY")
FFMPEG_HWACCEL_MODES = ("none", "auto", "vaapi")

OPENVINO_EP = "OpenVINOExecutionProvider"
CPU_EP = "CPUExecutionProvider"


def normalize_accel_provider(value: str) -> str:
    key = str(value or "auto").strip().lower()
    if key not in ACCEL_PROVIDERS:
        raise ValueError(
            f"acceleration.provider must be one of {ACCEL_PROVIDERS} (got {value!r})"
        )
    return key


def normalize_openvino_precision(value: str) -> str:
    key = str(value or "").strip().upper()
    if not key:
        return ""
    if key not in OPENVINO_PRECISIONS:
        raise ValueError(
            f"acceleration.openvino_precision must be one of {OPENVINO_PRECISIONS} (got {value!r})"
        )
    return key


def normalize_ffmpeg_hwaccel(value: str) -> str:
    key = str(value or "none").strip().lower()
    if key not in FFMPEG_HWACCEL_MODES:
        raise ValueError(
            f"acceleration.ffmpeg_hwaccel must be one of {FFMPEG_HWACCEL_MODES} (got {value!r})"
        )
    return key


def openvino_available() -> bool:
    """Return True if onnxruntime reports OpenVINOExecutionProvider as available."""
    try:
        import onnxruntime as ort

        return OPENVINO_EP in (ort.get_available_providers() or ())
    except Exception:
        return False


def probe_vaapi_device(device: str) -> bool:
    """Return True if ``device`` exists and is readable and writable for VA-API decode."""
    if not device:
        return False
    return os.path.exists(device) and os.access(device, os.R_OK | os.W_OK)


def extract_openvino_device(provider_label: str) -> str | None:
    """Extract the device name from an ``OpenVINOExecutionProvider(<device>)`` label."""
    prefix = f"{OPENVINO_EP}("
    if provider_label.startswith(prefix) and provider_label.endswith(")"):
        dev = provider_label[len(prefix) : -1].strip()
        return dev or None
    return None


def session_provider_label(session: Any, *, openvino_device: str = "") -> str:
    """Return a clean human-readable provider label for an InferenceSession."""
    getter = getattr(session, "get_providers", None)
    providers = list(getter()) if callable(getter) else []
    if OPENVINO_EP in providers:
        return f"{OPENVINO_EP}({openvino_device})" if openvino_device else OPENVINO_EP
    if providers:
        return str(providers[0])
    return CPU_EP


# ---------------------------------------------------------------------------
# Inference health: every session records the outcome of each run().
# ---------------------------------------------------------------------------

#: Consecutive failed runs after which a model is reported as failing.
FAILING_AFTER = 3
_MAX_ERROR_CHARS = 2000

_REGISTRY: dict[str, weakref.WeakSet[GuardedSession]] = {}
_REGISTRY_LOCK = threading.Lock()


def _now_ms() -> int:
    return int(time.time() * 1000)


class GuardedSession:
    """An ``InferenceSession`` that records whether each ``run()`` succeeds.

    Everything else is forwarded to the wrapped session, so callers are unchanged.
    Before this, an inference error was only a per-call log line: a model that
    failed on every call still reported itself ready.
    """

    def __init__(self, session: Any, *, label: str, provider: str = "") -> None:
        self._session = session
        self.label = label
        self.provider = provider
        self.created_at = _now_ms()
        self.runs = 0
        self.failures = 0
        self.consecutive_failures = 0
        self.last_error: str | None = None
        self.last_error_at: int | None = None
        self.last_success_at: int | None = None
        self._lock = threading.Lock()
        with _REGISTRY_LOCK:
            _REGISTRY.setdefault(label, weakref.WeakSet()).add(self)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        try:
            out = self._session.run(*args, **kwargs)
        except Exception as exc:
            with self._lock:
                self.runs += 1
                self.failures += 1
                self.consecutive_failures += 1
                self.last_error = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]
                self.last_error_at = _now_ms()
            raise
        with self._lock:
            self.runs += 1
            self.consecutive_failures = 0
            self.last_success_at = _now_ms()
        return out

    @property
    def failing(self) -> bool:
        return self.consecutive_failures >= FAILING_AFTER

    @property
    def wrapped(self) -> Any:
        return self._session

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes not found on the wrapper: delegate to the session.
        return getattr(self._session, name)


def guard_session(session: Any, *, label: str, provider: str = "") -> GuardedSession:
    """Wrap ``session`` (idempotent) so its runs count toward ``inference_health()``."""
    if isinstance(session, GuardedSession):
        return session
    return GuardedSession(session, label=label, provider=provider)


def inference_health() -> dict[str, dict[str, Any]]:
    """Per-model run health, keyed by session label (e.g. ``face:scrfd_2.5g``).

    Sessions sharing a label (a model reloaded, or a helper copy) are combined:
    the label is failing if any live session is, and reports its newest error.
    """
    with _REGISTRY_LOCK:
        groups = {label: list(sessions) for label, sessions in _REGISTRY.items()}
    report: dict[str, dict[str, Any]] = {}
    for label, sessions in sorted(groups.items()):
        if not sessions:
            continue
        newest_error = max(sessions, key=lambda s: s.last_error_at or 0)
        newest = max(sessions, key=lambda s: s.created_at)
        report[label] = {
            "provider": newest.provider,
            "runs": sum(s.runs for s in sessions),
            "failures": sum(s.failures for s in sessions),
            "consecutiveFailures": max(s.consecutive_failures for s in sessions),
            "failing": any(s.failing for s in sessions),
            "lastError": newest_error.last_error,
            "lastErrorAt": newest_error.last_error_at,
            "lastSuccessAt": max((s.last_success_at or 0) for s in sessions) or None,
        }
    return report


def _make_session_options(ort: Any, threads: int) -> Any:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opt_level = getattr(ort, "GraphOptimizationLevel", None)
    if opt_level is not None and hasattr(opt_level, "ORT_ENABLE_ALL"):
        opts.graph_optimization_level = opt_level.ORT_ENABLE_ALL
    return opts


def build_openvino_provider_options(
    *,
    device: str,
    cache_dir: str = "",
    precision: str = "",
    threads: int = 2,
) -> dict[str, str]:
    """Build string-valued ONNX Runtime OpenVINOExecutionProvider options."""
    dev = (device or "AUTO:GPU,CPU").strip() or "AUTO:GPU,CPU"
    opts: dict[str, str] = {
        "device_type": dev,
        "num_of_threads": str(max(1, int(threads))),
    }
    if cache_dir:
        try:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            opts["cache_dir"] = str(cache_dir)
        except OSError as exc:
            LOG.warning("Could not create OpenVINO cache directory %s: %s", cache_dir, exc)
    prec = (precision or "").strip().upper()
    if prec and dev.upper() != "CPU":
        opts["precision"] = prec
    return opts


def create_onnx_session(
    model_path: str | Path,
    *,
    threads: int = 2,
    acceleration: AccelerationConfig | None = None,
    allow_openvino: bool = True,
    label: str = "",
) -> tuple[Any, str]:
    """Create an ``onnxruntime.InferenceSession`` with optional OpenVINO acceleration.

    Returns ``(session, active_provider_label)``. Any OpenVINO initialization failure logs a
    warning and transparently retries on ``CPUExecutionProvider`` so callers never crash.
    """
    import onnxruntime as ort

    path_str = str(model_path)
    tag = label or Path(model_path).name
    n_threads = max(1, int(threads))

    provider_mode = normalize_accel_provider(
        getattr(acceleration, "provider", "auto") if acceleration is not None else "auto"
    )
    device = (
        (getattr(acceleration, "openvino_device", "AUTO:GPU,CPU") or "AUTO:GPU,CPU").strip()
        if acceleration is not None
        else "AUTO:GPU,CPU"
    )
    cache_dir = (
        str(getattr(acceleration, "openvino_cache_dir", "") or "").strip()
        if acceleration is not None
        else ""
    )
    precision = (
        normalize_openvino_precision(getattr(acceleration, "openvino_precision", "FP16"))
        if acceleration is not None
        else "FP16"
    )

    available = list(ort.get_available_providers() or ())
    want_ov = allow_openvino and provider_mode in {"auto", "openvino"}

    if want_ov and OPENVINO_EP in available:
        ov_opts = build_openvino_provider_options(
            device=device,
            cache_dir=cache_dir,
            precision=precision,
            threads=n_threads,
        )
        try:
            sess = ort.InferenceSession(
                path_str,
                _make_session_options(ort, n_threads),
                providers=[OPENVINO_EP, CPU_EP],
                provider_options=[ov_opts, {}],
            )
            active = session_provider_label(sess, openvino_device=ov_opts["device_type"])
            sess = guard_session(sess, label=tag, provider=active)
            LOG.debug(
                "Created ONNX session for %s using %s (threads=%d, cache=%s)",
                tag,
                active,
                n_threads,
                ov_opts.get("cache_dir", "disabled"),
            )
            return sess, active
        except Exception as exc:
            LOG.warning(
                "OpenVINO session init failed for %s (device=%s, model=%s): %s; "
                "falling back to %s",
                tag,
                ov_opts["device_type"],
                Path(model_path).name,
                exc,
                CPU_EP,
            )
    elif want_ov and provider_mode == "openvino":
        LOG.warning(
            "OpenVINOExecutionProvider requested for %s but unavailable (available=%s); "
            "falling back to %s",
            tag,
            available,
            CPU_EP,
        )

    sess = ort.InferenceSession(
        path_str,
        _make_session_options(ort, n_threads),
        providers=[CPU_EP],
    )
    active = session_provider_label(sess)
    return guard_session(sess, label=tag, provider=active), active
