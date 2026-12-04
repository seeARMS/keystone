"""Shared ONNX Runtime acceleration and FFmpeg hardware decode probes."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import AccelerationConfig

LOG = logging.getLogger(__name__)

ACCEL_PROVIDERS = ("auto", "cpu", "openvino", "coreml", "cuda", "migraphx")
OPENVINO_PRECISIONS = ("FP16", "FP32", "ACCURACY")
COREML_COMPUTE_UNITS = ("CPUAndNeuralEngine", "ALL", "CPUAndGPU", "CPUOnly")
COREML_MODEL_FORMATS = ("MLProgram", "NeuralNetwork")
MIGRAPHX_PRECISIONS = ("FP16", "FP32")
FFMPEG_HWACCEL_MODES = ("none", "auto", "vaapi", "videotoolbox")

OPENVINO_EP = "OpenVINOExecutionProvider"
COREML_EP = "CoreMLExecutionProvider"
CUDA_EP = "CUDAExecutionProvider"
MIGRAPHX_EP = "MIGraphXExecutionProvider"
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


def _provider_available(provider: str) -> bool:
    try:
        import onnxruntime as ort

        return provider in (ort.get_available_providers() or ())
    except Exception:
        return False


def openvino_available() -> bool:
    return _provider_available(OPENVINO_EP)


def coreml_available() -> bool:
    return sys.platform == "darwin" and _provider_available(COREML_EP)


def migraphx_available() -> bool:
    return _provider_available(MIGRAPHX_EP)


@lru_cache(maxsize=8)
def probe_videotoolbox(ffmpeg_path: str) -> bool:
    """Check whether the configured macOS FFmpeg advertises VideoToolbox decode."""
    if sys.platform != "darwin":
        return False
    try:
        result = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "videotoolbox" in result.stdout.splitlines()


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
    if isinstance(session, GuardedSession) and session.provider:
        return session.provider
    getter = getattr(session, "get_providers", None)
    providers = list(getter()) if callable(getter) else []
    if OPENVINO_EP in providers:
        return f"{OPENVINO_EP}({openvino_device})" if openvino_device else OPENVINO_EP
    if providers:
        return str(providers[0])
    return CPU_EP


def outputs_are_finite(outputs: list[Any]) -> bool:
    import numpy as np

    return bool(outputs) and all(
        np.isfinite(output).all()
        for output in outputs
        if np.issubdtype(np.asarray(output).dtype, np.inexact)
    )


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

    def __init__(
        self,
        session: Any,
        *,
        label: str,
        provider: str = "",
        cpu_fallback: Callable[[], Any] | None = None,
    ) -> None:
        self._backend = (session, cpu_fallback)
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
            out = self._run_with_fallback(*args, **kwargs)
        except Exception as exc:
            with self._lock:
                self.runs += 1
                self.failures += 1
                self.consecutive_failures += 1
                self.last_error = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]
                self.last_error_at = _now_ms()
            GPU_WATCHDOG.report(self.label, self.provider, self.last_error or "")
            raise
        with self._lock:
            self.runs += 1
            self.consecutive_failures = 0
            self.last_success_at = _now_ms()
        if provider_uses_gpu(self.provider):
            GPU_WATCHDOG.report_success()
        return out

    def _run_with_fallback(self, *args: Any, **kwargs: Any) -> Any:
        session, cpu_fallback = self._backend
        if cpu_fallback is None:
            return session.run(*args, **kwargs)
        try:
            outputs = session.run(*args, **kwargs)
            if not outputs_are_finite(outputs):
                raise ValueError("non-finite inference output")
            return outputs
        except Exception as exc:
            with self._lock:
                if session is self.wrapped:
                    LOG.warning("%s failed on %s: %s; switching to CPU", self.label, self.provider, exc)
                    self._backend = (cpu_fallback(), None)
                    self.provider = CPU_EP
            return self.wrapped.run(*args, **kwargs)

    @property
    def failing(self) -> bool:
        return self.consecutive_failures >= FAILING_AFTER

    @property
    def wrapped(self) -> Any:
        return self._backend[0]

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes not found on the wrapper: delegate to the session.
        return getattr(self.wrapped, name)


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


# ---------------------------------------------------------------------------
# GPU device loss: detect it, restart for a fresh GPU context, fall back to CPU
# if it keeps happening.
# ---------------------------------------------------------------------------

#: Process exit code meaning "the GPU context was lost; restart me" (EX_TEMPFAIL).
GPU_LOSS_EXIT_CODE = 75
#: Device-lost errors from GPU sessions within ``_LOSS_WINDOW_S`` that confirm the loss.
_LOSS_THRESHOLD = 3
_LOSS_WINDOW_S = 120.0
_STATE_FILE = "gpu-device-loss.json"

# What OpenVINO's GPU plugin reports once the kernel has reset the engine and banned the
# process's OpenCL context (seen on Intel xe after "Engine memory CAT error"), plus the
# Level Zero / generic device-lost spellings.
_DEVICE_LOST_RE = re.compile(
    r"CL_OUT_OF_RESOURCES|CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST|CL_DEVICE_NOT_AVAILABLE"
    r"|CL_INVALID_COMMAND_QUEUE|ZE_RESULT_ERROR_DEVICE_LOST|DEVICE_LOST",
    re.IGNORECASE,
)


def is_device_lost_error(message: str) -> bool:
    """True for errors that mean the GPU context is gone (not a bad input or shape)."""
    return bool(_DEVICE_LOST_RE.search(message or ""))


def provider_uses_gpu(provider: str) -> bool:
    """True when a session label runs on an OpenVINO GPU (or a device list including it)."""
    device = extract_openvino_device(provider or "")
    return bool(device) and "GPU" in device.upper()


def exit_for_restart(code: int = GPU_LOSS_EXIT_CODE) -> None:
    """Flush logs and leave immediately so the supervisor starts a fresh process.

    A graceful shutdown can hang on teardown of the dead GPU context (systemd had to
    SIGKILL Keystone after its 90 s stop timeout on 2026-12-02), so skip it.
    """
    for handler in logging.getLogger().handlers:
        try:
            handler.flush()
        except Exception:
            pass
    sys.stderr.flush()
    os._exit(code)


class GpuWatchdog:
    """Turns a lost GPU context into a supervised restart, with a restart-loop guard.

    After the kernel resets the GPU engine it bans the faulting OpenCL context. All
    OpenVINO GPU sessions in the process share that context and every later run fails,
    and recreating sessions in-process reuses it, so only a new process recovers.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.enabled = False
        self.state_path: Path | None = None
        self.max_restarts = 3
        self.window_minutes = 30
        self.suspended = False
        self.restart_history: list[int] = []
        self._losses: deque[float] = deque()
        self.loss_detected_at: int | None = None
        self.loss_label: str | None = None
        self.loss_error: str | None = None
        self.triggered = False
        self.stopping = False
        self.suspended_after = 0
        self.handler: Callable[[int], None] | None = None

    def configure(
        self,
        state_dir: str | Path,
        *,
        enabled: bool = True,
        max_restarts: int = 3,
        window_minutes: int = 30,
    ) -> None:
        """Load restart history; suspend the GPU if it was lost too often recently."""
        with self._lock:
            handler = self.handler
            self.reset()
            self.handler = handler
            self.enabled = bool(enabled)
            self.max_restarts = max(1, int(max_restarts))
            self.window_minutes = max(1, int(window_minutes))
            self.state_path = Path(state_dir) / _STATE_FILE
            self.restart_history = self._read_history()
            recent = self._recent(self.restart_history)
            self.suspended = self.enabled and len(recent) >= self.max_restarts
            self.suspended_after = len(recent) if self.suspended else 0
        if self.suspended:
            LOG.error(
                "GPU suspended: Keystone restarted %d times in %d min after losing the GPU, "
                "so all models run on the CPU this time. Restart Keystone to try the GPU again.",
                len(recent),
                self.window_minutes,
            )

    def clear_history(self) -> None:
        """Forget past GPU-loss restarts (an operator stopped Keystone on purpose).

        Automatic recovery exits via ``os._exit`` and never reaches this, so only a
        deliberate stop or restart (SIGTERM/SIGINT) re-enables the GPU on the next start.
        """
        with self._lock:
            # Also disarm: an in-flight inference failing during teardown must not
            # exit with the restart code and re-record the history just cleared.
            self.stopping = True
            self.restart_history = []
            path = self.state_path
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            LOG.warning("Could not clear GPU restart history %s: %s", path, exc)

    def _read_history(self) -> list[int]:
        if self.state_path is None:
            return []
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return [int(t) for t in data.get("restarts", []) if isinstance(t, (int, float))]
        except (OSError, ValueError, TypeError, AttributeError):
            return []

    def _recent(self, restarts: list[int]) -> list[int]:
        cutoff = _now_ms() - self.window_minutes * 60_000
        return sorted(t for t in restarts if t >= cutoff)

    def _record_restart(self) -> None:
        if self.state_path is None:
            return
        history = sorted([*self._read_history(), _now_ms()])[-max(20, self.max_restarts) :]
        self.restart_history = history
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"restarts": history}), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError as exc:
            LOG.warning("Could not record GPU restart in %s: %s", self.state_path, exc)

    def report_success(self) -> None:
        """A GPU run succeeded, so the context is alive: earlier errors were not a loss."""
        with self._lock:
            self._losses.clear()

    def report(self, label: str, provider: str, error: str) -> None:
        """Called by GuardedSession on every failed run."""
        if self.stopping or not provider_uses_gpu(provider) or not is_device_lost_error(error):
            return
        now = time.monotonic()
        with self._lock:
            self._losses.append(now)
            while self._losses and now - self._losses[0] > _LOSS_WINDOW_S:
                self._losses.popleft()
            if self.triggered or len(self._losses) < _LOSS_THRESHOLD:
                return
            self.triggered = True
            self.loss_detected_at = _now_ms()
            self.loss_label = label
            self.loss_error = error[:_MAX_ERROR_CHARS]
            handler = self.handler if self.enabled else None
        LOG.critical(
            "GPU context lost: %d device-lost errors in %.0f s (latest from %s: %s). "
            "Every GPU model in this process will keep failing until it restarts.",
            _LOSS_THRESHOLD,
            _LOSS_WINDOW_S,
            label,
            error.splitlines()[0][:300] if error else "",
        )
        if not self.enabled:
            LOG.critical("acceleration.restart_on_gpu_loss is off; staying up with the GPU unusable.")
            return
        self._record_restart()
        if handler is None:
            LOG.critical("No restart handler installed (not running as the daemon); not exiting.")
            return
        LOG.critical(
            "Exiting with code %d so the supervisor (systemd Restart=on-failure, Docker "
            "restart policy) starts Keystone with a new GPU context.",
            GPU_LOSS_EXIT_CODE,
        )
        handler(GPU_LOSS_EXIT_CODE)

    def status(self) -> dict[str, Any]:
        return {
            "restartOnLoss": self.enabled,
            "suspended": self.suspended,
            "suspendedAfterRestarts": self.suspended_after,
            # Recomputed on every read so restarts age out of the window while running.
            "recentRestarts": len(self._recent(self.restart_history)),
            "maxRestarts": self.max_restarts,
            "windowMinutes": self.window_minutes,
            "lossDetectedAt": self.loss_detected_at,
            "lossModel": self.loss_label,
            "lossError": self.loss_error,
        }


GPU_WATCHDOG = GpuWatchdog()


def _make_session_options(ort: Any, threads: int) -> Any:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opt_level = getattr(ort, "GraphOptimizationLevel", None)
    if opt_level is not None and hasattr(opt_level, "ORT_ENABLE_ALL"):
        opts.graph_optimization_level = opt_level.ORT_ENABLE_ALL
    return opts


# OpenVINO GPU hint that sets CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL on OpenCL USM
# allocations. That flag causes Intel compute-runtime (NEO) to bypass its 16 MiB
# device USM pool (UsmMemAllocPool::flagsAreAllowed rejects it), avoiding xe CCS
# page-fault / CAT-error engine resets where pooled tensors are packed flush
# against an unmapped pool upper bound (intel/compute-runtime#1017, #1064).
_OPENVINO_GPU_LARGE_ALLOCATIONS_CONFIG = json.dumps(
    {"GPU": {"GPU_ENABLE_LARGE_ALLOCATIONS": "YES"}}
)


def _device_targets_gpu(device: str) -> bool:
    """Return True if an OpenVINO device spec can schedule work on a GPU."""
    for token in re.split(r"[:,]", device or ""):
        base = token.strip().upper().split(".", 1)[0].split("_", 1)[0]
        if base == "GPU":
            return True
    return False


def _is_load_config_rejection(exc: Exception) -> bool:
    """Return True when an older OpenVINO/ORT rejected our injected ``load_config``."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "gpu_enable_large_allocations",
            "load_config",
            "supported properties",
            "unsupported property",
            "unknown option",
        )
    )


def _session_dropped_openvino(session: Any) -> bool:
    """Return True when ORT silently dropped OpenVINOExecutionProvider on init."""
    getter = getattr(session, "get_providers", None)
    if not callable(getter):
        return False
    return OPENVINO_EP not in list(getter() or ())


def build_openvino_provider_options(
    *,
    device: str,
    cache_dir: str = "",
    precision: str = "",
    threads: int = 2,
    gpu_large_allocations: bool = True,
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
    if gpu_large_allocations and _device_targets_gpu(dev):
        opts["load_config"] = _OPENVINO_GPU_LARGE_ALLOCATIONS_CONFIG
    return opts


def _coreml_options(path: Path, acceleration: AccelerationConfig, ort_version: str) -> dict[str, str]:
    options = {
        "MLComputeUnits": acceleration.coreml_compute_units,
        "ModelFormat": acceleration.coreml_model_format,
    }
    if acceleration.coreml_cache_dir:
        try:
            # ORT can fall back to hashing only the model filename. Isolate models
            # and invalidate their compiled artifacts when weights or options change.
            stat = path.stat()
            key = hashlib.sha256(
                repr((path.resolve(), stat.st_size, stat.st_mtime_ns, ort_version, options)).encode()
            ).hexdigest()
            cache = Path(acceleration.coreml_cache_dir) / key
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            options["ModelCacheDirectory"] = str(cache)
        except OSError as exc:
            LOG.warning("Could not prepare CoreML cache for %s: %s", path.name, exc)
    return options


class _SerializedSession:
    """Runs one session's inferences one at a time and forwards everything else.

    Overlapping runs on one MIGraphX session return wrong results (separate sessions
    are fine).
    """

    def __init__(self, session: Any) -> None:
        self._session = session
        self._lock = threading.Lock()

    def run(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._session.run(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def _migraphx_options(acceleration: AccelerationConfig) -> dict[str, str]:
    fp16 = acceleration.migraphx_precision == "FP16"
    options = {"migraphx_fp16_enable": "1" if fp16 else "0"}
    if acceleration.migraphx_cache_dir:
        # Compiled programs are keyed by graph, GPU arch and input shapes, but not by
        # precision, so each precision needs its own directory.
        cache = Path(acceleration.migraphx_cache_dir) / acceleration.migraphx_precision.lower()
        try:
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            options["migraphx_model_cache_dir"] = str(cache)
        except OSError as exc:
            LOG.warning("Could not prepare MIGraphX cache %s: %s", cache, exc)
    return options


def create_onnx_session(
    model_path: str | Path,
    *,
    threads: int = 2,
    acceleration: AccelerationConfig | None = None,
    allow_openvino: bool = True,
    allow_coreml: bool = False,
    allow_cuda: bool = False,
    allow_migraphx: bool = False,
    label: str = "",
) -> tuple[Any, str]:
    """Return a guarded ONNX session and its initial provider label."""
    import onnxruntime as ort

    path_str = str(model_path)
    tag = label or Path(model_path).name
    n_threads = max(1, int(threads))

    provider_mode = normalize_accel_provider(
        getattr(acceleration, "provider", "auto") if acceleration is not None else "auto"
    )
    if tag in getattr(acceleration, "cpu_models", ()):
        provider_mode = "cpu"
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
    gpu_large_allocations = (
        bool(getattr(acceleration, "openvino_gpu_large_allocations", True))
        if acceleration is not None
        else True
    )

    available = list(ort.get_available_providers() or ())

    def create_cpu() -> Any:
        return ort.InferenceSession(
            path_str, _make_session_options(ort, n_threads), providers=[CPU_EP]
        )

    def create_with_cpu_fallback(ep: str, options: dict[str, str]) -> tuple[GuardedSession, str]:
        session = ort.InferenceSession(
            path_str,
            _make_session_options(ort, n_threads),
            providers=[ep, CPU_EP],
            provider_options=[options, {}],
        )
        active = session_provider_label(session)
        if active == ep:
            session.disable_fallback()
            if ep == MIGRAPHX_EP:
                session = _SerializedSession(session)
            return GuardedSession(session, label=tag, provider=active, cpu_fallback=create_cpu), active
        LOG.warning("%s session for %s initialized on %s", ep, tag, active)
        return guard_session(session, label=tag, provider=active), active

    if allow_cuda and provider_mode == "cuda" and not GPU_WATCHDOG.suspended:
        if CUDA_EP in available:
            # Limit arena growth and cuDNN workspace across concurrent model sessions.
            cuda_options = {
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "cudnn_conv_use_max_workspace": "0",
            }
            try:
                return create_with_cpu_fallback(CUDA_EP, cuda_options)
            except Exception as exc:
                LOG.warning("CUDA session init failed for %s: %s; falling back to CPU", tag, exc)
        else:
            LOG.warning("CUDAExecutionProvider requested for %s but unavailable; using CPU", tag)

    if allow_migraphx and provider_mode == "migraphx" and not GPU_WATCHDOG.suspended:
        if MIGRAPHX_EP in available:
            try:
                # Compiles the model for the GPU on first use, which can take minutes
                # without a cached program.
                return create_with_cpu_fallback(MIGRAPHX_EP, _migraphx_options(acceleration))
            except Exception as exc:
                LOG.warning("MIGraphX session init failed for %s: %s; falling back to CPU", tag, exc)
        else:
            LOG.warning("MIGraphXExecutionProvider requested for %s but unavailable; using CPU", tag)

    want_coreml = allow_coreml and acceleration is not None and (
        provider_mode == "coreml"
        or (provider_mode == "auto" and sys.platform == "darwin" and platform.machine() == "arm64")
    )
    if want_coreml:
        if sys.platform == "darwin" and COREML_EP in available:
            try:
                coreml_opts = _coreml_options(Path(model_path), acceleration, ort.__version__)
                return create_with_cpu_fallback(COREML_EP, coreml_opts)
            except Exception as exc:
                LOG.warning("CoreML session init failed for %s: %s; falling back to CPU", tag, exc)
        elif provider_mode == "coreml":
            LOG.warning("CoreMLExecutionProvider requested for %s but unavailable; using CPU", tag)

    want_ov = allow_openvino and provider_mode in {"auto", "openvino"} and not GPU_WATCHDOG.suspended

    if want_ov and OPENVINO_EP in available:
        ov_opts = build_openvino_provider_options(
            device=device,
            cache_dir=cache_dir,
            precision=precision,
            threads=n_threads,
            gpu_large_allocations=gpu_large_allocations,
        )
        sess: Any = None
        retry_without_load_config = False
        try:
            sess = ort.InferenceSession(
                path_str,
                _make_session_options(ort, n_threads),
                providers=[OPENVINO_EP, CPU_EP],
                provider_options=[ov_opts, {}],
            )
            if "load_config" in ov_opts and _session_dropped_openvino(sess):
                LOG.warning(
                    "OpenVINO silently fell back to %s for %s with GPU_ENABLE_LARGE_ALLOCATIONS "
                    "(device=%s, model=%s); retrying OpenVINO without load_config",
                    session_provider_label(sess),
                    tag,
                    ov_opts["device_type"],
                    Path(model_path).name,
                )
                sess = None
                retry_without_load_config = True
        except Exception as exc:
            if "load_config" in ov_opts and _is_load_config_rejection(exc):
                LOG.warning(
                    "OpenVINO rejected GPU_ENABLE_LARGE_ALLOCATIONS for %s (device=%s, model=%s): "
                    "%s; retrying OpenVINO without load_config",
                    tag,
                    ov_opts["device_type"],
                    Path(model_path).name,
                    exc,
                )
                retry_without_load_config = True
            else:
                LOG.warning(
                    "OpenVINO session init failed for %s (device=%s, model=%s): %s; "
                    "falling back to %s",
                    tag,
                    ov_opts["device_type"],
                    Path(model_path).name,
                    exc,
                    CPU_EP,
                )
        if retry_without_load_config:
            retry_opts = {k: v for k, v in ov_opts.items() if k != "load_config"}
            try:
                sess = ort.InferenceSession(
                    path_str,
                    _make_session_options(ort, n_threads),
                    providers=[OPENVINO_EP, CPU_EP],
                    provider_options=[retry_opts, {}],
                )
            except Exception as retry_exc:
                LOG.warning(
                    "OpenVINO session init failed for %s (device=%s, model=%s): %s; "
                    "falling back to %s",
                    tag,
                    retry_opts["device_type"],
                    Path(model_path).name,
                    retry_exc,
                    CPU_EP,
                )
        if sess is not None:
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
    elif want_ov and provider_mode == "openvino":
        LOG.warning(
            "OpenVINOExecutionProvider requested for %s but unavailable (available=%s); "
            "falling back to %s",
            tag,
            available,
            CPU_EP,
        )

    sess = create_cpu()
    active = session_provider_label(sess)
    return guard_session(sess, label=tag, provider=active), active
