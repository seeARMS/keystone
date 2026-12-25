"""``vision.fallback``: a second caption backend for when the primary one is down.

Each backend is a complete :class:`~keystone.vlm.VisionClient`, so nothing learned about one server
(or its API key) reaches the other. A backend that fails is marked down and checked again in the
background, with a delay that doubles up to 15 minutes and never gives up.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import aiohttp
from keystone_perception.vlm import CameraNotAllowedError, VisionHTTPError, VisionResult

from .config import AccelerationConfig, VisionConfig
from .vlm import VisionClient

LOG = logging.getLogger(__name__)

RETRY_BASE_S = 60.0
RETRY_MAX_S = 900.0
# Kept back for the fallback even when it usually answers faster: its model may have to load first.
_MIN_RESERVE_S = 15.0
_MIN_ATTEMPT_S = 1.0
# With less of Protect's window left than this, the caption is late whatever happens.
_MIN_WINDOW_S = 5.0
# Protect also has to receive the caption before its window closes.
_CALLBACK_HEADROOM_S = 2.0
# Statuses that reject one request (an image too large, an unsupported field), not the server.
_REQUEST_REJECTED = frozenset({400, 413, 415, 422})


def create_vision_client(
    config: VisionConfig, *, acceleration: AccelerationConfig | None = None
) -> VisionClient | FailoverVisionClient:
    """The caption client for ``config``: a plain one, or a primary and fallback pair."""
    fallback = config.fallback_config()
    if fallback is None:
        return VisionClient(config, acceleration=acceleration)
    return FailoverVisionClient(
        VisionClient(config, acceleration=acceleration, has_fallback=True),
        VisionClient(fallback, acceleration=acceleration),
    )


def _is_outage(client: VisionClient, exc: Exception) -> bool:
    """Whether ``exc`` means the backend is down, rather than that it failed this one request."""
    if isinstance(exc, VisionHTTPError):
        return exc.status not in _REQUEST_REJECTED
    if isinstance(exc, aiohttp.ContentTypeError):  # a 200 that isn't JSON
        return False
    if isinstance(exc, (aiohttp.ClientError, TimeoutError)):
        return True
    return client.local is not None and not client.ready


class _Backend:
    """One vision client and its circuit breaker."""

    def __init__(self, role: str, client: VisionClient) -> None:
        self.role = role
        self.client = client
        self.down = False
        self.last_error: str | None = None
        self.last_error_at: int | None = None
        self.retry_at: int | None = None
        self.captions = 0
        # Outages and failed checks since the last answer. A successful check doesn't reset it: a
        # server can list its models while every caption fails, and must still back off.
        self._failures = 0
        self._seconds: deque[float] = deque(maxlen=8)
        self._recovery: asyncio.Task[None] | None = None

    @property
    def label(self) -> str:
        return f"{self.client.config.provider} {self.model}"

    @property
    def model(self) -> str:
        return Path(self.client.config.model).name if self.client.local is not None else self.client.config.model

    @property
    def expected_seconds(self) -> float:
        """How long an answer may take, from the slowest recent one."""
        if not self._seconds:
            return self.client.config.timeout_seconds
        return max(_MIN_RESERVE_S, 1.25 * max(self._seconds))

    def succeeded(self, seconds: float) -> None:
        self.captions += 1
        self._seconds.append(seconds)
        self._failures = 0
        self.last_error = None
        self._stop_recovery()
        if self.down:
            self._mark_up()

    def failed(self, error: str, *, outage: bool) -> None:
        self.last_error = error
        self.last_error_at = int(time.time() * 1000)
        if not outage or self.down:
            return
        self.down = True
        self._failures += 1
        LOG.warning(
            "Vision %s (%s) is down, checking again in %.0fs: %s",
            self.role, self.label, self._retry_delay(), error,
        )
        self._recovery = asyncio.create_task(self._recover(), name=f"vision-{self.role}-recovery")

    def _retry_delay(self) -> float:
        return min(RETRY_BASE_S * 2 ** min(self._failures - 1, 10), RETRY_MAX_S)

    async def _recover(self) -> None:
        while True:
            delay = self._retry_delay()
            self.retry_at = int((time.time() + delay) * 1000)
            await asyncio.sleep(delay)
            try:
                up = await self.client.probe()
                responded, error = True, f"the server no longer lists {self.model}"
            except Exception as exc:
                up = False
                responded, error = isinstance(exc, (VisionHTTPError, ValueError)), _error_text(exc)
            # Some servers don't list every model, or refuse the list to a key that can caption. If this
            # one at least responds, let a caption decide in the end instead of leaving it down for good.
            if up or (responded and delay >= RETRY_MAX_S):
                self._mark_up()
                return
            self._failures += 1
            self.last_error = error
            self.last_error_at = int(time.time() * 1000)
            LOG.info(
                "Vision %s (%s) is still down, checking again in %.0fs: %s",
                self.role, self.label, self._retry_delay(), error,
            )

    def _mark_up(self) -> None:
        self.down = False
        self.retry_at = None
        LOG.info("Vision %s (%s) is back", self.role, self.label)

    def _stop_recovery(self) -> None:
        if self._recovery is not None:
            self._recovery.cancel()
            self._recovery = None

    async def close(self) -> None:
        recovery = self._recovery
        self._stop_recovery()
        if recovery is not None:
            await asyncio.gather(recovery, return_exceptions=True)
        await self.client.close()

    def status(self) -> dict[str, Any]:
        config, local = self.client.config, self.client.local
        return {
            "provider": config.provider,
            "model": self.model,
            "down": self.down,
            "lastError": self.last_error,
            "lastErrorAt": self.last_error_at,
            "retryAt": self.retry_at,
            "captions": self.captions,
            **({"local": local.status()} if local is not None else {}),
        }


def _error_text(exc: Exception) -> str:
    # The text of these is the whole URL, which can hold a password.
    if isinstance(exc, (aiohttp.InvalidURL, aiohttp.NonHttpUrlClientError)):
        return f"{type(exc).__name__}: check base_url"
    return f"{type(exc).__name__}: {exc}"[:500] if str(exc) else type(exc).__name__


class FailoverVisionClient:
    """Two vision clients behind the interface of one.

    ``vision.timeout_seconds`` covers a whole caption. The primary gets that time (or what is left
    of Protect's window) minus what the fallback is expected to need.
    """

    def __init__(self, primary: VisionClient, fallback: VisionClient) -> None:
        self.config = primary.config
        self.primary = _Backend("primary", primary)
        self.fallback = _Backend("fallback", fallback)
        self._backends = (self.primary, self.fallback)
        self._closing = False

    @property
    def enabled(self) -> bool:
        return True

    @property
    def local(self) -> Any:
        """The built-in model, whichever backend runs it (config allows one)."""
        return self.primary.client.local or self.fallback.client.local

    @property
    def ready(self) -> bool:
        return not all(backend.down for backend in self._backends)

    @property
    def last_error(self) -> str | None:
        """The primary's error while neither backend is up. ``status()`` has each one's own."""
        return None if self.ready else self.primary.last_error

    @property
    def json_ready(self) -> bool:
        return any(backend.client.json_ready for backend in self._backends)

    async def prepare(self) -> None:
        """Load the built-in model ahead of the first caption, retrying in the background if it fails."""
        for backend in self._backends:
            client = backend.client
            if client.local is None:
                continue
            await client.prepare()
            if not client.ready and not self._closing:
                backend.failed(client.last_error or "the local model did not load", outage=True)

    def begin_shutdown(self) -> None:
        self._closing = True
        for backend in self._backends:
            backend.client.begin_shutdown()

    async def close(self) -> None:
        self.begin_shutdown()
        for backend in self._backends:
            await backend.close()

    def status(self) -> dict[str, Any]:
        return {backend.role: backend.status() for backend in self._backends}

    async def describe(self, images: list[bytes], *, deadline: float | None = None, **options: Any) -> VisionResult:
        """:meth:`VisionClient.describe`, from whichever backend answers.

        ``deadline`` (``time.monotonic()``) is when Protect stops waiting for the caption.
        """
        backend, result = await self._first_answer(
            self._backends, lambda client: client.describe(images, **options), deadline
        )
        result.answered_by = {
            "role": backend.role, "provider": backend.client.config.provider, "model": backend.model,
        }
        return result

    async def generate_json(self, prompt: str, images: list[bytes], **options: Any) -> dict[str, Any]:
        backends = tuple(backend for backend in self._backends if backend.client.json_ready)
        _, result = await self._first_answer(
            backends, lambda client: client.generate_json(prompt, images, **options)
        )
        return result

    async def _first_answer[T](
        self,
        backends: tuple[_Backend, ...],
        ask: Callable[[VisionClient], Awaitable[T]],
        deadline: float | None = None,
    ) -> tuple[_Backend, T]:
        end = time.monotonic() + self.config.timeout_seconds
        errors: list[str] = []
        cause: Exception | None = None
        # A backend that is down only gets a try when the other one failed too.
        for backend in sorted(backends, key=lambda backend: backend.down):
            started = time.monotonic()
            limit = full_limit = end - started
            if errors and backend.down and limit < _MIN_ATTEMPT_S:
                break
            if backend is self.primary and not errors and len(backends) > 1:
                full_limit = self._primary_limit(limit)
                limit = self._primary_limit(self._within_window(limit, started, deadline))
            try:
                async with asyncio.timeout(limit):
                    result = await ask(backend.client)
            except CameraNotAllowedError:
                raise
            except Exception as exc:
                timed_out = isinstance(exc, TimeoutError) and not str(exc)
                error = f"no answer within {time.monotonic() - started:.0f}s" if timed_out else _error_text(exc)
                # Missing a window that Protect made very short doesn't mean the backend is down.
                rushed = timed_out and limit < min(_MIN_RESERVE_S, full_limit)
                backend.failed(error, outage=_is_outage(backend.client, exc) and not rushed)
                errors.append(f"{backend.role} ({backend.label}): {error}")
                cause = exc
                continue
            backend.succeeded(time.monotonic() - started)
            if errors:
                LOG.warning("Vision %s answered instead of %s", backend.role, errors[0])
            return backend, result
        raise RuntimeError("; ".join(errors)) from cause

    @staticmethod
    def _within_window(budget: float, now: float, deadline: float | None) -> float:
        if deadline is None:
            return budget
        window = deadline - _CALLBACK_HEADROOM_S - now
        # A caption that is already late is only for local history and can take its full time.
        return min(budget, window) if window > _MIN_WINDOW_S else budget

    def _primary_limit(self, budget: float) -> float:
        return budget - min(self.fallback.expected_seconds, budget / 2)
