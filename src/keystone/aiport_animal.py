"""Verify YOLOX animal candidates with the image encoder already used for search."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

import numpy as np

from .aiport_detector import Detection, _iou_norm
from .aiport_motion import Box
from .aiport_package import pad_box_norm
from .config import AiPortConfig
from .embedder import Embedder, OllamaTextEmbedder, l2_normalize

LOG = logging.getLogger(__name__)
AnimalDecision = tuple[float, Box, bool]


class AnimalVerifier:
    def __init__(self, config: AiPortConfig, embedder: Embedder | None) -> None:
        self.config = config
        self.embedder = embedder
        self._prompts: np.ndarray | None = None
        self._pending: asyncio.Task[list[bool] | None] | None = None
        self._retry_after = 0.0
        self.checked = self.rejected = self.cached = self.unverified = 0

    def status(self) -> dict[str, int | bool]:
        return {
            "enabled": self.config.animal_clip_verify, "promptsReady": self._prompts is not None,
            "checked": self.checked, "rejected": self.rejected, "cached": self.cached, "unverified": self.unverified,
        }

    async def close(self) -> None:
        if self._pending is not None:
            # Cancelling to_thread would leave its native encoder using a closing session.
            await asyncio.shield(self._pending)

    async def _check(self, frame: bytes, boxes: list[Box], recent: list[AnimalDecision], now: float) -> list[bool] | None:
        assert self.embedder is not None
        split = len(self.config.animal_clip_positive_prompts)
        try:
            if self._prompts is None:
                texts = self.config.animal_clip_positive_prompts + self.config.animal_clip_negative_prompts
                batch = getattr(self.embedder, "embed_texts_batch", None)
                rows = await batch(texts) if batch else [await self.embedder.embed_text(text) for text in texts]
                if len(rows) != len(texts):
                    raise ValueError("Missing CLIP text embeddings")
                self._prompts = np.asarray([l2_normalize(row) for row in rows], dtype=np.float32)
            crops = await self.embedder.embed_image_crops(frame, [pad_box_norm(box, margin=0.25) for box in boxes])
            if len(crops) != len(boxes):
                raise ValueError("Missing CLIP image embeddings")
            scores = np.asarray([l2_normalize(row) for row in crops], dtype=np.float32) @ self._prompts.T
            margin = scores[:, :split].max(axis=1) - scores[:, split:].max(axis=1)
            keep = (margin >= self.config.animal_clip_min_margin).tolist()
            if self.config.animal_clip_cache_seconds:
                recent.extend((now, box, vote) for box, vote in zip(boxes, keep, strict=True))
                del recent[:-16]
            self.checked += len(keep)
            self.rejected += keep.count(False)
            return keep
        except Exception as exc:
            self._retry_after = time.monotonic() + 60
            LOG.warning("CLIP animal verification unavailable (%s); retrying in 60s", type(exc).__name__)
            return None
        finally:
            self._pending = None

    async def filter(
        self, frame: bytes, detections: list[Detection], recent: list[AnimalDecision], now: float,
        *, filter_fn: Callable[[Detection], bool] | None = None,
    ) -> list[Detection]:
        """Use only the current camera's cached decisions. Excess or late candidates pass through."""
        if not self.config.animal_clip_verify:
            return detections
        animals = [i for i, det in enumerate(detections)
                   if det.object_type == "animal" and (filter_fn is None or filter_fn(det))]
        if not animals:
            return detections
        if self.embedder is None or isinstance(self.embedder, OllamaTextEmbedder):
            self.unverified += len(animals)
            return detections

        rejected, pending = set(), []
        for i in animals:
            vote = next((keep for stamp, box, keep in reversed(recent)
                         if 0 <= now - stamp < self.config.animal_clip_cache_seconds
                         and _iou_norm(box, detections[i].box_norm) >= 0.8), None)
            if vote is None:
                pending.append(i)
            else:
                self.cached += 1
                if not vote:
                    rejected.add(i)

        if pending and self._pending is None and time.monotonic() >= self._retry_after:
            batch = pending[:2]
            self._pending = asyncio.create_task(self._check(frame, [detections[i].box_norm for i in batch], recent, now))
            try:
                # The encoder may still be running in a thread after the caller times out.
                # Keep its slot until completion so other cameras never queue behind it.
                votes = await asyncio.wait_for(asyncio.shield(self._pending), self.config.animal_clip_timeout_seconds)
            except TimeoutError:
                votes = None
            if votes is not None:
                rejected.update(i for i, keep in zip(batch, votes, strict=True) if not keep)
                pending = pending[len(batch):]
        self.unverified += len(pending)
        return [d for i, d in enumerate(detections) if i not in rejected] if rejected else detections
