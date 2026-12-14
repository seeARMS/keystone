"""Single entrypoint: :func:`analyze_event` turns one event's frames into a PerceptionResult."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol

import aiohttp

from .adapters import MultimodalEmbedder, ObjectDetector
from .config import EngineConfig
from .crops import CaptionEvidence, TrackObservation, select_caption_evidence
from .reflection import _reflection_indices
from .types import (
    AnimalAssessment,
    BoundingBox,
    PerceptionRequest,
    PerceptionResult,
    PrimarySubject,
    VehicleAssessment,
)
from .vlm import SUBJECT_TYPES, VisionResult
from .wildlife import (
    PREDATORS,
    WildlifeClassifier,
    WildlifeResult,
    assess_animal_detail,
    consolidate_wildlife_crops,
    reconcile_wildlife_with_vlm,
    with_detected_animals,
)

HEADLINE_MAX_WORDS = 8
_SUBJECT_PRIORITY = ("person", "vehicle", "animal", "package")
_ATTRIBUTE_KEYS = {
    "person": ("clothing", "accessories", "carrier"),
    "vehicle": ("vehicle_color", "vehicle_make", "vehicle_type", "carrier"),
}


class VisionDescriber(Protocol):
    """What the pipeline needs from :class:`keystone_perception.vlm.VisionClient`."""

    async def describe(self, images: list[bytes], **kwargs: Any) -> VisionResult: ...


def headline_from(description: str, max_words: int = HEADLINE_MAX_WORDS) -> str:
    words = description.split()
    head = " ".join(words[:max_words])
    return head.rstrip(".,;:!") if len(words) > max_words else head


def _primary_subject(
    subjects: Sequence[str],
    attributes: Mapping[str, Any],
    animal: AnimalAssessment | None,
    detections: Sequence[BoundingBox],
) -> PrimarySubject | None:
    kind = next((s for s in _SUBJECT_PRIORITY if s in subjects), None)
    if kind is None:
        return None
    count = len({d.track_id for d in detections if d.label == kind and d.track_id is not None})
    entity = kind
    if kind == "animal" and animal is not None and animal.species:
        entity = animal.species
    elif kind == "vehicle" and attributes.get("vehicle_type"):
        entity = str(attributes["vehicle_type"])
    attrs = tuple(str(attributes[k]) for k in _ATTRIBUTE_KEYS.get(kind, ()) if attributes.get(k))
    low = kind == "animal" and (animal is None or animal.evidence != "clear")
    return PrimarySubject(
        kind=kind, entity=entity, attributes=attrs, count="several" if count > 1 else "one",
        confidence="low" if low else "high",
    )


def result_from_vision(
    vision: VisionResult,
    *,
    tags: Iterable[str] | None = None,
    wildlife: Mapping[str, WildlifeResult] | None = None,
    clip_species: Collection[str] = (),
    detections: Sequence[BoundingBox] = (),
    evidence_frame_id: str | None = None,
    direction: str | None = None,
    single_subject: str | None = None,
    timings_ms: Mapping[str, float] | None = None,
    rejection_reason: str | None = None,
) -> PerceptionResult:
    """Build the canonical result from a parsed VLM answer and the event's grounding.

    ``tags`` defaults to the VLM's tags; hosts pass the tags they actually published.
    ``wildlife`` is the reconciled species set. ``direction`` is a single track's on-screen
    movement and applies to the vehicle only when that track is the vehicle.
    """
    subjects = tuple(vision.subjects or ())
    attributes = vision.attributes or {}
    species = next(iter(wildlife or {}), None) or next(iter(vision.animals or ()), None)
    animal = None
    if "animal" in subjects or species:
        evidence = vision.animal_evidence or ("clear" if species else "uncertain")
        animal = AnimalAssessment(
            species=species,
            evidence=evidence,
            clip_species=next(iter(clip_species), None),
            is_predator=bool(species and species in PREDATORS),
        )
    vehicle = None
    if "vehicle" in subjects:
        vehicle = VehicleAssessment(
            body_type=attributes.get("vehicle_type"),
            color=attributes.get("vehicle_color"),
            make=attributes.get("vehicle_make"),
            carrier=attributes.get("carrier"),
            interaction=vision.vehicle_interaction or "unknown",
            direction=direction if single_subject == "vehicle" else None,
        )
    empty = vision.subjects is not None and not subjects
    return PerceptionResult(
        scene_empty=empty or rejection_reason is not None,
        rejection_reason=rejection_reason or ("empty" if empty else None),
        evidence_frame_id=evidence_frame_id,
        headline=headline_from(vision.description),
        caption=vision.description,
        subjects=subjects,
        primary_subject=_primary_subject(subjects, attributes, animal, detections),
        animal=animal,
        vehicle=vehicle,
        tags=tuple(vision.tags if tags is None else tags),
        detections=tuple(detections),
        timings_ms=dict(timings_ms or {}),
    )


async def _fetch(session: aiohttp.ClientSession, url: str) -> bytes:
    async with session.get(url) as resp:
        resp.raise_for_status()
        return await resp.read()


async def _load_images(
    req: PerceptionRequest, session: aiohttp.ClientSession | None
) -> tuple[list[bytes], bytes | None]:
    urls = [f.media_url for f in req.frames if f.inline_bytes() is None and f.media_url]
    if req.idle_reference() is None and req.idle_reference_url:
        urls.append(req.idle_reference_url)
    fetched: dict[str, bytes] = {}
    if urls:
        own = session is None
        session = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        try:
            fetched = dict(zip(urls, await asyncio.gather(*(_fetch(session, u) for u in urls)), strict=True))
        finally:
            if own:
                await session.close()
    images = []
    for frame in req.frames:
        data = frame.inline_bytes()
        if data is None:
            if not frame.media_url:
                raise ValueError(f"Frame {frame.id!r} has no image_bytes, image_base64 or media_url")
            data = fetched[frame.media_url]
        images.append(data)
    reference = req.idle_reference()
    if reference is None and req.idle_reference_url:
        reference = fetched[req.idle_reference_url]
    return images, reference


def _subject_of(label: str, trigger_labels: Collection[str]) -> str | None:
    if label in SUBJECT_TYPES:
        return label
    # A class-agnostic box (frame differencing) belongs to the event's only trigger class.
    triggers = [t for t in trigger_labels if t in SUBJECT_TYPES]
    return triggers[0] if len(triggers) == 1 else None


def _drop_reflections(
    images: Sequence[bytes], reference: bytes, boxes: list[list[BoundingBox]]
) -> tuple[list[list[BoundingBox]], int]:
    kept: list[list[BoundingBox]] = []
    rejected = 0
    for image, frame_boxes in zip(images, boxes, strict=True):
        glare = _reflection_indices(image, reference, [b.xyxy for b in frame_boxes]) if frame_boxes else set()
        rejected += len(glare)
        kept.append([b for i, b in enumerate(frame_boxes) if i not in glare])
    return kept, rejected


async def analyze_event(
    req: PerceptionRequest,
    *,
    vision_client: VisionDescriber,
    detector: ObjectDetector | None = None,
    embedder: MultimodalEmbedder | None = None,
    config: EngineConfig | None = None,
    session: aiohttp.ClientSession | None = None,
) -> PerceptionResult:
    """Perceive one event: align frames, ground the VLM in close-ups, reconcile wildlife.

    ``vision_client`` is usually a :class:`~keystone_perception.vlm.VisionClient`. ``detector``
    fills in boxes when no frame carries any. ``embedder`` enables the CLIP-style species
    cross-check. ``session`` is reused to fetch ``media_url`` frames.
    """
    if not req.frames:
        raise ValueError("A perception request needs at least one frame")
    cfg = config or EngineConfig()
    timings: dict[str, float] = {}
    started = time.monotonic()

    def lap(name: str, since: float) -> float:
        now = time.monotonic()
        timings[name] = round((now - since) * 1000, 1)
        return now

    frames = tuple(sorted(req.frames, key=lambda f: f.timestamp_ms))
    req = replace(req, frames=frames)
    images, reference = await _load_images(req, session)
    mark = lap("fetch", started)

    boxes = [list(f.boxes) for f in frames]
    if detector is not None and not any(boxes):
        boxes = [list(b) for b in await detector.detect(images)]
        mark = lap("detect", mark)

    if req.options.run_reflection_check and reference is not None and any(boxes):
        boxes, rejected = _drop_reflections(images, reference, boxes)
        mark = lap("reflection", mark)
        if rejected and not any(boxes):
            lap("total", started)
            return PerceptionResult(scene_empty=True, rejection_reason="reflection", timings_ms=timings)

    timestamps = [f.timestamp_ms for f in frames]
    evidence = CaptionEvidence()
    if cfg.crops.enabled and req.mode != "live_fast":
        observations = [
            TrackObservation(subject, b.track_id if b.track_id is not None else -1 - i, f.timestamp_ms, b.xyxy, b.confidence)
            for f, frame_boxes in zip(frames, boxes, strict=True)
            for i, b in enumerate(frame_boxes)
            if (subject := _subject_of(b.label, req.trigger_labels)) is not None
        ]
        evidence = select_caption_evidence(
            observations, timestamps, cfg.vision.max_image_side,
            detail_size=cfg.crops.detail_size, detail_padding=cfg.crops.detail_padding,
        )
    index_of = {ts: i for i, ts in enumerate(timestamps)}
    regions = {index_of[ts]: box for ts, box in evidence.details.items()}
    triggers = {t for t in req.trigger_labels if t in SUBJECT_TYPES}
    single_animal = evidence.single_subject == "animal" and triggers == {"animal"}

    hint = " ".join(filter(None, (req.camera_hint or "", *req.cross_camera_hints)))
    if position := evidence.position_hint(timestamps):
        hint = f"{hint} {position}".strip()

    # Optional species cross-check on each animal box, independent of the VLM.
    clip_by_crop: dict[tuple[int, int], WildlifeResult] = {}
    if embedder is not None and cfg.wildlife.enabled:
        classifier = WildlifeClassifier(embedder, config=cfg.wildlife)
        for i, (image, frame_boxes) in enumerate(zip(images, boxes, strict=True)):
            animals = [b for b in frame_boxes if _subject_of(b.label, req.trigger_labels) == "animal"]
            if not animals:
                continue
            vectors = await embedder.embed_image_crops(image, [b.xyxy for b in animals])
            for box, vector in zip(animals, vectors, strict=True):
                if (match := await classifier.classify(vector)) is not None:
                    clip_by_crop[box.track_id if box.track_id is not None else i, i] = match
        mark = lap("embed", mark)
    clip_by_crop, clip_species = consolidate_wildlife_crops(clip_by_crop)
    if clip_species and not (regions and single_animal):
        labels = [w.species + (" (predator)" if w.is_predator else " (non-predator)") for w in clip_species.values()]
        hint = (
            f"{hint} Animal crop classifier suggests {', '.join(labels)} "
            "(verify visually and ignore if a different species is visible)."
        ).strip()

    people = [i.name for i in req.known_identities if i.kind == "person"]
    vehicles = [i.name for i in req.known_identities if i.kind == "vehicle"]
    if req.mode == "live_fast":
        vision = await vision_client.describe(images[:1], summary_only=True, hint=hint, people=people, vehicles=vehicles)
    else:
        vision = await vision_client.describe(
            images,
            frame_offsets_s=[(ts - timestamps[0]) / 1000.0 for ts in timestamps],
            hint=hint,
            people=people,
            vehicles=vehicles,
            focus_objects=list(req.trigger_labels),
            **({"detail_regions": regions, "single_animal": single_animal} if regions else {}),
        )
    mark = lap("vision", mark)

    english = req.options.language.strip().casefold() in {"", "en", "english"}
    if regions and single_animal:
        outcome = assess_animal_detail(
            vision.animal_evidence, vision.animals, vision.subjects,
            vision.description if english else "", vision.tags, set(clip_species),
        )
        if outcome in ("uncertain", "conflict", "absent"):
            clip_by_crop.clear()
            clip_species.clear()
            vision = vision.without_species(absent=outcome == "absent", language="" if english else req.options.language)
    reconciled = reconcile_wildlife_with_vlm(
        clip_species=clip_species,
        by_crop=clip_by_crop,
        description=vision.description,
        vlm_tags=vision.tags,
        vision_enabled=True,
        has_animal_detection="animal" in triggers or any(b.label == "animal" for fb in boxes for b in fb),
        vocab=None,
        vlm_animals=vision.animals,
        vlm_subjects=vision.subjects,
        description_is_english=english,
    )
    vision.description = with_detected_animals(vision.description, reconciled.append_species)

    detail_ts = min(evidence.details, default=None)
    evidence_frame = frames[index_of[detail_ts]] if detail_ts is not None else frames[len(frames) // 2]
    lap("total", started)
    return result_from_vision(
        vision,
        wildlife=reconciled.species,
        clip_species=clip_species,
        detections=[b for frame_boxes in boxes for b in frame_boxes],
        evidence_frame_id=evidence_frame.id,
        direction=evidence.direction(timestamps),
        single_subject=evidence.single_subject,
        timings_ms=timings,
    )
