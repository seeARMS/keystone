"""Zero-shot animal crop classification in the existing CLIP embedding space."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .embedder import Embedder, l2_normalize
from .ram_tags import RamTagVocabulary

SPECIES = (
    "bear",
    "bird",
    "cat",
    "chicken",
    "coyote",
    "crow",
    "deer",
    "dog",
    "duck",
    "eagle",
    "fox",
    "goat",
    "hen",
    "horse",
    "mouse",
    "owl",
    "rabbit",
    "raccoon",
    "rat",
    "raven",
    "snake",
    "squirrel",
    "turkey",
    "wolf",
    "hawk",
    "bobcat",
    "skunk",
    "opossum",
)
PREDATORS = frozenset(
    {"hawk", "owl", "eagle", "coyote", "fox", "raccoon", "bobcat", "snake", "bear", "wolf"}
)
_BACKGROUND = ("an empty yard outdoors", "a person outdoors", "a vehicle outdoors")

# Conservative cosine gates for CLIP zero-shot crop classification.
# Margin 0.02 rejects low-res/IR near-ties (e.g. distant deer flipping to bobcat/wolf at ~0.01).
MIN_SCORE = 0.25
MIN_BG_MARGIN = 0.04
MIN_SPECIES_MARGIN = 0.02
_VLM_SPECIES_CONFIDENCE = 0.9

# Canonical species patterns (singular, plural, and unambiguous common subtypes/synonyms).
_CANONICAL_SPECIES_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (species, re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE))
    for species, pattern in (
        ("bear", r"bears?"),
        ("bird", r"birds?"),
        ("bobcat", r"bobcats?"),
        ("cat", r"cats?|kittens?|tabb(?:y|ies)|felines?"),
        ("chicken", r"chickens?|roosters?|chicks?"),
        ("coyote", r"coyotes?"),
        ("crow", r"crows?"),
        ("deer", r"deer|fawns?|stags?"),
        (
            "dog",
            r"dogs?|pupp(?:y|ies)|hounds?|canines?|retrievers?|labradors?|poodles?|terriers?|"
            r"bulldogs?|beagles?|husk(?:y|ies)|corgis?|dachshunds?|spaniels?|collies?|"
            r"chihuahuas?|rottweilers?|dobermans?|mastiffs?|greyhounds?|german shepherds?|"
            r"australian shepherds?|pitbulls?|pit bulls?|pugs?|shibas?|maltese",
        ),
        ("duck", r"ducks?(?!\s+(?:under|down|behind|into|away|out|through)\b)|ducklings?"),
        ("eagle", r"eagles?"),
        ("fox", r"fox(?:es)?"),
        ("goat", r"goats?"),
        ("hawk", r"hawks?"),
        ("hen", r"hens?"),
        ("horse", r"horses?|pon(?:y|ies)|foals?|mares?|stallions?"),
        ("mouse", r"mouse|mice"),
        ("opossum", r"opossums?|possums?"),
        ("owl", r"owls?"),
        ("rabbit", r"rabbits?|bunn(?:y|ies)|hares?"),
        ("raccoon", r"raccoons?"),
        ("rat", r"rats?"),
        ("raven", r"ravens?"),
        ("skunk", r"skunks?"),
        ("snake", r"snakes?"),
        ("squirrel", r"squirrels?"),
        ("turkey", r"turkeys?"),
        ("wolf", r"wol(?:f|ves)"),
    )
)

# Specific non-generic animal species outside CLIP's 28-class list so a VLM identifying e.g.
# "mountain lion" or "goose" still suppresses contradicting CLIP guesses like "bobcat".
_OTHER_SPECIES_RE = re.compile(
    r"\b(?:"
    r"elk|moose|antelope|cougars?|mountain lions?|lynx(?:es)?|badgers?|beavers?|otters?|"
    r"chipmunks?|groundhogs?|woodchucks?|gophers?|marmots?|porcupines?|armadillos?|"
    r"weasels?|ferrets?|minks?|hedgehogs?|javelinas?|boars?|pigs?|hogs?|cows?|cattle|"
    r"sheep|lambs?|donkeys?|llamas?|alpacas?|kangaroos?|wallab(?:y|ies)|monkeys?|"
    r"geese|goose|swans?|herons?|egrets?|pelicans?|falcons?|ospreys?|vultures?|pigeons?|"
    r"sparrows?|cardinals?|blue ?jays?|magpies?|woodpeckers?|hummingbirds?|seagulls?|"
    r"gulls?|peacocks?|parrots?|finches?|starlings?|pheasants?|quails?|partridges?|"
    r"storks?|ibis(?:es)?|roadrunners?|mockingbirds?|blackbirds?|grackles?|"
    r"lizards?|iguanas?|geckos?|turtles?|tortoises?|frogs?|toads?|alligators?|crocodiles?"
    r")\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(r"[.;!\n]+")
_NEGATION_RE = re.compile(r"\b(?:no|not|without|neither|nor)\b", re.IGNORECASE)
_CONTRAST_RE = re.compile(r"\b(?:but|however|except|only|while|whereas)\b", re.IGNORECASE)
_DENIES_ANIMALS_RE = re.compile(
    r"\b(?:"
    r"no\b[^.;!\n]*?\b(?:animals?|wildlife|pets?)|"
    r"nothing visible|empty scene|no motion detected|no subjects? visible|no activity visible"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WildlifeResult:
    species: str
    confidence: float  # CLIP cosine similarity (or VLM confidence when source="vlm")
    is_predator: bool
    ram_tags: tuple[str, ...]
    runner_up: str = ""
    margin: float = 0.0
    source: str = "clip"


@dataclass(frozen=True)
class VlmAnimalExtraction:
    canonical: tuple[str, ...]
    other: tuple[str, ...]
    denies_animals: bool
    negated_canonical: tuple[str, ...] = ()

    @property
    def has_specific_animal(self) -> bool:
        return bool(self.canonical or self.other)


@dataclass(frozen=True)
class ReconciledWildlife:
    species: dict[str, WildlifeResult]
    by_crop: dict[tuple[int, int], WildlifeResult]
    append_species: tuple[str, ...]
    overridden_clip: tuple[str, ...]
    vlm_species: tuple[str, ...] = ()


def species_ram_tags(species: str, vocab: RamTagVocabulary) -> tuple[str, ...]:
    """Return validated Protect ramTags for a canonical wildlife species."""
    tag_options = (species, "bird", "eagle") if species == "hawk" else (species,)
    tag = next((t for t in (*tag_options, "animal") if t in vocab.tags), None)
    return (tag,) if tag else ()


def _is_negated_in_clause(clause: str, match_start: int) -> bool:
    """Return True when a match is governed by an earlier negation in the same clause."""
    prefix = clause[:match_start]
    neg_matches = list(_NEGATION_RE.finditer(prefix))
    if not neg_matches:
        return False
    after_neg = prefix[neg_matches[-1].end() :]
    return _CONTRAST_RE.search(after_neg) is None


def extract_vlm_animals(description: str, tags: Sequence[str] = ()) -> VlmAnimalExtraction:
    """Extract non-negated specific animal species named by the VLM."""
    text = (description or "").strip()
    canonical: list[str] = []
    other: list[str] = []
    negated_canonical: set[str] = set()
    negated_other: set[str] = set()
    denies_animals = False

    for clause in _CLAUSE_SPLIT_RE.split(text):
        clause = clause.strip()
        if not clause:
            continue
        if _DENIES_ANIMALS_RE.search(clause):
            denies_animals = True
        for species, pat in _CANONICAL_SPECIES_PATTERNS:
            for m in pat.finditer(clause):
                if _is_negated_in_clause(clause, m.start()):
                    negated_canonical.add(species)
                elif species not in canonical:
                    canonical.append(species)
        for m in _OTHER_SPECIES_RE.finditer(clause):
            label = " ".join(m.group(0).lower().split())
            if _is_negated_in_clause(clause, m.start()):
                negated_other.add(label)
            elif label not in other:
                other.append(label)

    # Also inspect VLM tags unless the description explicitly denied animals without naming one.
    if not (denies_animals and not canonical and not other):
        for raw_tag in tags:
            tag = str(raw_tag or "").strip()
            if not tag:
                continue
            for species, pat in _CANONICAL_SPECIES_PATTERNS:
                if species not in canonical and species not in negated_canonical and pat.search(tag):
                    canonical.append(species)
            for m in _OTHER_SPECIES_RE.finditer(tag):
                label = " ".join(m.group(0).lower().split())
                if label not in other and label not in negated_other:
                    other.append(label)

    return VlmAnimalExtraction(
        canonical=tuple(canonical),
        other=tuple(other),
        denies_animals=denies_animals and not canonical and not other,
        negated_canonical=tuple(sorted(negated_canonical - set(canonical))),
    )


def consolidate_wildlife_crops(
    by_crop: dict[tuple[int, int], WildlifeResult],
    scene_wildlife: WildlifeResult | None = None,
) -> tuple[dict[tuple[int, int], WildlifeResult], dict[str, WildlifeResult]]:
    """Resolve each trackerID to one consensus species and keep best confidence per species."""
    by_tracker: dict[int, list[tuple[tuple[int, int], WildlifeResult]]] = defaultdict(list)
    for key, match in by_crop.items():
        by_tracker[key[0]].append((key, match))

    consolidated_crops: dict[tuple[int, int], WildlifeResult] = {}
    species_best: dict[str, WildlifeResult] = {}

    for entries in by_tracker.values():
        grouped: dict[str, list[WildlifeResult]] = defaultdict(list)
        for _key, match in entries:
            grouped[match.species].append(match)
        winning_species = max(
            grouped,
            key=lambda sp: (
                len(grouped[sp]),
                sum(m.confidence for m in grouped[sp]),
                max(m.confidence for m in grouped[sp]),
            ),
        )
        winner = max(grouped[winning_species], key=lambda m: m.confidence)
        for key, match in entries:
            consolidated_crops[key] = match if match.species == winning_species else winner
        prev = species_best.get(winning_species)
        if prev is None or winner.confidence > prev.confidence:
            species_best[winning_species] = winner

    if scene_wildlife is not None:
        prev = species_best.get(scene_wildlife.species)
        if prev is None or scene_wildlife.confidence > prev.confidence:
            species_best[scene_wildlife.species] = scene_wildlife

    return consolidated_crops, species_best


def reconcile_wildlife_with_vlm(
    *,
    clip_species: dict[str, WildlifeResult],
    by_crop: dict[tuple[int, int], WildlifeResult],
    description: str,
    vlm_tags: Sequence[str],
    vision_enabled: bool,
    has_animal_detection: bool,
    vocab: RamTagVocabulary,
) -> ReconciledWildlife:
    """Reconcile zero-shot CLIP wildlife guesses against the VLM's multi-frame caption.

    The VLM inspects multiple full-resolution frames (and already receives CLIP's guess as an
    advisory hint). When the VLM identifies a specific animal species, CLIP must never override
    or contradict it with a different "Detected animal: ..." label or conflicting tags.
    """
    if not vision_enabled:
        extracted = extract_vlm_animals(description, ())
        append = tuple(sp for sp in clip_species if sp not in extracted.canonical)
        return ReconciledWildlife(
            species=dict(clip_species),
            by_crop=dict(by_crop),
            append_species=append,
            overridden_clip=(),
        )

    extracted = extract_vlm_animals(description, vlm_tags)

    if extracted.has_specific_animal:
        overridden = tuple(sp for sp in clip_species if sp not in extracted.canonical)
        resolved: dict[str, WildlifeResult] = {}
        if has_animal_detection or clip_species:
            for sp in extracted.canonical:
                if sp in clip_species:
                    resolved[sp] = clip_species[sp]
                else:
                    resolved[sp] = WildlifeResult(
                        species=sp,
                        confidence=_VLM_SPECIES_CONFIDENCE,
                        is_predator=sp in PREDATORS,
                        ram_tags=species_ram_tags(sp, vocab),
                        source="vlm",
                    )

        resolved_crops: dict[tuple[int, int], WildlifeResult] = {}
        single_vlm = next(iter(resolved.values())) if len(resolved) == 1 else None
        for key, match in by_crop.items():
            if match.species in resolved:
                resolved_crops[key] = resolved[match.species]
            elif single_vlm is not None:
                resolved_crops[key] = single_vlm
        return ReconciledWildlife(
            species=resolved,
            by_crop=resolved_crops,
            append_species=(),
            overridden_clip=overridden,
            vlm_species=(*extracted.canonical, *extracted.other),
        )

    if extracted.denies_animals:
        return ReconciledWildlife(
            species={},
            by_crop={},
            append_species=(),
            overridden_clip=tuple(clip_species),
        )

    # VLM neither named a specific species nor denied animals (e.g. "Motion in the yard." or
    # "An animal walks across the driveway."): keep CLIP's classification as a fallback, except
    # any species the VLM explicitly negated (e.g. "No deer visible.").
    negated = set(extracted.negated_canonical)
    kept_species = {sp: match for sp, match in clip_species.items() if sp not in negated}
    kept_crops = {key: match for key, match in by_crop.items() if match.species not in negated}
    overridden = tuple(sp for sp in clip_species if sp in negated)
    return ReconciledWildlife(
        species=kept_species,
        by_crop=kept_crops,
        append_species=tuple(kept_species),
        overridden_clip=overridden,
    )


class WildlifeClassifier:
    def __init__(self, embedder: Embedder, vocab: RamTagVocabulary) -> None:
        self.embedder = embedder
        self.vocab = vocab
        self._prompts: np.ndarray | None = None
        self._lock = asyncio.Lock()

    async def classify(self, embedding: list[float]) -> WildlifeResult | None:
        crop = l2_normalize(embedding)
        async with self._lock:
            if self._prompts is None:
                subjects = [f"a {s} outdoors" for s in SPECIES] + list(_BACKGROUND)
                vectors = []
                for subject in subjects:
                    vec = await self.embedder.embed_text(f"a security camera photo of {subject}")
                    vectors.append(l2_normalize(vec))
                self._prompts = np.asarray(vectors)
        scores = self._prompts @ crop
        candidates = scores[: len(SPECIES)]
        runner_up, best = np.argsort(candidates)[-2:]
        score = float(scores[best])
        margin = float(score - candidates[runner_up])
        # Conservative cosine gates. Abstain on weak, ambiguous, or background-like crops.
        if (
            score <= MIN_SCORE
            or score - float(max(scores[len(SPECIES) :])) <= MIN_BG_MARGIN
            or margin <= MIN_SPECIES_MARGIN
        ):
            return None
        species = SPECIES[best]
        return WildlifeResult(
            species,
            score,
            species in PREDATORS,
            species_ram_tags(species, self.vocab),
            runner_up=SPECIES[runner_up],
            margin=margin,
        )
