"""Tests for shared text utilities and unified domain taxonomy."""

from __future__ import annotations

from keystone.taxonomy import (
    CARRIER_BRAND_ONLY_TOKENS,
    CARRIER_SEARCH_WORDS,
    CORE_CARRIER_BRANDS,
    DELIVERY_TOKENS,
    EXTENDED_CARRIER_BRANDS,
    OBJECT_FILTER_WORDS,
    WILDLIFE_PREDATORS,
    WILDLIFE_SPECIES,
    singular_candidates,
)
from keystone.text_utils import (
    compile_names_pattern,
    contains_token_sequence,
    find_mentioned_names,
    name_mentioned,
    redact_names,
    tokenize_words,
)


def test_tokenize_words_and_token_sequence() -> None:
    tokens = tokenize_words("UPS mail-truck! (Delivery #2)")
    assert tokens == ["ups", "mail", "truck", "delivery", "2"]
    assert contains_token_sequence(tokens, ("mail", "truck"))
    assert not contains_token_sequence(tokens, ("truck", "mail"))
    assert not contains_token_sequence(tokens, ())
    assert not contains_token_sequence(["mail"], ("mail", "truck"))


def test_name_matching_and_redaction_edge_cases() -> None:
    # Longest-first ordering keeps vehicle nicknames ahead of owner names.
    names = ["Alice", "Alice's white sedan", "Car (2)"]
    pat = compile_names_pattern(names)
    assert pat is not None

    text = "Alice's white sedan and Alice’s dog near Car (2), not Alicent."
    assert find_mentioned_names(text, names, pattern=pat) == {
        "Alice's white sedan",
        "Alice",
        "Car (2)",
    }
    assert (
        redact_names(text, replacement="REDACTED", pattern=pat)
        == "REDACTED and REDACTED dog near REDACTED, not Alicent."
    )

    # Replacement backslashes must be treated literally, not as regex group escapes.
    assert redact_names("Alice arrived", ["Alice"], replacement=r"\1 person") == r"\1 person arrived"

    # Whole-name boundary checks with punctuation, possessives, and empty inputs.
    assert name_mentioned("Alice's car", "Alice")
    assert name_mentioned("Alice\u2019s car", "Alice")
    assert name_mentioned("Saw Car (2) leaving.", "Car (2)")
    assert not name_mentioned("Saw Car (2)x leaving.", "Car (2)")
    assert not name_mentioned("Alicent arrived", "Alice")
    assert not name_mentioned("", "Alice")
    assert not name_mentioned("Alice", "   ")
    assert compile_names_pattern(["", "   "]) is None


def test_taxonomy_invariants_and_singularization() -> None:
    assert set(WILDLIFE_SPECIES).issubset(OBJECT_FILTER_WORDS["animal"])
    assert WILDLIFE_PREDATORS.issubset(set(WILDLIFE_SPECIES))
    assert set(CORE_CARRIER_BRANDS).issubset(EXTENDED_CARRIER_BRANDS)
    assert set(CORE_CARRIER_BRANDS).issubset(set(CARRIER_SEARCH_WORDS))
    assert set(CORE_CARRIER_BRANDS).issubset(CARRIER_BRAND_ONLY_TOKENS)
    assert EXTENDED_CARRIER_BRANDS.issubset(DELIVERY_TOKENS)

    assert singular_candidates("boxes") == ["boxes", "box", "boxe"]
    assert singular_candidates("puppies") == ["puppies", "puppy", "puppi", "puppie"]
    assert singular_candidates("glass") == ["glass"]
    assert singular_candidates("wolves")[:2] == ["wolves", "wolf"]
    assert singular_candidates("geese")[:2] == ["geese", "goose"]
    assert singular_candidates("mice")[:2] == ["mice", "mouse"]
    assert singular_candidates("foxes")[:2] == ["foxes", "fox"]
    assert singular_candidates("bunnies")[:2] == ["bunnies", "bunny"]
