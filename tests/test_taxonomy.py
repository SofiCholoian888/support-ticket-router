import copy
import json

import pytest

from support_router.taxonomy import (
    CATEGORIES,
    CATEGORY_TO_INTENTS,
    DATASET_HASH,
    INTENTS,
    INTENT_TO_CATEGORY,
    TAXONOMY,
    TAXONOMY_PATH,
    aggregate_category_probabilities,
    category_for_intent,
    validate_taxonomy,
    validate_label_pair,
)


def test_taxonomy_registry_matches_metadata():
    assert TAXONOMY_PATH.is_file()
    assert len(CATEGORIES) == 11
    assert len(INTENTS) == 27
    assert len(set(CATEGORIES)) == len(CATEGORIES)
    assert len(set(INTENTS)) == len(INTENTS)
    assert DATASET_HASH == "19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b"
    assert validate_taxonomy(json.loads(TAXONOMY_PATH.read_text(encoding="utf-8")))["intents"] == list(INTENTS)


def test_every_intent_has_exactly_one_reciprocal_parent():
    assert set(INTENT_TO_CATEGORY) == set(INTENTS)
    assert set(CATEGORY_TO_INTENTS) == set(CATEGORIES)
    for intent in INTENTS:
        category = category_for_intent(intent)
        assert intent in CATEGORY_TO_INTENTS[category]
        validate_label_pair(intent, category)


def test_rejects_duplicate_empty_or_inconsistent_taxonomy():
    duplicate = copy.deepcopy(TAXONOMY)
    duplicate["intents"].append(duplicate["intents"][0])
    with pytest.raises(ValueError, match="duplicate"):
        validate_taxonomy(duplicate)

    missing_parent = copy.deepcopy(TAXONOMY)
    missing_parent["intent_to_category"].pop(INTENTS[0])
    with pytest.raises(ValueError, match="exactly one"):
        validate_taxonomy(missing_parent)

    mismatched_parent = copy.deepcopy(TAXONOMY)
    mismatched_parent["category_to_intents"][CATEGORIES[0]].pop()
    with pytest.raises(ValueError, match="disagrees"):
        validate_taxonomy(mismatched_parent)


def test_category_probabilities_sum_children_and_normalize():
    p = {intent: 1 / len(INTENTS) for intent in INTENTS}
    result = aggregate_category_probabilities(p)
    assert set(result) == set(CATEGORIES)
    assert sum(result.values()) == pytest.approx(1.0)
    assert result["ACCOUNT"] == pytest.approx(6 / 27)


def test_category_probability_validation_rejects_unknown_and_bad_sum():
    p = {intent: 1 / len(INTENTS) for intent in INTENTS}
    with pytest.raises(ValueError, match="each"):
        aggregate_category_probabilities({**p, "invented_intent": 0.0})
    p[INTENTS[0]] = 0.2
    with pytest.raises(ValueError, match="sum to one"):
        aggregate_category_probabilities(p)

