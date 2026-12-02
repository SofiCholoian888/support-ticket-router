"""Validated access to the original Bitext Sample taxonomy."""
from __future__ import annotations

import json
import math
import re
import sysconfig
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


_REPOSITORY_TAXONOMY_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "metadata" / "bitext_taxonomy.json"
)
_INSTALLED_TAXONOMY_PATH = (
    Path(sysconfig.get_path("data")) / "data" / "metadata" / "bitext_taxonomy.json"
)
TAXONOMY_PATH = next(
    (path for path in (_REPOSITORY_TAXONOMY_PATH, _INSTALLED_TAXONOMY_PATH) if path.is_file()),
    _REPOSITORY_TAXONOMY_PATH,
)
_REQUIRED_FIELDS = {
    "dataset_id",
    "dataset_version",
    "dataset_source",
    "dataset_hash",
    "taxonomy_version",
    "categories",
    "intents",
    "intent_to_category",
    "category_to_intents",
}


def _unique_nonempty(values: object, field: str) -> tuple[str, ...]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{field} must be a non-empty list")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{field} must contain only non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{field} contains duplicate labels")
    return tuple(values)


def validate_taxonomy(data: object) -> dict:
    """Validate that the two directions of the Bitext parent mapping agree."""
    if not isinstance(data, dict):
        raise ValueError("Taxonomy metadata must be a JSON object")
    missing = _REQUIRED_FIELDS - data.keys()
    if missing:
        raise ValueError(f"Taxonomy metadata is missing fields: {sorted(missing)}")
    for field in ("dataset_id", "dataset_version", "dataset_source", "taxonomy_version"):
        if not isinstance(data[field], str) or not data[field].strip():
            raise ValueError(f"{field} must be a non-empty string")
    if not isinstance(data["dataset_hash"], str) or not re.fullmatch(
        r"[0-9a-f]{64}", data["dataset_hash"]
    ):
        raise ValueError("dataset_hash must be a lowercase SHA-256 hex digest")

    categories = _unique_nonempty(data["categories"], "categories")
    intents = _unique_nonempty(data["intents"], "intents")
    mapping = data["intent_to_category"]
    reverse = data["category_to_intents"]
    if not isinstance(mapping, dict) or set(mapping) != set(intents):
        raise ValueError("Every declared intent must have exactly one parent category")
    if any(category not in categories for category in mapping.values()):
        raise ValueError("intent_to_category contains an unknown category")
    if not isinstance(reverse, dict) or set(reverse) != set(categories):
        raise ValueError("category_to_intents must contain every declared category")

    derived = {category: [] for category in categories}
    for intent in intents:
        derived[mapping[intent]].append(intent)
    for category in categories:
        values = _unique_nonempty(reverse[category], f"category_to_intents[{category}]")
        if set(values) != set(derived[category]):
            raise ValueError(f"Parent mapping disagrees for category {category}")
    if len(intents) != 27 or len(categories) != 11:
        raise ValueError("This project targets the original Bitext sample: 27 intents and 11 categories")
    return data


def _load_taxonomy() -> dict:
    try:
        data = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(f"Cannot read Bitext taxonomy metadata at {TAXONOMY_PATH}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON in Bitext taxonomy metadata at {TAXONOMY_PATH}") from exc
    return validate_taxonomy(data)


TAXONOMY = _load_taxonomy()
DATASET_ID = TAXONOMY["dataset_id"]
DATASET_VERSION = TAXONOMY["dataset_version"]
DATASET_SOURCE = TAXONOMY["dataset_source"]
DATASET_HASH = TAXONOMY["dataset_hash"]
TAXONOMY_VERSION = TAXONOMY["taxonomy_version"]
CATEGORIES = tuple(TAXONOMY["categories"])
INTENTS = tuple(TAXONOMY["intents"])
INTENT_TO_CATEGORY: Mapping[str, str] = MappingProxyType(
    dict(TAXONOMY["intent_to_category"])
)
CATEGORY_TO_INTENTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {category: tuple(values) for category, values in TAXONOMY["category_to_intents"].items()}
)


def category_for_intent(intent: str) -> str:
    """Return the original parent category or reject an out-of-taxonomy label."""
    try:
        return INTENT_TO_CATEGORY[intent]
    except KeyError as exc:
        raise ValueError(f"Unknown Bitext intent: {intent}") from exc


def validate_label_pair(intent: str, category: str) -> None:
    expected = category_for_intent(intent)
    if category != expected:
        raise ValueError(
            f"Inconsistent Bitext labels: {intent!r} belongs to {expected}, not {category!r}"
        )


def aggregate_category_probabilities(
    intent_probabilities: Mapping[str, float],
) -> dict[str, float]:
    """Sum normalized intent probabilities into their deterministic parent groups."""
    if not isinstance(intent_probabilities, Mapping) or set(intent_probabilities) != set(INTENTS):
        raise ValueError("Intent probabilities must contain each of the 27 Bitext intents exactly once")
    values = {}
    for intent in INTENTS:
        try:
            probability = float(intent_probabilities[intent])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid probability for intent {intent}") from exc
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"Invalid probability for intent {intent}")
        values[intent] = probability
    if not math.isclose(sum(values.values()), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("Intent probabilities must sum to one")
    result = {
        category: sum(values[intent] for intent in intents)
        for category, intents in CATEGORY_TO_INTENTS.items()
    }
    if not math.isclose(sum(result.values()), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise AssertionError("Aggregated category probabilities do not sum to one")
    return result
