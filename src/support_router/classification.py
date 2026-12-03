"""Text → original Bitext intent → deterministic parent category."""
from __future__ import annotations

import math
import re

import numpy as np

from .config import MAX_TEXT_CHARS, SCHEMA_VERSION
from .models import checked_proba
from .rules import detect_signals
from .taxonomy import (
    TAXONOMY_VERSION,
    aggregate_category_probabilities,
    category_for_intent,
)
from .text import preprocess


def classify_text(text: str, model, *, top_k: int = 5) -> dict:
    """Predict one intent and derive its parent; unvalidated thresholds require review."""
    if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS or not preprocess(text):
        reason = "TEXT_TOO_LONG" if isinstance(text, str) and len(text) > MAX_TEXT_CHARS else "EMPTY_OR_INVALID_INPUT"
        return {
            "schema_version": SCHEMA_VERSION,
            "classification": None,
            "status": "INVALID_INPUT",
            "review_required": True,
            "risk_flags": [],
            "reason_codes": [reason],
            "model": {"model_id": getattr(model, "model_id", "unidentified"),
                      "taxonomy_version": TAXONOMY_VERSION},
        }
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 27:
        raise ValueError("top_k must be an integer from 1 to 27")

    signals = detect_signals(text)
    try:
        probabilities = checked_proba(model, [text])[0]
    except Exception as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "classification": None,
            "status": "MODEL_ERROR",
            "review_required": True,
            "risk_flags": signals["risk_flags"],
            "reason_codes": [f"MODEL_OUTPUT_INVALID:{type(exc).__name__}"],
            "model": {"model_id": getattr(model, "model_id", "unidentified"),
                      "taxonomy_version": TAXONOMY_VERSION},
        }
    classes = [str(label) for label in model.classes_]
    intent_probs = {label: float(probabilities[i]) for i, label in enumerate(classes)}
    category_probs = aggregate_category_probabilities(intent_probs)
    order = np.argsort(-probabilities)
    best_index = int(order[0])
    intent = classes[best_index]
    confidence = float(probabilities[best_index])
    category = category_for_intent(intent)
    similarity = None
    if hasattr(model, "similarity"):
        score = float(np.asarray(model.similarity([text]), dtype=float)[0])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0 + 1e-6:
            raise ValueError("MODEL_INVALID_SIMILARITY")
        similarity = min(score, 1.0)

    policy = getattr(model, "policy", {}) or {}
    input_reasons = list(signals["input_reasons"])
    flags = list(signals["risk_flags"])
    reason_codes = list(input_reasons)
    reason_codes.extend(f"{flag}_REVIEW" for flag in flags)

    status = "MANUAL_REVIEW"
    review_required = True
    if "POSSIBLY_UNSUPPORTED_LANGUAGE" in input_reasons or "INSUFFICIENT_SUPPORTED_TEXT" in input_reasons:
        status = "OOD"
        reason_codes.append("INPUT_OUTSIDE_SUPPORTED_ENGLISH_TEXT")
    elif (policy.get("validation_status") == "VALIDATED"
          and policy.get("minimum_confidence") is not None
          and policy.get("minimum_similarity") is not None):
        confidence_floor = float(policy["minimum_confidence"])
        similarity_floor = float(policy["minimum_similarity"])
        if not 0.0 <= confidence_floor <= 1.0 or not 0.0 <= similarity_floor <= 1.0:
            raise ValueError("Classification thresholds must be between zero and one")
        margin = confidence - float(probabilities[int(order[1])]) if len(order) > 1 else confidence
        margin_floor = float(policy.get("minimum_margin", 0.0))
        if not 0.0 <= margin_floor <= 1.0:
            raise ValueError("minimum_margin must be between zero and one")
        if similarity is None:
            status = "OOD"
            reason_codes.append("TRAINING_SIMILARITY_UNAVAILABLE")
        elif similarity < similarity_floor:
            status = "OOD"
            reason_codes.append("LOW_TRAINING_SIMILARITY")
        elif confidence < confidence_floor:
            status = "MANUAL_REVIEW"
            reason_codes.append("LOW_INTENT_CONFIDENCE")
        elif margin < margin_floor:
            status = "AMBIGUOUS"
            reason_codes.append("SMALL_TOP_INTENT_MARGIN")
        elif flags or input_reasons:
            status = "MANUAL_REVIEW"
        else:
            status = "CLASSIFIED"
            review_required = False
    else:
        reason_codes.append("CLASSIFICATION_THRESHOLDS_NOT_VALIDATED")

    top = [
        {"label": classes[int(i)], "confidence": float(probabilities[int(i)])}
        for i in order[:top_k]
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "classification": {
            "intent": {"label": intent, "confidence": confidence, "top_k": top},
            "category": {
                "label": category,
                "confidence": category_probs[category],
                "source": "taxonomy_probability_sum",
            },
            "category_probabilities": category_probs,
        },
        "status": status,
        "review_required": review_required,
        "risk_flags": flags,
        "reason_codes": list(dict.fromkeys(reason_codes)),
        "model": {"model_id": getattr(model, "model_id", "unidentified"),
                  "taxonomy_version": TAXONOMY_VERSION},
        "similarity": similarity,
    }


def classify_batch(texts, model, *, top_k: int = 5) -> list[dict]:
    return [classify_text_multi(text, model, top_k=top_k) for text in texts]


_REQUEST_VERBS = (
    r"check|track|cancel|change|update|reset|recover|return|refund|close|explain|file|"
    r"subscribe|unsubscribe|pay|create|send|add|remove|find|tell|show|help|fix|access"
)
_REQUEST_START = (
    rf"(?:(?:please|can you|could you|would you)\s+)?(?:{_REQUEST_VERBS})\b"
    r"|(?:can|could|would) you\b"
)
_REQUEST_BOUNDARY = re.compile(
    rf";\s*|(?<=[.!?])\s+(?=(?:also|additionally)\b|{_REQUEST_START})"
    rf"|\s*\band\s+also\b\s*|\s*\band\s+(?={_REQUEST_START}|I (?:also )?(?:need|want)\b)"
    r"|(?<=[,.;!?])\s+(?:also|additionally)\b\s*"
    r"|\s*\bplus\b\s*(?=(?:please|I (?:need|want)|can you)\b)",
    re.IGNORECASE,
)


def split_request_clauses(text: str) -> list[str]:
    """Suggest standalone requests while keeping sentence punctuation."""
    parts = [part.strip(" ,\t\r\n") for part in _REQUEST_BOUNDARY.split(text)]
    return [part for part in parts if preprocess(part).strip(" .!?;")]


def classify_text_multi(text: str, model, *, top_k: int = 5, max_intents: int = 5) -> dict:
    """Conservatively classify independently phrased clauses in one message.

    This is a heuristic decomposition. Every multi-clause result remains subject
    to human review until the detector has independent validation.
    """
    if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS:
        return classify_text(text, model, top_k=top_k)
    parts = split_request_clauses(text)
    if len(parts) < 2 or len(parts) > max_intents:
        return classify_text(text, model, top_k=top_k)

    results = [classify_text(part, model, top_k=top_k) for part in parts]
    if any(not result.get("classification") or result["status"] == "OOD" for result in results):
        return classify_text(text, model, top_k=top_k)
    by_intent = {}
    for result in results:
        classified = result["classification"]
        intent = classified["intent"]
        previous = by_intent.get(intent["label"])
        if previous is None or previous["confidence"] < intent["confidence"]:
            by_intent[intent["label"]] = {
                "intent": intent["label"],
                "category": classified["category"]["label"],
                "confidence": intent["confidence"],
                "top_k": intent["top_k"],
            }
    if len(by_intent) < 2:
        return classify_text(text, model, top_k=top_k)
    full_signals = detect_signals(text)
    return {
        "schema_version": SCHEMA_VERSION,
        "classification": {"intents": list(by_intent.values())},
        "status": "MULTI_INTENT_REVIEW",
        "review_required": True,
        "risk_flags": list(dict.fromkeys(full_signals["risk_flags"] + [
            flag for result in results for flag in result.get("risk_flags", [])
        ])),
        "reason_codes": list(dict.fromkeys(
            ["MULTIPLE_INTENTS_HEURISTIC_DECOMPOSITION"]
            + full_signals["input_reasons"]
            + [reason for result in results for reason in result.get("reason_codes", [])]
        )),
        "model": {"model_id": getattr(model, "model_id", "unidentified"),
                  "taxonomy_version": TAXONOMY_VERSION},
        "similarity": None,
    }
