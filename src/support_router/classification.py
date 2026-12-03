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


def routing_decision(policy, signals, confidence, margin, similarity):
    """Apply the single-intent routing policy shared by serving and evaluation."""
    input_reasons = list(signals["input_reasons"])
    flags = list(signals["risk_flags"])
    reason_codes = input_reasons + [f"{flag}_REVIEW" for flag in flags]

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

    return status, review_required, reason_codes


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

    margin = confidence - float(probabilities[int(order[1])]) if len(order) > 1 else confidence
    status, review_required, reason_codes = routing_decision(
        getattr(model, "policy", {}) or {}, signals, confidence, margin, similarity,
    )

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
        "risk_flags": signals["risk_flags"],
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
_QUESTION_START = r"(?:how|what|when|where|which|why|is|are|do|does|did|can|could|would|will)\b"
_WANT_START = r"I (?:also )?(?:need|want|would like)\b"
_REQUEST_BOUNDARY = re.compile(
    rf"[;\n]+\s*|(?<=[.!?])\s+(?=(?:also|additionally)\b|{_REQUEST_START}|{_QUESTION_START}|{_WANT_START})"
    rf"|\s*\band\s+also\b\s*|\s*\band\s+(?={_REQUEST_START}|{_WANT_START})"
    rf"|(?<=[,.;!?])\s+(?:also|additionally)\b\s*"
    rf"|\s*\bplus\b\s*(?=(?:{_REQUEST_START}|{_QUESTION_START}|{_WANT_START}))",
    re.IGNORECASE,
)
_LEADING_ASIDE = re.compile(r"^(?:(?:also|additionally)\b[ ,]*)+", re.IGNORECASE)
_REQUEST_CUE = re.compile(rf"^(?:{_REQUEST_START}|{_WANT_START}|please\b)", re.IGNORECASE)
_QUESTION_CUE = re.compile(rf"^{_QUESTION_START}", re.IGNORECASE)
_FOLLOW_UP = re.compile(
    r"^(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:"
    r"check(?: (?:on )?(?:it|that|this|where it went)\b|\?)|"
    r"(?:help|assist)(?: me)?(?: with (?:that|this)\b|\?)|"
    r"(?:let me know|tell me|advise) (?:what (?:the next step is|to do)|how (?:to proceed|this should be resolved))\b"
    r")|^what (?:is the next step|should i do(?: next)?)\b"
    r"|^i (?:need|want|would like) (?:it|this|that|them)\b",
    re.IGNORECASE,
)
_PAYMENT_PROBLEM = re.compile(
    r"\b(?:card|payment|transaction)\b.{0,30}\b(?:declined|failed|rejected)\b"
    r"|\b(?:charged twice|two debits|double charge)\b"
)
_OTHER_PAYMENT_REQUEST = re.compile(r"\b(?:receipts?|invoices?|wallets?|payment methods)\b")


def split_request_clauses(text: str) -> list[str]:
    """Suggest standalone requests while keeping sentence punctuation."""
    clauses = []
    start = 0
    for boundary in _REQUEST_BOUNDARY.finditer(text):
        previous = text[start:boundary.start()].strip(" ,\t\r\n")
        following = _LEADING_ASIDE.sub("", text[boundary.end():].lstrip()).lower()
        if not previous or not following or _FOLLOW_UP.match(following):
            continue
        prior = _LEADING_ASIDE.sub("", previous)
        independent = _REQUEST_CUE.match(prior) or (_QUESTION_CUE.match(prior) and prior.endswith("?"))
        payment_then_document_or_method = (
            _PAYMENT_PROBLEM.search(preprocess(previous)) and _OTHER_PAYMENT_REQUEST.search(following)
        )
        if (independent or payment_then_document_or_method) and (
            _REQUEST_CUE.match(following) or (_QUESTION_CUE.match(following) and "?" in following)
        ):
            clauses.append(previous)
            start = boundary.end()
    tail = text[start:].strip(" ,\t\r\n")
    if preprocess(tail).strip(" .!?;"):
        clauses.append(tail)
    return clauses


def _unresolved_clauses(text, model, top_k):
    result = classify_text(text, model, top_k=top_k)
    if result["status"] == "CLASSIFIED":
        result.update(status="MANUAL_REVIEW", review_required=True)
    result["reason_codes"].append("POSSIBLE_MULTIPLE_REQUESTS")
    return result


def classify_text_multi(text: str, model, *, top_k: int = 5, max_intents: int = 5) -> dict:
    """Conservatively classify independently phrased clauses in one message.

    This is a heuristic decomposition. Every multi-clause result remains subject
    to human review until the detector has independent validation.
    """
    if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS:
        return classify_text(text, model, top_k=top_k)
    parts = split_request_clauses(text)
    if len(parts) < 2:
        return classify_text(text, model, top_k=top_k)
    if len(parts) > max_intents:
        return _unresolved_clauses(text, model, top_k)

    results = [classify_text(part, model, top_k=top_k) for part in parts]
    if any(not result.get("classification") or result["status"] == "OOD" for result in results):
        return _unresolved_clauses(text, model, top_k)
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
        return _unresolved_clauses(text, model, top_k)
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
