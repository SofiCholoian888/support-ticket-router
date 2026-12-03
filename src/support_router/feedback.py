"""Auditable human review records; corrections never trigger automatic training."""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from threading import Lock

import pandas as pd

from .taxonomy import category_for_intent, validate_label_pair

VERIFIED = "VERIFIED"
CORRECTED = "CORRECTED"
ROUTED = "ROUTED"
OUT_OF_SCOPE = "OUT_OF_SCOPE"
NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
MULTIPLE = "MULTIPLE"
TRIAGE_OUTCOMES = (ROUTED, OUT_OF_SCOPE, NEEDS_CLARIFICATION, MULTIPLE)
_APPEND_LOCK = Lock()


def _proposed_intent(result):
    classification = result.get("classification") or {}
    intent = classification.get("intent") or {}
    label = intent.get("label")
    if not label:
        raise ValueError("Feedback requires a single proposed Bitext intent")
    category = (classification.get("category") or {}).get("label")
    validate_label_pair(label, category)
    return label


def make_feedback_event(result, reviewed_intent=None, *, confirmed=None, reviewer_id,
                        deidentified_text=None, event_id=None, now=None):
    """Build a reviewed label event with provenance and no raw text by default."""
    proposed = _proposed_intent(result)
    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        raise ValueError("reviewer_id is required")
    if confirmed is True:
        if reviewed_intent is not None and reviewed_intent != proposed:
            raise ValueError("confirmed=True contradicts a different reviewed intent")
        final = proposed
        outcome = VERIFIED
    elif confirmed is False:
        if not reviewed_intent:
            raise ValueError("A correction requires reviewed_intent")
        if reviewed_intent == proposed:
            raise ValueError("A correction must differ from the proposed intent")
        final = reviewed_intent
        outcome = CORRECTED
    else:
        raise ValueError("confirmed must be explicitly true or false")
    final_category = category_for_intent(final)
    return {
        **_feedback_context(result, reviewer_id, deidentified_text, event_id, now),
        "outcome": outcome,
        "proposed_intent": proposed,
        "proposed_category": category_for_intent(proposed),
        "reviewed_intent": final,
        "reviewed_category": final_category,
    }


def _feedback_context(result, reviewer_id, deidentified_text, event_id, now):
    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        raise ValueError("reviewer_id is required")
    if deidentified_text is not None and (not isinstance(deidentified_text, str) or not deidentified_text.strip()):
        raise ValueError("deidentified_text must be a non-empty string when provided")
    if deidentified_text is not None and len(deidentified_text) > 5000:
        raise ValueError("deidentified_text exceeds 5000 characters")
    timestamp = now or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        raise ValueError("now must include a timezone")
    return {
        "event_id": event_id or uuid.uuid4().hex,
        "timestamp_utc": timestamp.astimezone(timezone.utc).isoformat(),
        "model_id": (result.get("model") or {}).get("model_id", "unknown"),
        "taxonomy_version": (result.get("model") or {}).get("taxonomy_version", "unknown"),
        "reviewer_id": reviewer_id.strip(),
        "source_type": "human_review",
        "annotation_status": "reviewed",
        "deidentified_text": deidentified_text,
        "text_sha256": hashlib.sha256(deidentified_text.encode("utf-8")).hexdigest() if deidentified_text else None,
    }


def make_triage_feedback_event(result, outcome, reviewed_intents, *, reviewer_id,
                               deidentified_text=None, review_seconds=None, event_id=None, now=None):
    """Record a human decision for single, multiple or unroutable requests."""
    classification = result.get("classification") or {}
    single = classification.get("intent") or {}
    predicted = classification.get("intents") or []
    proposals = [part["intent"] for part in predicted] if predicted else [single["label"]] if single else []
    ranked = [item["label"] for item in single.get("top_k", [])] or proposals
    event = {
        **_feedback_context(result, reviewer_id, deidentified_text, event_id, now),
        "outcome": outcome,
        "proposed_intents": proposals,
        "suggested_intents": list(dict.fromkeys(ranked))[:3],
        "reviewed_intents": list(reviewed_intents),
        "review_seconds": review_seconds,
    }
    _validate_feedback(event)
    return event


def _validate_feedback(event):
    if "reviewed_intents" not in event:
        validate_label_pair(event.get("reviewed_intent"), event.get("reviewed_category"))
        return
    outcome = event.get("outcome")
    intents = event["reviewed_intents"]
    if outcome not in TRIAGE_OUTCOMES:
        raise ValueError("Unknown triage outcome")
    if (outcome == ROUTED and len(intents) != 1
        or outcome == MULTIPLE and len(intents) < 2
        or outcome in {OUT_OF_SCOPE, NEEDS_CLARIFICATION} and intents):
        raise ValueError("The chosen outcome does not match the number of selected intents")
    for labels in (intents, event["proposed_intents"], event["suggested_intents"]):
        if len(set(labels)) != len(labels):
            raise ValueError("Duplicate feedback intents")
        for label in labels:
            category_for_intent(label)
    seconds = event.get("review_seconds")
    if seconds is not None and (
        not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0
    ):
        raise ValueError("Review time must be finite and non-negative")


def append_feedback(path, event):
    """Append one validated review record as JSONL; do not fit a model here."""
    if event.get("source_type") != "human_review" or event.get("annotation_status") != "reviewed":
        raise ValueError("Only completed human review events can be appended")
    _validate_feedback(event)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _APPEND_LOCK, path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
    return event


def load_feedback(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid feedback JSON on line {line_no}") from exc
        _validate_feedback(row)
        rows.append(row)
    return rows


def feedback_metrics(events):
    events = list(events)
    outcomes = Counter(event.get("outcome", "UNKNOWN") for event in events)
    proposed, corrected = Counter(), Counter()
    for event in events:
        labels = event.get("proposed_intents", [])
        initial = event.get("proposed_intent") or (labels[0] if len(labels) == 1 else None)
        if initial is not None:
            proposed[initial] += 1
            if event["outcome"] == CORRECTED or (
                event["outcome"] == ROUTED and event["reviewed_intents"] != [initial]
            ):
                corrected[initial] += 1
    triage = [event for event in events if "reviewed_intents" in event]
    routed = [event for event in triage if event["outcome"] == ROUTED]
    comparable = [event for event in routed if len(event["proposed_intents"]) == 1]
    times = [event["review_seconds"] for event in triage if event.get("review_seconds") is not None]
    return {"n": len(events), "outcomes": dict(outcomes), "triage": {
        "n": len(triage), "routed": len(routed),
        "correct_in_top3": sum(event["reviewed_intents"][0] in event["suggested_intents"] for event in routed),
        "single_route_comparisons": len(comparable),
        "suggested_queue_changed": sum(
            category_for_intent(event["reviewed_intents"][0]) != category_for_intent(event["proposed_intents"][0])
            for event in comparable
        ),
        "timed": len(times), "median_review_seconds": median(times) if times else None,
    }, "per_proposed_intent": {
        label: {"reviewed_n": count, "corrected_n": corrected.get(label, 0)}
        for label, count in sorted(proposed.items())
    }}


def retraining_candidates(events):
    """Return only de-identified, human-reviewed examples; no automatic fitting."""
    rows = []
    for event in events:
        text = event.get("deidentified_text")
        intent = (event["reviewed_intents"][0] if event.get("outcome") == ROUTED
                  else event.get("reviewed_intent"))
        if (event.get("annotation_status") != "reviewed" or not text or not intent
                or event.get("outcome") not in {VERIFIED, CORRECTED, ROUTED}):
            continue
        category = category_for_intent(intent)
        rows.append({"text": text, "intent": intent, "category": category,
                     "source_type": "human_review", "generation_method": "expert_correction",
                     "annotation_status": "human_verified", "event_id": event.get("event_id")})
    if not rows:
        return pd.DataFrame(columns=["text", "intent", "category", "source_type",
                                     "generation_method", "annotation_status", "event_id"])
    frame = pd.DataFrame(rows)
    conflicts = set(frame.groupby("text").intent.nunique().loc[lambda values: values > 1].index)
    return frame[~frame.text.isin(conflicts)].drop_duplicates(["text", "intent"]).reset_index(drop=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Summarize locally reviewed tickets")
    parser.add_argument("feedback_file", type=Path)
    args = parser.parse_args()
    print(json.dumps(feedback_metrics(load_feedback(args.feedback_file)), indent=2))


if __name__ == "__main__":
    main()
