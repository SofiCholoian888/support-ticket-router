"""Auditable human review records; corrections never trigger automatic training."""
from __future__ import annotations

import hashlib
import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .taxonomy import category_for_intent, validate_label_pair

VERIFIED = "VERIFIED"
CORRECTED = "CORRECTED"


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
    if deidentified_text is not None and (not isinstance(deidentified_text, str) or not deidentified_text.strip()):
        raise ValueError("deidentified_text must be a non-empty string when provided")
    if deidentified_text is not None and len(deidentified_text) > 5000:
        raise ValueError("deidentified_text exceeds 5000 characters")
    timestamp = now or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        raise ValueError("now must include a timezone")
    text_digest = hashlib.sha256(deidentified_text.encode("utf-8")).hexdigest() if deidentified_text else None
    return {
        "event_id": event_id or uuid.uuid4().hex,
        "timestamp_utc": timestamp.astimezone(timezone.utc).isoformat(),
        "model_id": (result.get("model") or {}).get("model_id", "unknown"),
        "taxonomy_version": (result.get("model") or {}).get("taxonomy_version", "unknown"),
        "outcome": outcome,
        "proposed_intent": proposed,
        "proposed_category": category_for_intent(proposed),
        "reviewed_intent": final,
        "reviewed_category": final_category,
        "reviewer_id": reviewer_id.strip(),
        "source_type": "human_review",
        "annotation_status": "reviewed",
        "deidentified_text": deidentified_text,
        "text_sha256": text_digest,
    }


def append_feedback(path, event):
    """Append one validated review record as JSONL; do not fit a model here."""
    if event.get("source_type") != "human_review" or event.get("annotation_status") != "reviewed":
        raise ValueError("Only completed human review events can be appended")
    validate_label_pair(event["reviewed_intent"], event["reviewed_category"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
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
        validate_label_pair(row.get("reviewed_intent"), row.get("reviewed_category"))
        rows.append(row)
    return rows


def feedback_metrics(events):
    events = list(events)
    outcomes = Counter(event.get("outcome", "UNKNOWN") for event in events)
    proposed = Counter(event.get("proposed_intent", "UNKNOWN") for event in events)
    corrected = Counter(event.get("proposed_intent") for event in events if event.get("outcome") == CORRECTED)
    return {"n": len(events), "outcomes": dict(outcomes), "per_proposed_intent": {
        label: {"reviewed_n": count, "corrected_n": corrected.get(label, 0)}
        for label, count in sorted(proposed.items())
    }}


def retraining_candidates(events):
    """Return only de-identified, human-reviewed examples; no automatic fitting."""
    rows = []
    for event in events:
        text = event.get("deidentified_text")
        intent = event.get("reviewed_intent")
        if (event.get("annotation_status") != "reviewed" or not text or not intent
                or event.get("outcome") not in {VERIFIED, CORRECTED}):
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
