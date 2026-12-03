"""Measure intake outcomes from an independently labelled shadow sample."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter

from support_router.intake_filter import CLARIFY, FORWARD, QUARANTINE

LABELS = {"SUPPORT", "SPAM", "INSUFFICIENT_CONTEXT"}
ACTIONS = {FORWARD, CLARIFY, QUARANTINE}


def audit(rows):
    seen = set()
    counts = Counter()
    for row in rows:
        request_id, label, action = row["request_id"], row["label"], row["proposed_action"]
        if not request_id or request_id in seen or label not in LABELS or action not in ACTIONS:
            raise ValueError("Each row needs a unique request_id, a supported label and a proposed_action")
        seen.add(request_id)
        counts[label, action] += 1
    if not seen:
        raise ValueError("The shadow sample is empty")
    total = {label: sum(counts[label, action] for action in ACTIONS) for label in LABELS}
    predicted = {action: sum(counts[label, action] for label in LABELS) for action in ACTIONS}

    def rate(count, population):
        return {"count": count, "population": population, "rate": count / population if population else None}

    return {
        "cases": len(seen),
        "confusion": {label: {action: counts[label, action] for action in sorted(ACTIONS)} for label in sorted(LABELS)},
        "spam_quarantine_recall": rate(counts["SPAM", QUARANTINE], total["SPAM"]),
        "quarantine_precision": rate(counts["SPAM", QUARANTINE], predicted[QUARANTINE]),
        "support_quarantine_rate": rate(counts["SUPPORT", QUARANTINE], total["SUPPORT"]),
        "support_clarification_rate": rate(counts["SUPPORT", CLARIFY], total["SUPPORT"]),
        "correct_spam_removed_share": rate(counts["SPAM", QUARANTINE], len(seen)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=argparse.FileType("r", encoding="utf-8"))
    args = parser.parse_args()
    with args.sample as stream:
        try:
            result = audit(csv.DictReader(stream))
        except (KeyError, ValueError) as exc:
            parser.error(f"Invalid shadow sample. {exc}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
