from datetime import datetime, timezone

import pytest

from support_router.feedback import (
    CORRECTED,
    VERIFIED,
    append_feedback,
    feedback_metrics,
    load_feedback,
    make_feedback_event,
    make_triage_feedback_event,
    retraining_candidates,
)


def result(intent="track_order"):
    return {
        "classification": {
            "intent": {"label": intent, "confidence": .9, "top_k": []},
            "category": {"label": "ORDER", "confidence": .95},
        },
        "model": {"model_id": "m-1", "taxonomy_version": "bitext-sample-2020-v1"},
    }


def test_confirmed_label_is_auditable_and_never_contains_text_by_default(tmp_path):
    event = make_feedback_event(result(), confirmed=True, reviewer_id="reviewer-1",
                                now=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert event["outcome"] == VERIFIED
    assert event["reviewed_intent"] == "track_order"
    assert event["reviewed_category"] == "ORDER"
    assert event["deidentified_text"] is None
    append_feedback(tmp_path / "feedback.jsonl", event)
    assert load_feedback(tmp_path / "feedback.jsonl") == [event]


def test_correction_requires_original_bitext_intent_and_does_not_train(tmp_path):
    event = make_feedback_event(result(), "change_order", confirmed=False, reviewer_id="reviewer-2",
                                deidentified_text="Please change my order")
    assert event["outcome"] == CORRECTED
    assert event["reviewed_category"] == "ORDER"
    candidates = retraining_candidates([event])
    assert list(candidates.intent) == ["change_order"]
    assert set(candidates.source_type) == {"human_review"}
    assert set(candidates.annotation_status) == {"human_verified"}
    assert feedback_metrics([event])["outcomes"] == {CORRECTED: 1}


def test_feedback_rejects_unknown_or_contradictory_labels():
    with pytest.raises(ValueError, match="contradicts"):
        make_feedback_event(result(), "change_order", confirmed=True, reviewer_id="r")
    with pytest.raises(ValueError, match="differ"):
        make_feedback_event(result(), "track_order", confirmed=False, reviewer_id="r")
    bad = result()
    bad["classification"]["category"]["label"] = "PAYMENT"
    with pytest.raises(ValueError, match="belongs to ORDER"):
        make_feedback_event(bad, confirmed=True, reviewer_id="r")



@pytest.mark.parametrize(("outcome", "labels"), [
    ("OUT_OF_SCOPE", []), ("NEEDS_CLARIFICATION", []),
    ("MULTIPLE", ["track_order", "get_refund"]), ("ROUTED", ["get_refund"]),
])
def test_triage_records_and_loads_every_operator_decision(tmp_path, outcome, labels):
    path = tmp_path / "feedback.jsonl"
    event = make_triage_feedback_event(
        result(), outcome, labels, reviewer_id="operator",
        deidentified_text="Can I get my money back?", review_seconds=4.5,
    )
    append_feedback(path, event)
    assert load_feedback(path) == [event]
    assert feedback_metrics([event])["triage"]["median_review_seconds"] == 4.5
    assert retraining_candidates([event]).intent.tolist() == (labels if outcome == "ROUTED" else [])


def test_triage_records_suggestions_and_queue_changes():
    proposal = result()
    proposal["classification"]["intent"]["top_k"] = [
        {"label": "track_order"}, {"label": "get_refund"}, {"label": "track_refund"}
    ]
    event = make_triage_feedback_event(proposal, "ROUTED", ["get_refund"], reviewer_id="operator")
    summary = feedback_metrics([event])["triage"]
    assert summary["correct_in_top3"] == summary["suggested_queue_changed"] == 1
    with pytest.raises(ValueError, match="number of selected intents"):
        make_triage_feedback_event(proposal, "NEEDS_CLARIFICATION", ["get_refund"], reviewer_id="operator")
