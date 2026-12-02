from datetime import datetime, timezone

import pytest

from support_router.feedback import (
    CORRECTED,
    VERIFIED,
    append_feedback,
    feedback_metrics,
    load_feedback,
    make_feedback_event,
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

