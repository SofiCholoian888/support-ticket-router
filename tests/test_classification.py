import numpy as np
import pytest

from support_router.classification import classify_text, classify_text_multi, split_request_clauses
from support_router.taxonomy import INTENTS


class StubModel:
    classes_ = np.asarray(INTENTS)
    model_id = "test-intent-model"

    def __init__(self, policy=None):
        self.policy = policy or {}
        self.bad = False

    def predict_proba(self, texts):
        if self.bad:
            return np.full((len(texts), len(INTENTS)), np.nan)
        rows = []
        for text in texts:
            normalized = text.lower()
            selected = ("recover_password" if "password" in normalized else
                        "track_refund" if "refund" in normalized else "track_order")
            probs = np.full(len(INTENTS), .01 / (len(INTENTS) - 1))
            probs[list(INTENTS).index(selected)] = .99
            rows.append(probs)
        return np.asarray(rows)

    def similarity(self, texts):
        return np.full(len(texts), .9)


def test_single_prediction_returns_intent_and_registry_parent():
    result = classify_text("I need help with my order", StubModel())
    assert result["classification"]["intent"]["label"] == "track_order"
    assert result["classification"]["category"]["label"] == "ORDER"
    assert result["classification"]["category"]["source"] == "taxonomy_probability_sum"
    assert sum(result["classification"]["category_probabilities"].values()) == pytest.approx(1.0)
    assert result["status"] == "MANUAL_REVIEW"
    assert result["review_required"] is True
    assert "CLASSIFICATION_THRESHOLDS_NOT_VALIDATED" in result["reason_codes"]


def test_only_validated_thresholds_can_remove_review_gate():
    policy = {
        "validation_status": "VALIDATED",
        "minimum_confidence": .8,
        "minimum_similarity": .5,
        "minimum_margin": .2,
    }
    result = classify_text("I need help with my order", StubModel(policy))
    assert result["status"] == "CLASSIFIED"
    assert result["review_required"] is False

    unvalidated = dict(policy, validation_status="NOT_VALIDATED")
    result = classify_text("I need help with my order", StubModel(unvalidated))
    assert result["review_required"] is True


def test_empty_or_placeholder_text_is_rejected_without_prediction():
    result = classify_text("{{Order Number}}", StubModel())
    assert result["status"] == "INVALID_INPUT"
    assert result["classification"] is None
    assert result["review_required"] is True

    too_long = classify_text("x" * 5001, StubModel())
    assert too_long["status"] == "INVALID_INPUT"
    assert too_long["reason_codes"] == ["TEXT_TOO_LONG"]


def test_invalid_probabilities_fail_closed():
    model = StubModel()
    model.bad = True
    result = classify_text("I need help with my order", model)
    assert result["status"] == "MODEL_ERROR"
    assert result["classification"] is None
    assert result["review_required"] is True


def test_multi_intent_uses_only_taxonomy_labels_and_requires_review():
    result = classify_text_multi("Reset my password and check my refund", StubModel())
    intents = result["classification"]["intents"]
    assert [item["intent"] for item in intents] == ["recover_password", "track_refund"]
    assert [item["category"] for item in intents] == ["ACCOUNT", "REFUNDS"]
    assert result["status"] == "MULTI_INTENT_REVIEW"
    assert result["review_required"] is True
    assert "MULTIPLE_INTENTS_HEURISTIC_DECOMPOSITION" in result["reason_codes"]


def test_risk_detection_is_independent_from_taxonomy_prediction():
    result = classify_text("I will sue you", StubModel())
    assert "POSSIBLE_LEGAL_CLAIM" in result["risk_flags"]
    assert result["classification"]["intent"]["label"] in INTENTS


def test_category_label_follows_top_intent_while_probability_sums_children():
    class SplitModel(StubModel):
        def predict_proba(self, texts):
            probabilities = np.zeros(len(INTENTS))
            probabilities[list(INTENTS).index("recover_password")] = .40
            probabilities[list(INTENTS).index("delete_account")] = .35
            probabilities[list(INTENTS).index("track_order")] = .25
            return np.tile(probabilities, (len(texts), 1))

    result = classify_text("I need help please", SplitModel())
    prediction = result["classification"]
    assert prediction["intent"]["label"] == "recover_password"
    assert prediction["category"]["label"] == "ACCOUNT"
    assert prediction["category"]["confidence"] == pytest.approx(.75)



def test_multi_intent_cannot_bypass_input_length_limit():
    result = classify_text_multi("Cancel my order; " + "x" * 5000, StubModel())
    assert result["status"] == "INVALID_INPUT"
    assert result["reason_codes"] == ["TEXT_TOO_LONG"]


def test_independent_sentence_requests_retain_punctuation():
    message = "Reset my password. Check my refund?"
    assert split_request_clauses(message) == ["Reset my password.", "Check my refund?"]
    result = classify_text_multi(message, StubModel())
    assert result["status"] == "MULTI_INTENT_REVIEW"
    assert [item["intent"] for item in result["classification"]["intents"]] == ["recover_password", "track_refund"]


@pytest.mark.parametrize("message", [
    "Please send the return label. I need it by Friday.",
    "Please track my parcel and my replacement part.",
])
def test_explanation_and_coordinated_objects_stay_with_request(message):
    assert split_request_clauses(message) == [message]


@pytest.mark.parametrize("message", [
    "My card was replaced after you sent the refund. Can you check where it went?",
    "I was charged for an add-on I never used. Send that amount back.",
    "The extra delivery fee should not have been taken. Please return that amount.",
    "I need a refund. Please let me know what the next step is.",
])
def test_context_and_dependent_followups_stay_with_request(message):
    assert split_request_clauses(message) == [message]


def test_two_self_contained_questions_split():
    assert split_request_clauses("What is your normal delivery time? How can I pay for an order?") == [
        "What is your normal delivery time?", "How can I pay for an order?",
    ]


def test_unresolved_multiple_clauses_stay_in_review_with_validated_policy():
    model = StubModel()
    model.policy = {"validation_status": "VALIDATED", "minimum_confidence": 0.0, "minimum_similarity": 0.0}
    result = classify_text_multi("Check my refund. Check my refund?", model)
    assert result["review_required"]
    assert "POSSIBLE_MULTIPLE_REQUESTS" in result["reason_codes"]
