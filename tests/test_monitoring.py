from prometheus_client import CollectorRegistry

from support_router.monitoring import ClassifierMetrics
from support_router.taxonomy import INTENTS


def test_metrics_track_bounded_classification_metadata_not_text():
    metrics = ClassifierMetrics(CollectorRegistry())
    metrics.set_model({"model_id": "m1", "model_name": "test"})
    result = {
        "status": "MANUAL_REVIEW",
        "classification": {
            "intent": {"label": INTENTS[0], "confidence": .8},
            "category": {"label": "ACCOUNT"},
        },
        "risk_flags": ["POSSIBLE_FRAUD"],
        "reason_codes": ["CLASSIFICATION_THRESHOLDS_NOT_VALIDATED"],
    }
    metrics.observe_classification(result, 23)
    metrics.observe_request("/v1/classify", "POST", 200, .02)
    rendered = metrics.render().decode("utf-8")
    assert "classifier_model_loaded 1.0" in rendered
    assert 'classifier_predicted_intent_total{intent="create_account"} 1.0' in rendered
    assert "customer@example.com" not in rendered
