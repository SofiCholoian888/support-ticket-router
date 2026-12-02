from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from support_router.api import MAX_BATCH, MAX_TEXT_CHARS, create_app
from support_router.taxonomy import INTENTS


class ApiModel:
    classes_ = list(INTENTS)
    model_id = "api-test-model"
    model_name = "test-model"
    policy = {}

    def predict_proba(self, texts):
        import numpy as np

        rows = []
        for text in texts:
            intent = "recover_password" if "password" in text.lower() else "track_refund"
            values = np.full(len(INTENTS), .01 / (len(INTENTS) - 1))
            values[list(INTENTS).index(intent)] = .99
            rows.append(values)
        return np.asarray(rows)

    def similarity(self, texts):
        import numpy as np

        return np.full(len(texts), .9)


def client():
    app = create_app(model=ApiModel(), metadata={"model_id": "api-test-model", "model_name": "test-model"},
                     registry=CollectorRegistry())
    return TestClient(app)


def test_health_readiness_and_model_card():
    with client() as c:
        assert c.get("/health").json() == {"status": "ok"}
        assert c.get("/ready").json()["status"] == "ready"
        card = c.get("/v1/model").json()
        assert card["target_column"] == "intent"
        assert len(card["intents"]) == 27


def test_classify_response_contains_hierarchical_result():
    with client() as c:
        response = c.post("/v1/classify", json={"text": "Reset my password", "request_id": "A-1"})
        assert response.status_code == 200
        body = response.json()
        assert body["request_id"] == "A-1"
        assert body["classification"]["intent"]["label"] == "recover_password"
        assert body["classification"]["category"]["label"] == "ACCOUNT"
        assert body["review_required"] is True
        assert body["model"]["model_id"] == "api-test-model"


def test_batch_classification_preserves_request_order_and_supports_multiple_intents():
    with client() as c:
        body = c.post("/v1/classify/batch", json={"items": [
            {"text": "Reset my password and check my refund", "request_id": "one"},
            {"text": "Check my refund", "request_id": "two"},
        ]}).json()
        assert [item["request_id"] for item in body["results"]] == ["one", "two"]
        assert body["results"][0]["status"] == "MULTI_INTENT_REVIEW"
        assert body["results"][1]["classification"]["intent"]["label"] == "track_refund"


def test_invalid_requests_are_sanitized_and_old_route_is_gone():
    secret = "customer@example.com " + "x" * MAX_TEXT_CHARS
    with client() as c:
        response = c.post("/v1/classify", json={"text": secret})
        assert response.status_code == 422
        assert "customer@example.com" not in response.text
        assert c.get("/v1/classify").status_code == 405


def test_batch_limits_and_unknown_fields():
    with client() as c:
        assert c.post("/v1/classify/batch", json={"items": []}).status_code == 422
        assert c.post("/v1/classify/batch", json={"items": [{"text": "x"}] * (MAX_BATCH + 1)}).status_code == 422
        assert c.post("/v1/classify", json={"text": "x", "extra": True}).status_code == 422
        assert c.post("/v1/classify", json={"text": 42}).status_code == 422


def test_empty_text_returns_reviewable_invalid_input():
    with client() as c:
        body = c.post("/v1/classify", json={"text": ""}).json()
        assert body["status"] == "INVALID_INPUT"
        assert body["review_required"] is True
