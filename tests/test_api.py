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


SPAM_MESSAGE = "Congratulations! You've won a cash prize. Claim now at https://example.com/win"


def test_intake_shadow_logs_the_recommendation_and_keeps_routing():
    with client() as c:
        response = c.post("/v1/intake", json={"text": SPAM_MESSAGE, "request_id": "shadow-1"})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["mode"] == "shadow"
        assert result["action"] == "FORWARD"
        assert result["proposed_action"] == "QUARANTINE"
        assert result["routing"] is not None
        assert result["quarantine_id"] is None
        metrics = c.get("/metrics").text
        assert 'proposed_action="QUARANTINE"' in metrics
        assert "shadow-1" not in metrics
        assert SPAM_MESSAGE not in response.text


def test_intake_enforces_context_and_quarantines_until_released(tmp_path):
    from support_router.intake import IntakeGate
    from support_router.intake_filter import load_intake_filter
    from support_router.quarantine import Quarantine

    database = tmp_path / "quarantine.sqlite"
    store = Quarantine(database)
    gate = IntakeGate(load_intake_filter(), "enforce", store)
    app = create_app(model=ApiModel(), intake_gate=gate)
    with TestClient(app) as c:
        for text in ("", "???", "asdfgh", "123456"):
            clarified = c.post("/v1/intake", json={"text": text}).json()
            assert clarified["action"] == "CLARIFY"
            assert clarified["clarification_prompt"]
            assert clarified["routing"] is None
        for request in (
            {"text": "???", "open_ticket": True},
            {"text": "123456", "previous_agent_message": "Could you give me your order number?"},
            {"text": "???", "clarification_attempted": True},
            {"text": SPAM_MESSAGE, "open_ticket": True},
            {"text": "I received a scam text asking me to claim a prize at https://example.com"},
            {"text": "My promo code doesn’t work"},
            {"text": "refund"},
        ):
            forwarded = c.post("/v1/intake", json=request).json()
            assert forwarded["action"] == "FORWARD", request
            assert forwarded["routing"] is not None, request
        for text in (
            "Where is my refund?",
            "I received a scam text asking me to claim a prize at https://example.com",
            "Stop sending me ads that say 'claim your prize' at https://example.com",
            "https://example.com/screenshot",
        ):
            observed = c.post("/v1/intake", json={"text": text}).json()
            assert observed["action"] == "FORWARD"
            assert isinstance(observed["score"], float)
        payload = {"text": SPAM_MESSAGE, "request_id": "spam-1"}
        held = c.post("/v1/intake", json=payload).json()
        entry_id = held["quarantine_id"]
        assert held["action"] == "QUARANTINE"
        assert held["forward_to_operator"] is False
        assert held["routing"] is None
        assert c.post("/v1/intake", json=payload).json() == held
        assert c.post("/v1/intake", json={**payload, "text": "Where is my refund?"}).status_code == 409
        reopened = Quarantine(database)
        assert len(reopened.list()) == 1 and "text" not in reopened.list()[0].keys()
        restored = dict(reopened.release(entry_id))
        assert restored["text"] == SPAM_MESSAGE
        assert dict(reopened.release(entry_id)) == restored
        assert len(reopened.list(released=True)) == 1
        released = c.post("/v1/intake", json=payload).json()
        assert released["action"] == "FORWARD"
        assert released["reason"] == "released_from_quarantine"
        assert released["routing"] is not None


def test_intake_storage_failure_requests_retry(tmp_path, monkeypatch):
    import sqlite3

    from support_router.intake import IntakeGate
    from support_router.intake_filter import load_intake_filter
    from support_router.quarantine import Quarantine

    gate = IntakeGate(load_intake_filter(), "enforce", Quarantine(tmp_path / "quarantine.sqlite"))

    def unavailable(**kwargs):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(gate.quarantine, "hold", unavailable)
    with TestClient(create_app(model=ApiModel(), intake_gate=gate)) as c:
        response = c.post("/v1/intake", json={"text": SPAM_MESSAGE})
        assert response.status_code == 503
        assert "disk full" not in response.text
        assert c.post("/v1/intake", json={"text": "Where is my refund?"}).json()["forward_to_operator"]
