"""Release-level checks for the model that the Gradio notebook loads."""
from pathlib import Path

import numpy as np
import pytest

from support_router.artifacts import load_bundle
from support_router.classification import classify_batch
from support_router.intake_filter import CLARIFY, FORWARD, QUARANTINE, load_intake_filter
from support_router.taxonomy import INTENTS

ROOT = Path(__file__).resolve().parents[1]


def test_demo_model_batch_parity_and_routes():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    bundle, _ = load_bundle(ROOT / "models/colab", trust_local_artifact=True)
    messages = ["Where is my refund?", "I forgot my password", "Reset my password and check my refund"]
    batch = bundle.predict_proba(messages)
    individual = np.vstack([bundle.predict_proba([text]) for text in messages])
    assert np.allclose(individual, batch, atol=1e-6)
    assert batch.shape == (len(messages), len(INTENTS))
    single, password, multiple = classify_batch(messages, bundle)
    assert single["classification"]["intent"]["label"] == "track_refund"
    assert password["classification"]["intent"]["label"] == "recover_password"
    assert {part["intent"] for part in multiple["classification"]["intents"]} == {"recover_password", "track_refund"}
    assert all(row["review_required"] for row in (single, password, multiple))


def test_demo_intake_examples():
    gate = load_intake_filter()
    assert gate.decide("123456").action == CLARIFY
    assert gate.decide("123456", previous_agent_message="Could you give me your order number?").action == FORWARD
    spam = "Congratulations! You've won a cash prize. Claim now at https://example.com/win"
    assert gate.decide(spam).action == QUARANTINE
    assert gate.decide("I received a scam text asking me to claim a prize at https://example.com").action == FORWARD
