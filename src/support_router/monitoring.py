"""Bounded-cardinality Prometheus metrics for intent classification."""
from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

LATENCY_BUCKETS = (.005, .01, .025, .05, .1, .25, .5, 1., 2.5, 5.)
SCORE_BUCKETS = (.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, 1.)
LENGTH_BUCKETS = (0, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)


class ClassifierMetrics:
    """Per-app metrics; raw text and request identifiers are never labels."""

    content_type = CONTENT_TYPE_LATEST

    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.requests = Counter("classifier_http_requests", "HTTP requests", ["endpoint", "method", "status_code"], registry=r)
        self.latency = Histogram("classifier_http_request_duration_seconds", "HTTP response duration",
                                 ["endpoint"], buckets=LATENCY_BUCKETS, registry=r)
        self.decisions = Counter("classifier_decisions", "Classification outcomes", ["status"], registry=r)
        self.intent = Counter("classifier_predicted_intent", "Predicted intent labels", ["intent"], registry=r)
        self.category = Counter("classifier_predicted_category", "Derived category labels", ["category"], registry=r)
        self.risk_flags = Counter("classifier_risk_flags", "Heuristic review flags", ["flag"], registry=r)
        self.reasons = Counter("classifier_reason_codes", "Review reason codes", ["reason"], registry=r)
        self.confidence = Histogram("classifier_intent_confidence", "Top intent probability", buckets=SCORE_BUCKETS, registry=r)
        self.text_length = Histogram("classifier_input_length_chars", "Input length in characters",
                                     buckets=LENGTH_BUCKETS, registry=r)
        self.intake = Counter("classifier_intake_actions", "Intake actions and recommendations",
                              ["mode", "action", "proposed_action", "reason"], registry=r)
        self.model_loaded = Gauge("classifier_model_loaded", "1 when a verified model is loaded", registry=r)
        self.model_info = Gauge("classifier_model_info", "Loaded model identity", ["model_id", "model_name"], registry=r)

    def observe_request(self, endpoint, method, status_code, seconds):
        self.requests.labels(endpoint, method, str(status_code)).inc()
        self.latency.labels(endpoint).observe(seconds)

    def observe_classification(self, result, text_length):
        self.decisions.labels(result["status"]).inc()
        self.text_length.observe(text_length)
        classification = result.get("classification")
        if classification:
            if "intent" in classification:
                intents = [{
                    "intent": classification["intent"]["label"],
                    "category": classification["category"]["label"],
                    "confidence": classification["intent"]["confidence"],
                }]
            else:
                intents = classification.get("intents", [])
            for intent in intents:
                self.intent.labels(intent["intent"]).inc()
                self.category.labels(intent["category"]).inc()
            if intents:
                self.confidence.observe(max(intent["confidence"] for intent in intents))
        for flag in result.get("risk_flags", []):
            self.risk_flags.labels(flag).inc()
        for reason in result.get("reason_codes", []):
            self.reasons.labels(reason).inc()

    def observe_intake(self, decision):
        self.intake.labels(decision["mode"], decision["action"], decision["proposed_action"], decision["reason"]).inc()

    def set_model(self, meta):
        self.model_loaded.set(1)
        self.model_info.labels(str(meta.get("model_id", "injected")), str(meta.get("model_name", "unknown"))).set(1)

    def render(self) -> bytes:
        return generate_latest(self.registry)
