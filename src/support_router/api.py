"""FastAPI service for hierarchical text-to-intent classification."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from .artifacts import load_bundle
from .classification import classify_batch, classify_text_multi
from .config import VERSION
from .intake import IntakeConflict, IntakeGate
from .monitoring import ClassifierMetrics
from .paths import models_dir
from .taxonomy import CATEGORIES, DATASET_ID, TAXONOMY_VERSION

MAX_TEXT_CHARS = int(os.environ.get("ROUTER_MAX_TEXT_CHARS", "5000"))
MAX_BATCH = int(os.environ.get("ROUTER_MAX_BATCH", "100"))
KNOWN_ENDPOINTS = {"/", "/health", "/ready", "/metrics", "/v1/model",
                   "/v1/classify", "/v1/classify/batch", "/v1/intake", "/docs", "/openapi.json"}

log = logging.getLogger("support_router.api")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(os.environ.get("ROUTER_LOG_LEVEL", "INFO"))
    log.propagate = False


class ClassificationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(strict=True, max_length=MAX_TEXT_CHARS)
    request_id: str | None = Field(default=None, strict=True, max_length=128,
                                   pattern=r"^[A-Za-z0-9_.:-]+$")


class IntakeIn(ClassificationIn):
    open_ticket: bool = Field(default=False, strict=True)
    clarification_attempted: bool = Field(default=False, strict=True)
    previous_agent_message: str | None = Field(default=None, strict=True, max_length=MAX_TEXT_CHARS)


class BatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[ClassificationIn] = Field(min_length=1, max_length=MAX_BATCH)


def _json_log(event: str, **fields) -> None:
    """Log metadata only; request text and validation input are never included."""
    log.info(json.dumps({"event": event, **fields}, ensure_ascii=False, default=str))


def create_app(models_directory=None, registry=None, *, model=None, metadata=None, intake_gate=None) -> FastAPI:
    state = {"model": model, "meta": metadata, "error": None if model is not None else "model is not loaded yet"}
    metrics = ClassifierMetrics(registry)

    def load_model():
        if model is not None:
            state.update(model=model, meta=metadata or {}, error=None)
            metrics.set_model(state["meta"])
            return
        directory = models_directory or models_dir()
        try:
            loaded, meta = load_bundle(directory, trust_local_artifact=True)
        except Exception as exc:
            state.update(model=None, meta=None, error=f"{type(exc).__name__}: {exc}")
            metrics.model_loaded.set(0)
            _json_log("model_load_failed", directory=str(directory), error=state["error"])
            return
        state.update(model=loaded, meta=meta, error=None)
        metrics.set_model(meta)
        _json_log("model_loaded", model_id=meta["model_id"], taxonomy_version=meta["taxonomy_version"])

    @asynccontextmanager
    async def lifespan(_app):
        load_model()
        _app.state.intake_gate = intake_gate if intake_gate is not None else IntakeGate.from_environment()
        yield

    app = FastAPI(
        title="Support Ticket Intent Classifier",
        version=VERSION,
        lifespan=lifespan,
        description="Returns one of the original Bitext intents and its deterministic parent category.",
    )
    app.state.classifier = state
    app.state.metrics = metrics
    app.state.reload_model = load_model

    @app.exception_handler(RequestValidationError)
    async def sanitized_validation_error(_request: Request, exc: RequestValidationError):
        errors = [{"location": list(item.get("loc", ())), "type": item.get("type", "invalid_request")}
                  for item in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.middleware("http")
    async def observe_http(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        endpoint = request.url.path if request.url.path in KNOWN_ENDPOINTS else "other"
        method = request.method if request.method in {"GET", "POST", "HEAD"} else "OTHER"
        metrics.observe_request(endpoint, method, response.status_code,
                                time.perf_counter() - started)
        return response

    @app.get("/")
    def root():
        return {"service": "support-ticket-intent-classifier", "version": VERSION}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if state["model"] is None:
            return JSONResponse(status_code=503, content={"status": "not_ready", "reason": state["error"]})
        return {"status": "ready", "model_id": state["model"].model_id,
                "taxonomy_version": TAXONOMY_VERSION}

    @app.get("/metrics")
    def prometheus_metrics():
        return Response(metrics.render(), media_type=metrics.content_type)

    @app.get("/v1/model")
    def model_card():
        if state["model"] is None:
            return JSONResponse(status_code=503, content={"status": "not_ready", "reason": state["error"]})
        meta = state["meta"] or {}
        return {"model_id": state["model"].model_id, "model_name": state["model"].model_name,
                "dataset_id": DATASET_ID, "taxonomy_version": TAXONOMY_VERSION,
                "intents": list(state["model"].classes_), "categories": list(CATEGORIES),
                "target_column": "intent", "evaluation": meta.get("validation", meta.get("test"))}

    @app.post("/v1/intake")
    def intake(payload: IntakeIn, request: Request):
        if state["model"] is None:
            return JSONResponse(status_code=503, content={"status": "not_ready", "reason": state["error"]})
        try:
            decision = request.app.state.intake_gate.assess(
                payload.text, request_id=payload.request_id, open_ticket=payload.open_ticket,
                clarification_attempted=payload.clarification_attempted,
                previous_agent_message=payload.previous_agent_message,
            )
        except IntakeConflict:
            return JSONResponse(status_code=409, content={"detail": "request_id is already in use"})
        except (OSError, sqlite3.Error):
            _json_log("intake_quarantine_unavailable")
            return JSONResponse(status_code=503, content={"detail": "Intake storage unavailable. Retry."})
        metrics.observe_intake(decision)
        routing = None
        if decision["forward_to_operator"]:
            routing = classify_text_multi(payload.text, state["model"])
            metrics.observe_classification(routing, len(payload.text))
        return {"request_id": payload.request_id, **decision, "routing": routing}

    @app.post("/v1/classify")
    def classify(payload: ClassificationIn):
        if state["model"] is None:
            return JSONResponse(status_code=503, content={"status": "not_ready", "reason": state["error"]})
        result = classify_text_multi(payload.text, state["model"])
        metrics.observe_classification(result, len(payload.text))
        return {"request_id": payload.request_id, **result}

    @app.post("/v1/classify/batch")
    def classify_many(payload: BatchIn):
        if state["model"] is None:
            return JSONResponse(status_code=503, content={"status": "not_ready", "reason": state["error"]})
        results = classify_batch([item.text for item in payload.items], state["model"])
        for item, result in zip(payload.items, results):
            metrics.observe_classification(result, len(item.text))
        return {"results": [{"request_id": item.request_id, **result}
                             for item, result in zip(payload.items, results)]}

    return app


app = create_app()


def main(argv=None):
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the support ticket intent classification API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    uvicorn.run("support_router.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
