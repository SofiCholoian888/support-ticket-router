"""Save and validate intent-classifier artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib

from .config import PREPROCESS_VERSION, SCHEMA_VERSION
from .taxonomy import DATASET_HASH, DATASET_ID, TAXONOMY_PATH, TAXONOMY_VERSION
from .utils import runtime_versions, sha256_file, write_json

DECISION_MODULES = (
    "config.py",
    "text.py",
    "taxonomy.py",
    "models.py",
    "rules.py",
    "classification.py",
)
ARTIFACT_NAME = "intent_classifier.joblib"
METADATA_NAME = "intent_classifier_meta.json"


def decision_code_sha256() -> str:
    """Hash the code that determines the predicted intent and response status."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in DECISION_MODULES:
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((root / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    digest.update(b"bitext_taxonomy.json\0")
    digest.update(TAXONOMY_PATH.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def save_bundle(bundle, directory, test_metrics=None, *, validation_metrics=None):
    """Persist an intent model with provenance and exact taxonomy identity."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ARTIFACT_NAME
    joblib.dump(bundle, path, compress=3)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "model_id": bundle.model_id,
        "model_name": bundle.model_name,
        "model_type": type(bundle.model).__name__,
        "base_type": type(bundle.base_model.named_steps["clf"]).__name__,
        "classes": list(map(str, bundle.classes_)),
        "dataset_id": DATASET_ID,
        "dataset_sha256": DATASET_HASH,
        "taxonomy_version": TAXONOMY_VERSION,
        "target_column": "intent",
        "preprocess_version": PREPROCESS_VERSION,
        "policy": bundle.policy,
        "artifact_sha256": sha256_file(path),
        "module_sha256": decision_code_sha256(),
        "module_sha256_covers": list(DECISION_MODULES) + ["data/metadata/bitext_taxonomy.json"],
        "versions": runtime_versions(),
        "provenance": bundle.metadata,
        "test": test_metrics,
        "security_notice": "Adjacent SHA256 is not authenticity; joblib is unsafe for untrusted artifacts",
    }
    if validation_metrics is not None:
        meta["validation"] = validation_metrics
    write_json(directory / METADATA_NAME, meta)
    return path, meta


def load_bundle(directory, *, trust_local_artifact=False):
    """Load a trusted local artifact only after checking code and metadata hashes."""
    if not trust_local_artifact:
        raise PermissionError(
            "Only load artifacts created in this trusted runtime; explicit trust_local_artifact=True required"
        )
    directory = Path(directory)
    meta = json.loads((directory / METADATA_NAME).read_text(encoding="utf-8"))
    artifact = directory / ARTIFACT_NAME
    if sha256_file(artifact) != meta["artifact_sha256"]:
        raise ValueError("Artifact SHA256 mismatch")
    if meta.get("dataset_id") != DATASET_ID or meta.get("dataset_sha256") != DATASET_HASH:
        raise ValueError("Artifact source dataset identity mismatch")
    if meta.get("taxonomy_version") != TAXONOMY_VERSION:
        raise ValueError("Artifact taxonomy version mismatch")
    if meta["versions"]["scikit-learn"] != runtime_versions()["scikit-learn"]:
        raise ValueError("scikit-learn version mismatch: use recorded version or retrain")
    if meta["module_sha256"] != decision_code_sha256():
        raise ValueError("support_router decision code differs from the code that exported the artifact; retrain")
    obj = joblib.load(artifact)
    if obj.model_id != meta["model_id"] or list(obj.classes_) != meta["classes"] or obj.policy != meta["policy"]:
        raise ValueError("Artifact metadata mismatch")
    features = getattr(getattr(obj, "base_model", None), "named_steps", {}).get("features")
    if hasattr(features, "cache_results"):
        # Serving must not retain one embedding for every incoming ticket.
        features.cache_results = False
        from .semantic_encoder import clear_embedding_cache

        clear_embedding_cache()
    return obj, meta
