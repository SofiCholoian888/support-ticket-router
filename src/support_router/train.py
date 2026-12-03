"""Reproducible training for the 27-class Bitext intent classifier."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from .artifacts import load_bundle, save_bundle
from .config import SEED
from .data import (
    assert_split_integrity,
    clean_frame,
    cross_split_similarity,
    group_diagnostics,
    leakage_diagnostics,
    lexical_groups,
    make_splits,
)
from .evaluation import calibration_diagnostics, hierarchical_metrics
from .models import CONFIG_NAMES, calibrate_on_domain, fit_calibrated_bundle
from .paths import models_dir, project_root
from .taxonomy import DATASET_HASH, DATASET_ID, DATASET_VERSION, INTENTS, TAXONOMY_VERSION
from .text import preprocess
from .utils import sha256_file, write_json

DEFAULT_RAW = "data/raw/20000-Utterances-Training-dataset-for-chatbots-virtual-assistant-Bitext-sample.csv"
DEFAULT_MODEL = "linsvc_char_C1"
SPLIT_ROLES = {
    "train": "model fitting",
    "calibration": "probability calibration only",
    "val": "model selection and development diagnostics",
    "test": "one-time final in-corpus evaluation",
}


def build_splits(raw_path, processed_dir):
    raw_path = Path(raw_path)
    if sha256_file(raw_path) != DATASET_HASH:
        raise ValueError("Raw Bitext CSV hash does not match the registered source dataset")
    raw = pd.read_csv(raw_path, keep_default_na=False)
    frame, short, cleaning = clean_frame(raw)
    frame["group"], grouping = lexical_groups(frame.text.tolist(), threshold=.85)
    splits = make_splits(frame)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_csv(processed_dir / f"{name}.csv", index=False, lineterminator="\n")
    short.to_csv(processed_dir / "short_examples_retained.csv", index=False, lineterminator="\n")
    splits = {
        name: pd.read_csv(processed_dir / f"{name}.csv", keep_default_na=False)
        for name in SPLIT_ROLES
    }
    overlap = assert_split_integrity(splits)
    similarity_checks = {
        name: cross_split_similarity(splits["train"], splits[name])[0]
        for name in ("calibration", "val", "test")
    }
    manifest = {
        "seed": SEED,
        "dataset_id": DATASET_ID,
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": DATASET_HASH,
        "taxonomy_version": TAXONOMY_VERSION,
        "raw_sha256": sha256_file(raw_path),
        "cleaning": cleaning,
        "grouping": grouping,
        "group_diagnostics": group_diagnostics(frame),
        "overlap_checks": overlap,
        "leakage_diagnostics": leakage_diagnostics(splits),
        "similarity_checks": similarity_checks,
        "roles": SPLIT_ROLES,
        "splits": {
            name: {
                "rows": len(part),
                "sha256": sha256_file(processed_dir / f"{name}.csv"),
                "intent_counts": part.intent.value_counts().sort_index().to_dict(),
                "category_counts": part.category.value_counts().sort_index().to_dict(),
            }
            for name, part in splits.items()
        },
        "built_by": "support_router.train",
    }
    write_json(processed_dir / "split_manifest.json", manifest)
    return splits, manifest


def add_domain_training(training, splits, path):
    """Add labelled training examples and reject overlap with the Bitext partitions."""
    supplemental = pd.read_csv(path, sep="\t", keep_default_na=False, dtype=str)
    if not {"case_id", "intent", "text"}.issubset(supplemental.columns) or supplemental.empty:
        raise ValueError("Domain TSV must have case_id, intent and text with at least one row")
    ids = supplemental.case_id.str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Domain TSV must have unique non-empty case IDs")
    if set(supplemental.intent) - set(INTENTS):
        raise ValueError("Domain training labels must be original Bitext intents")
    normalized = supplemental.text.map(preprocess)
    if normalized.eq("").any() or normalized.duplicated().any():
        raise ValueError("Domain training texts must be non-empty and unique after normalization")
    if any(set(normalized) & set(frame.text) for frame in splits.values()):
        raise ValueError("Domain training text overlaps a Bitext partition")
    extra = supplemental[["text", "intent"]].copy()
    extra["group"] = "domain:" + ids
    return pd.concat([training, extra], ignore_index=True)


def train(raw_path, out_dir, model_name=DEFAULT_MODEL, processed_dir=None, log=print, *, calibration_method=None, domain_train=None,
          domain_calibration=None):
    started = time.time()
    raw_path, out_dir = Path(raw_path), Path(out_dir)
    processed_dir = Path(processed_dir) if processed_dir else out_dir.parent / "data" / "processed" / "intent_v1"
    if model_name not in CONFIG_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; available configurations: {CONFIG_NAMES}")

    splits, manifest = build_splits(raw_path, processed_dir)
    training, calibration, validation = (splits[name] for name in ("train", "calibration", "val"))
    log("Splits: " + ", ".join(f"{name}={len(part)}" for name, part in splits.items()))
    supplemental = {}
    if domain_train is not None:
        bitext_rows = len(training)
        domain_hash = sha256_file(domain_train)
        training = add_domain_training(training, splits, domain_train)
        if sha256_file(domain_train) != domain_hash:
            raise ValueError("Domain training file changed while it was read")
        supplemental = {"domain_train_sha256": domain_hash, "domain_training_rows": len(training) - bitext_rows}
    method = calibration_method or ("temperature" if model_name == DEFAULT_MODEL or supplemental or domain_calibration else "sigmoid")
    bundle = fit_calibrated_bundle(model_name, training, calibration, method=method)
    bundle.model_id = f"intent-{model_name}-{method}-{manifest['splits']['train']['sha256'][:12]}"
    if supplemental:
        bundle.model_id += f"-domain-{supplemental['domain_train_sha256'][:12]}"
    if domain_calibration is not None:
        if method != "temperature":
            raise ValueError("Domain calibration requires temperature scaling")
        digest = sha256_file(domain_calibration)
        domain_rows = add_domain_training(training.iloc[:0], {**splits, "training": training}, domain_calibration)
        if sha256_file(domain_calibration) != digest:
            raise ValueError("Domain calibration file changed while it was read")
        fitted, applied = calibrate_on_domain(bundle, domain_rows)
        supplemental.update(
            domain_calibration_sha256=digest, domain_calibration_rows=len(domain_rows),
            domain_temperature_fit=fitted, domain_temperature_applied=applied,
        )
        bundle.model_id += f"-cal-{digest[:12]}"
    bundle.metadata = {
        "dataset_id": DATASET_ID,
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": DATASET_HASH,
        "taxonomy_version": TAXONOMY_VERSION,
        "split_manifest_sha256": sha256_file(processed_dir / "split_manifest.json"),
        "training_rows": len(training),
        "calibration_rows": len(calibration),
        "validation_rows": len(validation),
        "test_rows": len(splits["test"]),
        "model_name": model_name,
        "calibration_method": method,
        "feature_columns": ["text"],
        "target_column": "intent",
        "trained_by": "support_router.train",
        **supplemental,
    }
    metrics = hierarchical_metrics(validation.intent, bundle.predict(validation.text))
    report = {
        "split": "val",
        "split_sha256": manifest["splits"]["val"]["sha256"],
        "metrics": metrics,
        "calibration": calibration_diagnostics(bundle, validation),
    }
    path, metadata = save_bundle(bundle, out_dir, validation_metrics=report)
    summary = {
        "model_id": bundle.model_id,
        "model_name": model_name,
        "calibration_method": method,
        "evaluation_split": report["split"],
        **supplemental,
        "validation_sha256": report["split_sha256"],
        "artifact": str(path),
        "intent_accuracy": metrics["intent"]["accuracy"],
        "intent_macro_f1": metrics["intent"]["macro_f1"],
        "category_accuracy": metrics["category"]["accuracy"],
        "hierarchical_exact_match": metrics["hierarchical_exact_match"],
        "parent_child_consistency": metrics["parent_child_consistency"],
        "seconds": round(time.time() - started, 1),
    }
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    return bundle, metadata, summary


def evaluate_frozen_test(model_dir: Path, processed_dir: Path) -> dict:
    """Score an already exported model on its recorded in-corpus test partition."""
    bundle, metadata = load_bundle(model_dir, trust_local_artifact=True)
    manifest_path = processed_dir / "split_manifest.json"
    if sha256_file(manifest_path) != metadata["provenance"]["split_manifest_sha256"]:
        raise ValueError("Split manifest does not match the exported model")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_path = processed_dir / "test.csv"
    test_hash = sha256_file(test_path)
    if test_hash != manifest["splits"]["test"]["sha256"]:
        raise ValueError("Test split does not match the manifest")
    test = pd.read_csv(test_path, keep_default_na=False)
    return {
        "model_id": bundle.model_id,
        "artifact_sha256": metadata["artifact_sha256"],
        "split": "test",
        "split_sha256": test_hash,
        "metrics": hierarchical_metrics(test.intent, bundle.predict(test.text)),
    }


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Train the Bitext intent classifier")
    parser.add_argument("--raw", default=str(project_root() / DEFAULT_RAW), help="original Bitext CSV")
    parser.add_argument("--out", default=str(models_dir()), help="where to save the intent model and metadata")
    parser.add_argument("--processed", default=None, help="where to write reproducible data splits")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=CONFIG_NAMES)
    parser.add_argument("--calibration", choices=["sigmoid", "temperature"])
    parser.add_argument("--domain-train", type=Path, help="optional TSV of labelled domain training examples")
    parser.add_argument("--domain-calibration", type=Path, help="TSV of disjoint labelled domain calibration examples")
    parser.add_argument("--evaluate-test", action="store_true", help="score a previously exported model on its test split")
    args = parser.parse_args(argv)
    processed = Path(args.processed) if args.processed else Path(args.out).resolve().parent / "data/processed/intent_v1"
    if args.evaluate_test:
        print(json.dumps(evaluate_frozen_test(Path(args.out), processed), ensure_ascii=False, indent=2))
        return
    if not Path(args.raw).is_file():
        parser.error(f"Raw dataset not found: {args.raw}")
    train(args.raw, args.out, model_name=args.model, processed_dir=processed,
          calibration_method=args.calibration, domain_train=args.domain_train,
          domain_calibration=args.domain_calibration)


if __name__ == "__main__":
    main()
