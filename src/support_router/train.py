"""Reproducible training for the 27-class Bitext intent classifier."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from .artifacts import save_bundle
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
from .models import CONFIG_NAMES, fit_calibrated_bundle
from .paths import models_dir, project_root
from .taxonomy import DATASET_HASH, DATASET_ID, DATASET_VERSION, TAXONOMY_VERSION
from .utils import sha256_file, write_json


DEFAULT_RAW = "data/raw/20000-Utterances-Training-dataset-for-chatbots-virtual-assistant-Bitext-sample.csv"
SPLIT_ROLES = {
    "train": "model fitting and model selection",
    "calibration": "sigmoid probability calibration only",
    "val": "development diagnostics; no blind-test tuning",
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


def train(raw_path, out_dir, model_name="linsvc_wc_C1", processed_dir=None, log=print):
    started = time.time()
    raw_path, out_dir = Path(raw_path), Path(out_dir)
    processed_dir = Path(processed_dir) if processed_dir else out_dir.parent / "data" / "processed" / "intent_v1"
    if model_name not in CONFIG_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; available configurations: {CONFIG_NAMES}")

    splits, manifest = build_splits(raw_path, processed_dir)
    training, calibration, validation, test = (splits[name] for name in SPLIT_ROLES)
    log("Splits: " + ", ".join(f"{name}={len(part)}" for name, part in splits.items()))
    bundle = fit_calibrated_bundle(model_name, training, calibration)
    bundle.model_id = f"intent-{model_name}-{manifest['splits']['train']['sha256'][:12]}"
    bundle.metadata = {
        "dataset_id": DATASET_ID,
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": DATASET_HASH,
        "taxonomy_version": TAXONOMY_VERSION,
        "split_manifest_sha256": sha256_file(processed_dir / "split_manifest.json"),
        "training_rows": len(training),
        "calibration_rows": len(calibration),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "model_name": model_name,
        "feature_columns": ["text"],
        "target_column": "intent",
        "trained_by": "support_router.train",
    }
    bundle.policy = {}

    y_true = test.intent.tolist()
    y_pred = bundle.predict(test.text.tolist()).tolist()
    test_metrics = hierarchical_metrics(y_true, y_pred)
    calibration_metrics = calibration_diagnostics(bundle, calibration)
    test_report = {
        "test": test_metrics,
        "calibration": {
            "role": "probability calibration fitting split; not independent validation",
            "metrics": calibration_metrics,
        },
        "validation_rows": len(validation),
        "test_role": "final in-corpus evaluation; do not tune thresholds on this split",
    }
    path, metadata = save_bundle(bundle, out_dir, test_metrics=test_report)
    summary = {
        "model_id": bundle.model_id,
        "model_name": model_name,
        "artifact": str(path),
        "intent_accuracy": test_metrics["intent"]["accuracy"],
        "intent_macro_f1": test_metrics["intent"]["macro_f1"],
        "category_accuracy": test_metrics["category"]["accuracy"],
        "hierarchical_exact_match": test_metrics["hierarchical_exact_match"],
        "parent_child_consistency": test_metrics["parent_child_consistency"],
        "seconds": round(time.time() - started, 1),
    }
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    return bundle, metadata, summary


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Train the Bitext intent classifier")
    parser.add_argument("--raw", default=str(project_root() / DEFAULT_RAW), help="original Bitext CSV")
    parser.add_argument("--out", default=str(models_dir()), help="where to save the intent model and metadata")
    parser.add_argument("--processed", default=None, help="where to write reproducible data splits")
    parser.add_argument("--model", default="linsvc_wc_C1", choices=CONFIG_NAMES)
    args = parser.parse_args(argv)
    if not Path(args.raw).is_file():
        parser.error(f"Raw dataset not found: {args.raw}")
    processed = args.processed or str(Path(args.out).resolve().parent / "data" / "processed" / "intent_v1")
    train(args.raw, args.out, model_name=args.model, processed_dir=processed)


if __name__ == "__main__":
    main()
