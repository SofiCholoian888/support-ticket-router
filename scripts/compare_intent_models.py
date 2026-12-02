"""Compare intent models on the fixed validation split without reading blind test labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from support_router.bootstrap import paired_group_bootstrap
from support_router.evaluation import hierarchical_metrics
from support_router.models import fit_model
from support_router.paths import encoder_dir, project_root
from support_router.semantic_encoder import encode_uncached
from support_router.taxonomy import DATASET_HASH, INTENT_TO_CATEGORY, INTENTS
from support_router.text import preprocess_batch
from support_router.train import DEFAULT_RAW
from support_router.utils import sha256_file

FIELDS = [
    "model_name", "architecture", "representation", "training_data", "split_strategy",
    "intent_accuracy", "intent_macro_f1", "intent_weighted_f1", "category_accuracy",
    "category_macro_f1", "hierarchical_exact_match", "parent_child_consistency",
    "natural_accuracy", "natural_macro_f1", "no_keywords_accuracy", "no_keywords_macro_f1",
    "training_time", "inference_latency", "inference_latency_p95_ms", "memory_usage",
    "model_size", "experiment_id", "evaluation_status", "notes",
]


def _text_pipeline(classifier):
    return Pipeline([
        ("preprocess", FunctionTransformer(preprocess_batch, validate=False)),
        ("features", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                                     lowercase=False, sublinear_tf=True)),
        ("classifier", classifier),
    ])


def _category_first(train: pd.DataFrame) -> dict:
    category_model = _text_pipeline(LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=42,
    ))
    category_model.fit(train.text.tolist(), train.category.tolist())

    child_models: dict[str, object] = {}
    for category in sorted(set(train.category)):
        subset = train[train.category == category]
        children = sorted(set(subset.intent))
        if len(children) == 1:
            child_models[category] = children[0]
            continue
        child_model = _text_pipeline(LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42,
        ))
        child_model.fit(subset.text.tolist(), subset.intent.tolist())
        child_models[category] = child_model

    return {"category": category_model, "children": child_models}


def _joint_model(train: pd.DataFrame):
    head = MultiOutputClassifier(LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=42,
    ))
    model = _text_pipeline(head)
    targets = np.column_stack((train.intent.to_numpy(), train.category.to_numpy()))
    model.fit(train.text.tolist(), targets)
    return model


def _joint_predict(model, texts: list[str]) -> list[str]:
    head = model.named_steps["classifier"]
    intent_probabilities, category_probabilities = model.predict_proba(texts)
    intent_classes = [str(value) for value in head.estimators_[0].classes_]
    category_classes = [str(value) for value in head.estimators_[1].classes_]
    intent_index = {name: index for index, name in enumerate(intent_classes)}
    category_index = {name: index for index, name in enumerate(category_classes)}
    scores = np.empty((len(texts), len(INTENTS)), dtype=float)
    for index, intent in enumerate(INTENTS):
        category = INTENT_TO_CATEGORY[intent]
        scores[:, index] = (
            intent_probabilities[:, intent_index[intent]]
            * category_probabilities[:, category_index[category]]
        )
    totals = scores.sum(axis=1, keepdims=True)
    scores = np.divide(scores, totals, out=np.zeros_like(scores), where=totals > 0)
    return [INTENTS[index] for index in scores.argmax(axis=1)]


def _latency_ms(predict_one, texts: list[str], sample_size: int = 200) -> tuple[float, float]:
    sample = texts[:sample_size]
    for text in sample[:3]:
        predict_one(text)
    elapsed = []
    for text in sample:
        started = time.perf_counter()
        predict_one(text)
        elapsed.append((time.perf_counter() - started) * 1000)
    return float(np.median(elapsed)), float(np.percentile(elapsed, 95))


def _serialized_size_bytes(model, *, include_encoder: bool = False) -> int | None:
    try:
        with tempfile.TemporaryDirectory() as directory:
            paths = dump(model, Path(directory) / "candidate.joblib", compress=0)
            size = sum(Path(path).stat().st_size for path in paths)
    except (TypeError, ValueError, OSError):
        return None
    if include_encoder:
        assets = [
            encoder_dir() / "encoder_manifest.json",
            encoder_dir() / "model.onnx",
            encoder_dir() / "tokenizer.json",
        ]
        if any(not path.is_file() for path in assets):
            return None
        size += sum(path.stat().st_size for path in assets)
    return size


def _semantic_predict_uncached(model, text: str) -> str:
    """Time the real MiniLM encoder path without cached sentence vectors."""
    prepared = model.named_steps["preprocess"].transform([text])
    embeddings = encode_uncached(prepared, directory=encoder_dir())
    return str(model.named_steps["clf"].predict(embeddings)[0])


def _result_row(*, name: str, architecture: str, representation: str, train: pd.DataFrame,
                validation: pd.DataFrame, predictions: list[str] | None, training_seconds: float | None,
                latency: tuple[float, float] | None, model_size: int | None, manifest: dict,
                status: str = "completed_validation", notes: str = "") -> dict:
    row = {field: "" for field in FIELDS}
    row["_per_intent"] = []
    row.update({
        "model_name": name,
        "architecture": architecture,
        "representation": representation,
        "training_data": f"Bitext {DATASET_HASH}; train rows={len(train)}; train split sha256={manifest['splits']['train']['sha256']}",
        "split_strategy": f"{manifest['grouping']['method']}; views={json.dumps(manifest['grouping']['views'], sort_keys=True)}",
        "experiment_id": hashlib.sha256(
            f"{name}|{manifest['splits']['train']['sha256']}|{manifest['splits']['val']['sha256']}".encode()
        ).hexdigest()[:16],
        "evaluation_status": status,
        "notes": notes,
        # No intent-labeled independent natural/no-keywords benchmark currently exists.
        "natural_accuracy": "",
        "natural_macro_f1": "",
        "no_keywords_accuracy": "",
        "no_keywords_macro_f1": "",
        # RSS is process-global in the shared runner and cannot be attributed per model.
        "memory_usage": "",
    })
    if predictions is not None:
        metrics = hierarchical_metrics(validation.intent.tolist(), predictions)
        per_intent = metrics["intent"]["per_intent"]
        row.update({
            "intent_accuracy": metrics["intent"]["accuracy"],
            "intent_macro_f1": metrics["intent"]["macro_f1"],
            "intent_weighted_f1": metrics["intent"]["weighted_f1"],
            "category_accuracy": metrics["category"]["accuracy"],
            "category_macro_f1": metrics["category"]["macro_f1"],
            "hierarchical_exact_match": metrics["hierarchical_exact_match"],
            "parent_child_consistency": metrics["parent_child_consistency"],
        })
        row["_per_intent"] = [
            {
                "model_name": name,
                "intent": intent,
                "precision": per_intent[intent]["precision"],
                "recall": per_intent[intent]["recall"],
                "f1": per_intent[intent]["f1-score"],
                "support": int(per_intent[intent]["support"]),
                "evaluation_status": status,
            }
            for intent in INTENTS
        ]
        row["_truth"] = validation.intent.tolist()
        row["_predictions"] = list(predictions)
        row["_groups"] = validation.group.tolist()
    if training_seconds is not None:
        row["training_time"] = round(training_seconds, 3)
    if latency is not None:
        row["inference_latency"] = round(latency[0], 4)
        row["inference_latency_p95_ms"] = round(latency[1], 4)
    if model_size is not None:
        row["model_size"] = model_size
    return row


def load_fixed_splits(processed: Path, raw: Path):
    manifest_path = processed / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing fixed split manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("raw_sha256") != DATASET_HASH or manifest.get("raw_sha256") != sha256_file(raw):
        raise ValueError("Split manifest does not match the original raw CSV")
    parts = {}
    # Only train and validation rows are opened. Calibration and blind test labels are not read.
    for name in ("train", "val"):
        path = processed / f"{name}.csv"
        if sha256_file(path) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"{name} split hash does not match its manifest")
        parts[name] = pd.read_csv(path, keep_default_na=False)
    if set(parts["train"].group) & set(parts["val"].group):
        raise ValueError("Training and validation groups overlap")
    if set(parts["train"].intent) != set(INTENTS) or set(parts["val"].intent) != set(INTENTS):
        raise ValueError("Training and validation splits must each include all original intents")
    return parts["train"], parts["val"], manifest


def compare(train: pd.DataFrame, validation: pd.DataFrame, manifest: dict) -> list[dict]:
    rows = []
    x_val = validation.text.tolist()
    y_train = train.intent.to_numpy()

    dummy = DummyClassifier(strategy="stratified", random_state=42)
    started = time.perf_counter()
    dummy.fit(np.zeros((len(train), 1)), y_train)
    elapsed = time.perf_counter() - started
    dummy_predict = lambda text: str(dummy.predict(np.zeros((1, 1)))[0])
    dummy_predictions = [str(value) for value in dummy.predict(np.zeros((len(validation), 1)))]
    rows.append(_result_row(name="DummyClassifier (stratified)", architecture="direct_intent",
                            representation="prior-sampled labels", train=train, validation=validation,
                            predictions=dummy_predictions, training_seconds=elapsed,
                            latency=_latency_ms(dummy_predict, x_val), model_size=_serialized_size_bytes(dummy),
                            manifest=manifest, notes="Randomized prior baseline; fixed seed 42."))

    majority = DummyClassifier(strategy="most_frequent")
    started = time.perf_counter()
    majority.fit(np.zeros((len(train), 1)), y_train)
    elapsed = time.perf_counter() - started
    majority_predict = lambda text: str(majority.predict(np.zeros((1, 1)))[0])
    majority_predictions = [str(value) for value in majority.predict(np.zeros((len(validation), 1)))]
    rows.append(_result_row(name="MajorityClassifier", architecture="direct_intent",
                            representation="constant majority label", train=train, validation=validation,
                            predictions=majority_predictions, training_seconds=elapsed,
                            latency=_latency_ms(majority_predict, x_val), model_size=_serialized_size_bytes(majority),
                            manifest=manifest, notes="Most frequent training intent."))

    direct_candidates = [
        ("lr_word (baseline)", "TF-IDF word 1-2 grams + balanced LogisticRegression"),
        ("linsvc_w_C0.5", "TF-IDF word 1-2 grams + balanced LinearSVC, C=0.5"),
        ("linsvc_w_C1", "TF-IDF word 1-2 grams + balanced LinearSVC"),
        ("linsvc_w_C3", "TF-IDF word 1-2 grams + balanced LinearSVC, C=3"),
        ("linsvc_char_C1", "TF-IDF char_wb 3-5 grams + balanced LinearSVC"),
        ("linsvc_wc_C1", "TF-IDF word 1-2 + char_wb 3-5 grams + balanced LinearSVC"),
        ("sgd_w_a1e-4", "TF-IDF word 1-2 grams + balanced SGD modified_huber, alpha=1e-4"),
    ]
    for name, representation in direct_candidates:
        started = time.perf_counter()
        model = fit_model(name, train)
        elapsed = time.perf_counter() - started
        predictions = [str(value) for value in model.predict(x_val)]
        latency = _latency_ms(lambda text, model=model: model.predict([text])[0], x_val)
        rows.append(_result_row(name=name, architecture="direct_intent", representation=representation,
                                train=train, validation=validation, predictions=predictions,
                                training_seconds=elapsed, latency=latency,
                                model_size=_serialized_size_bytes(model), manifest=manifest))

    started = time.perf_counter()
    model = fit_model("nb_word", train)
    elapsed = time.perf_counter() - started
    predictions = [str(value) for value in model.predict(x_val)]
    latency = _latency_ms(lambda text: model.predict([text])[0], x_val)
    rows.append(_result_row(name="MultinomialNB_word", architecture="direct_intent",
                            representation="TF-IDF word 1-2 grams + MultinomialNB",
                            train=train, validation=validation, predictions=predictions,
                            training_seconds=elapsed, latency=latency,
                            model_size=_serialized_size_bytes(model), manifest=manifest))

    started = time.perf_counter()
    category_bundle = _category_first(train)
    elapsed = time.perf_counter() - started
    category_predictions = _category_first_predict(category_bundle, x_val)
    category_predict = lambda text: _category_first_predict(category_bundle, [text])[0]
    rows.append(_result_row(name="TF-IDF category-first conditional LR", architecture="category_first_conditional",
                            representation="word TF-IDF category head + per-category intent LR",
                            train=train, validation=validation, predictions=category_predictions,
                            training_seconds=elapsed, latency=_latency_ms(category_predict, x_val),
                            model_size=_serialized_size_bytes(category_bundle), manifest=manifest,
                            notes="Stage-1 category errors constrain the conditional intent candidates."))

    started = time.perf_counter()
    joint = _joint_model(train)
    elapsed = time.perf_counter() - started
    joint_predictions = _joint_predict(joint, x_val)
    latency = _latency_ms(lambda text: _joint_predict(joint, [text])[0], x_val)
    rows.append(_result_row(name="TF-IDF shared-feature two-head LR", architecture="joint_hierarchical_two_head",
                            representation="shared word TF-IDF; independent intent/category LR heads; product reconciliation",
                            train=train, validation=validation, predictions=joint_predictions,
                            training_seconds=elapsed, latency=latency,
                            model_size=_serialized_size_bytes(joint), manifest=manifest,
                            notes="A lexical two-head baseline, not a neural multi-task or hierarchical-loss model."))

    encoder = encoder_dir()
    if not (encoder / "model.onnx").is_file() or not (encoder / "tokenizer.json").is_file():
        for name in ("semantic_lr_C1", "semantic_svc_C1"):
            rows.append(_result_row(name=name, architecture="direct_intent", representation="pinned MiniLM embeddings",
                                    train=train, validation=validation, predictions=None, training_seconds=None,
                                    latency=None, model_size=None, manifest=manifest, status="not_run",
                                    notes="Pinned encoder weights are not present in this checkout; no download or score was attempted."))
    else:
        for name, description in (("semantic_lr_C1", "MiniLM embeddings + balanced LogisticRegression"),
                                  ("semantic_svc_C1", "MiniLM embeddings + balanced LinearSVC")):
            started = time.perf_counter()
            model = fit_model(name, train)
            elapsed = time.perf_counter() - started
            predictions = [str(value) for value in model.predict(x_val)]
            latency = _latency_ms(
                lambda text, model=model: _semantic_predict_uncached(model, text), x_val
            )
            rows.append(_result_row(name=name, architecture="direct_intent", representation=description,
                                    train=train, validation=validation, predictions=predictions,
                                    training_seconds=elapsed, latency=latency,
                                    model_size=_serialized_size_bytes(model, include_encoder=True),
                                    manifest=manifest,
                                    notes="MiniLM latency uses uncached single-text encoding; size includes the pinned runtime manifest and assets."))
    return rows


def _category_first_predict(bundle: dict, values: list[str]) -> list[str]:
    selected_categories = bundle["category"].predict(values)
    result = np.empty(len(values), dtype=object)
    for category in np.unique(selected_categories):
        positions = np.flatnonzero(selected_categories == category)
        child_model = bundle["children"][str(category)]
        if isinstance(child_model, str):
            result[positions] = child_model
        else:
            result[positions] = child_model.predict([values[i] for i in positions])
    return result.tolist()


def write_csv(path: Path, rows: list[dict], print_csv: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    per_intent_rows = [item for row in rows for item in row.pop("_per_intent", [])]
    predictions = {}
    truth = []
    groups = []
    for row in rows:
        if "_predictions" in row:
            predictions[row["model_name"]] = row.pop("_predictions")
            truth = row.pop("_truth")
            groups = row.pop("_groups")

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    per_intent_path = path.with_name("intent_per_class_validation.csv")
    with per_intent_path.open("w", encoding="utf-8", newline="") as stream:
        fields = ["model_name", "intent", "precision", "recall", "f1", "support", "evaluation_status"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_intent_rows)

    reference_model = "linsvc_char_C1" if "linsvc_char_C1" in predictions else next(iter(predictions))
    bootstrap_rows = paired_group_bootstrap(
        truth,
        predictions,
        groups,
        INTENTS,
        reference_model=reference_model,
        replicates=1000,
        seed=42,
    )
    bootstrap_path = path.with_name("intent_bootstrap_validation.csv")
    with bootstrap_path.open("w", encoding="utf-8", newline="") as stream:
        fields = list(bootstrap_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(bootstrap_rows)

    selected_metrics = hierarchical_metrics(truth, predictions[reference_model])["intent"]
    confusion_path = path.with_name("intent_confusion_matrix.csv")
    with confusion_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["true_intent", *INTENTS])
        for intent, values in zip(INTENTS, selected_metrics["confusion_matrix"], strict=True):
            writer.writerow([intent, *values])
    if print_csv:
        print(path.read_text(encoding="utf-8"))
        print(f"\n===== REPORT {per_intent_path} =====\n{per_intent_path.read_text(encoding='utf-8')}")
        print(f"WROTE {bootstrap_path} and {confusion_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=project_root() / DEFAULT_RAW)
    parser.add_argument("--processed", type=Path, default=project_root() / "data/processed/intent_v1")
    parser.add_argument("--output", type=Path, default=project_root() / "reports/intent_model_comparison.csv")
    parser.add_argument("--print-csv", action="store_true")
    args = parser.parse_args(argv)
    train, validation, manifest = load_fixed_splits(args.processed, args.raw)
    with threadpool_limits(limits=1):
        rows = compare(train, validation, manifest)
    write_csv(args.output, rows, print_csv=args.print_csv)
    print(f"WROTE {args.output}; validation rows={len(validation)}; candidates={len(rows)}; blind test was not read")


if __name__ == "__main__":
    main()
