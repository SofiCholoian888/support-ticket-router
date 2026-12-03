"""One-shot scoring of the frozen public ecommerce challenge set.

The locked CSV is never used to fit a model or select thresholds. This script
fits only on the project's Bitext train/calibration splits, then scores the
ecommerce CSV once and writes metrics plus ID-only predictions.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from support_router.models import fit_calibrated_bundle  # noqa: E402
from support_router.rules import detect_signals  # noqa: E402
from support_router.taxonomy import INTENTS  # noqa: E402

LOCKED_CSV_SHA256 = "ef8565a3a3f3f4f6f595c961d4e480e9781f132784320a64e819b61591a3f45c"
CONFIDENCE_FLOOR = 0.88
SIMILARITY_FLOOR = 0.475
MARGIN_FLOOR = 0.80
CASCADE_CONFIDENCE = 0.90
CASCADE_MARGIN = 0.50


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _margin(probabilities: np.ndarray) -> np.ndarray:
    top = np.partition(probabilities, -2, axis=1)[:, -2:]
    return top.max(axis=1) - top.min(axis=1)


def _bootstrap_rate(numerator: np.ndarray, denominator: np.ndarray, *, seed: int = 42,
                    reps: int = 2000) -> dict:
    n = len(numerator)
    if n == 0:
        return {"low_95": None, "high_95": None, "replicates": reps}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(reps):
        indices = rng.integers(0, n, size=n)
        den = denominator[indices].sum()
        if den:
            values.append(float(numerator[indices].sum() / den))
    if not values:
        return {"low_95": None, "high_95": None, "replicates": reps}
    return {"low_95": float(np.quantile(values, 0.025)),
            "high_95": float(np.quantile(values, 0.975)), "replicates": reps}


def _predict(bundle, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.asarray(bundle.predict_proba(texts), dtype=float)
    model_classes = [str(label) for label in bundle.classes_]
    if set(model_classes) != set(INTENTS) or len(model_classes) != len(INTENTS):
        raise ValueError("Model classes do not match the frozen intent taxonomy")
    # sklearn exposes probability columns in model.classes_ order; all scoring
    # code below uses the repository's taxonomy order.
    probabilities = raw[:, [model_classes.index(label) for label in INTENTS]]
    similarity = np.asarray(bundle.similarity(texts), dtype=float)
    confidence = probabilities.max(axis=1)
    return probabilities, confidence, similarity


def _metrics(name: str, probabilities: np.ndarray, similarity: np.ndarray,
             gold: np.ndarray, manual_review: np.ndarray) -> dict:
    classes = np.asarray(INTENTS)
    predictions = classes[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    margin = _margin(probabilities)
    is_id = np.isin(gold, INTENTS)
    is_ood = gold == "OOD"
    is_ambiguous = gold == "AMBIGUOUS"
    correct_id = is_id & (predictions == gold)
    accepted = (
        (confidence >= CONFIDENCE_FLOOR)
        & (similarity >= SIMILARITY_FLOOR)
        & (margin >= MARGIN_FLOOR)
        & ~manual_review
    )
    accepted_correct = accepted & correct_id
    accepted_in_scope = accepted & is_id
    valid_ood = is_id | is_ood
    result = {
        "candidate": name,
        "rows": int(len(gold)),
        "gold_counts": {
            "in_scope": int(is_id.sum()), "OOD": int(is_ood.sum()),
            "AMBIGUOUS": int(is_ambiguous.sum()),
        },
        "in_scope": {
            "accuracy": float(accuracy_score(gold[is_id], predictions[is_id])) if is_id.any() else None,
            "macro_f1_observed_labels": float(f1_score(gold[is_id], predictions[is_id],
                                                         labels=sorted(set(gold[is_id])),
                                                         average="macro", zero_division=0)) if is_id.any() else None,
            "observed_intent_count": int(len(set(gold[is_id]))),
            "classification_report": classification_report(
                gold[is_id], predictions[is_id], labels=sorted(set(gold[is_id])),
                output_dict=True, zero_division=0,
            ) if is_id.any() else {},
        },
        "ood_signal": {
            "similarity_reject_recall": float(((similarity < SIMILARITY_FLOOR) & is_ood).sum() / is_ood.sum()) if is_ood.any() else None,
            "similarity_reject_rate_in_scope": float(((similarity < SIMILARITY_FLOOR) & is_id).sum() / is_id.sum()) if is_id.any() else None,
            "auroc_1_minus_similarity_id_vs_ood": float(roc_auc_score(is_ood[valid_ood], (1.0 - similarity)[valid_ood])) if is_ood.any() and is_id.any() else None,
            "auroc_1_minus_confidence_id_vs_ood": float(roc_auc_score(is_ood[valid_ood], (1.0 - confidence)[valid_ood])) if is_ood.any() and is_id.any() else None,
            "ood_auto_accept_count": int((accepted & is_ood).sum()),
            "ood_auto_accept_rate": float((accepted & is_ood).sum() / is_ood.sum()) if is_ood.any() else None,
        },
        "frozen_accept_policy": {
            "confidence_floor": CONFIDENCE_FLOOR,
            "training_similarity_floor": SIMILARITY_FLOOR,
            "top_two_margin_floor": MARGIN_FLOOR,
            "input_or_risk_review_flags_force_review": True,
            "accepted_count": int(accepted.sum()),
            "coverage": float(accepted.mean()),
            "correct_accepted_count": int(accepted_correct.sum()),
            "accepted_in_scope_count": int(accepted_in_scope.sum()),
            "in_scope_coverage": float(accepted_in_scope.sum() / is_id.sum()) if is_id.any() else None,
            "accepted_precision_correct_in_scope": float(accepted_correct.sum() / accepted.sum()) if accepted.any() else None,
            "accepted_in_scope_accuracy": float(accepted_correct.sum() / accepted_in_scope.sum()) if accepted_in_scope.any() else None,
            "accepted_ambiguous_count": int((accepted & is_ambiguous).sum()),
            "accepted_ood_count": int((accepted & is_ood).sum()),
            "false_accept_rate_ood": float((accepted & is_ood).sum() / is_ood.sum()) if is_ood.any() else None,
            "risk_ci_bootstrap_95": _bootstrap_rate(accepted & ~accepted_correct, accepted, seed=20261203),
            "precision_ci_bootstrap_95": _bootstrap_rate(accepted_correct, accepted, seed=20261204),
        },
        "counts": {
            "manual_review_flags": int(manual_review.sum()),
            "similarity_below_floor": int((similarity < SIMILARITY_FLOOR).sum()),
            "confidence_below_floor": int((confidence < CONFIDENCE_FLOOR).sum()),
            "margin_below_floor": int((margin < MARGIN_FLOOR).sum()),
        },
    }
    return result


def _prediction_rows(example_ids, gold, char_p, char_sim, review, semantic_p, routed):
    classes = np.asarray(INTENTS)
    hybrid_p = np.where(routed[:, None], semantic_p, char_p)
    char_pred = classes[char_p.argmax(axis=1)]
    hybrid_pred = classes[hybrid_p.argmax(axis=1)]
    char_conf = char_p.max(axis=1)
    hybrid_conf = hybrid_p.max(axis=1)
    char_margin, hybrid_margin = _margin(char_p), _margin(hybrid_p)
    char_accept = ((char_conf >= CONFIDENCE_FLOOR) & (char_sim >= SIMILARITY_FLOOR)
                   & (char_margin >= MARGIN_FLOOR) & ~review)
    hybrid_accept = ((hybrid_conf >= CONFIDENCE_FLOOR) & (char_sim >= SIMILARITY_FLOOR)
                     & (hybrid_margin >= MARGIN_FLOOR) & ~review)
    return pd.DataFrame({
        "example_id": example_ids,
        "gold_intent": gold,
        "char_prediction": char_pred,
        "char_confidence": char_conf,
        "char_margin": char_margin,
        "train_similarity": char_sim,
        "char_auto_accept": char_accept,
        "route_to_semantic": routed,
        "hybrid_prediction": hybrid_pred,
        "hybrid_confidence": hybrid_conf,
        "hybrid_margin": hybrid_margin,
        "hybrid_auto_accept": hybrid_accept,
        "char_correct_in_scope": np.isin(gold, INTENTS) & (char_pred == gold),
        "hybrid_correct_in_scope": np.isin(gold, INTENTS) & (hybrid_pred == gold),
    })


def main() -> None:
    data_dir = ROOT / "data" / "processed" / "intent_v1"
    locked_path = ROOT / "data" / "eval" / "ecommerce_external_locked.csv"
    if _sha256(locked_path) != LOCKED_CSV_SHA256:
        raise SystemExit("Locked ecommerce CSV SHA-256 mismatch; refusing to score")
    locked = pd.read_csv(locked_path, keep_default_na=False)
    train = pd.read_csv(data_dir / "train.csv", keep_default_na=False)
    calibration = pd.read_csv(data_dir / "calibration.csv", keep_default_na=False)
    if len(locked) != 1190 or locked.example_id.nunique() != 1190:
        raise SystemExit("Locked ecommerce benchmark row/group count changed")
    if not set(locked.gold_intent).issubset(set(INTENTS) | {"OOD", "AMBIGUOUS"}):
        raise SystemExit("Locked benchmark contains an unknown gold label")
    texts = locked.prompt.tolist()
    gold = locked.gold_intent.to_numpy(dtype=str)
    review = np.asarray([
        bool((signals := detect_signals(text))["risk_flags"] or signals["input_reasons"])
        for text in texts
    ], dtype=bool)
    out_dir = ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    models = {}
    timing = {}
    for name in ("linsvc_char_C1", "semantic_svc_C1"):
        started = time.perf_counter()
        bundle = fit_calibrated_bundle(name, train, calibration)
        timing[name] = time.perf_counter() - started
        started = time.perf_counter()
        probabilities, confidence, similarity = _predict(bundle, texts)
        timing[f"{name}_external_inference_seconds"] = time.perf_counter() - started
        models[name] = {"bundle": bundle, "probabilities": probabilities,
                        "confidence": confidence, "similarity": similarity}

    char_p = models["linsvc_char_C1"]["probabilities"]
    semantic_p = models["semantic_svc_C1"]["probabilities"]
    char_margin = _margin(char_p)
    routed = ((char_p.max(axis=1) < CASCADE_CONFIDENCE)
              | (char_margin < CASCADE_MARGIN))
    hybrid_p = np.where(routed[:, None], semantic_p, char_p)
    char_sim = models["linsvc_char_C1"]["similarity"]
    metrics = {
        name: _metrics(name, item["probabilities"], item["similarity"], gold, review)
        for name, item in models.items()
    }
    metrics["hybrid_char_semantic"] = _metrics(
        "hybrid_char_semantic", hybrid_p, char_sim, gold, review,
    )
    classes = np.asarray(INTENTS)
    char_pred = classes[char_p.argmax(axis=1)]
    hybrid_pred = classes[hybrid_p.argmax(axis=1)]
    known = np.isin(gold, INTENTS)
    routed_known = routed & known
    metrics["hybrid_char_semantic"]["cascade"] = {
        "char_confidence_route_floor": CASCADE_CONFIDENCE,
        "char_margin_route_floor": CASCADE_MARGIN,
        "routed_count": int(routed.sum()),
        "routed_fraction": float(routed.mean()),
        "in_scope_corrected": int((routed_known & (char_pred != gold) & (hybrid_pred == gold)).sum()),
        "in_scope_regressed": int((routed_known & (char_pred == gold) & (hybrid_pred != gold)).sum()),
        "all_in_scope_accuracy_char": float((char_pred[known] == gold[known]).mean()),
        "all_in_scope_accuracy_hybrid": float((hybrid_pred[known] == gold[known]).mean()),
    }
    prediction_path = out_dir / "ecommerce_external_predictions.csv"
    _prediction_rows(locked.example_id.to_numpy(), gold, char_p, char_sim,
                     review, semantic_p, routed).to_csv(
        prediction_path, index=False, lineterminator="\n",
    )
    payload = {
        "protocol": "docs/ecommerce_external_benchmark_protocol.md",
        "locked_csv_sha256": LOCKED_CSV_SHA256,
        "source_dataset_sha256": "b9a329c55c0224b4796bbbea931d2931da23e797a0c2c0cdd3cf9b3e0d1b8e0e",
        "bitext_split_hashes": {
            name: values["sha256"] for name, values in manifest["splits"].items()
        },
        "evaluation_policy": "one-shot; no threshold tuning or model selection on ecommerce labels",
        "threshold_candidate": {
            "confidence": CONFIDENCE_FLOOR,
            "similarity": SIMILARITY_FLOOR,
            "margin": MARGIN_FLOOR,
        },
        "cascade_candidate": {
            "route_when_char_confidence_below": CASCADE_CONFIDENCE,
            "or_char_margin_below": CASCADE_MARGIN,
            "fallback": "semantic_svc_C1",
        },
        "fit_and_inference_seconds": timing,
        "models": metrics,
        "prediction_csv": prediction_path.name,
        "prediction_csv_sha256": _sha256(prediction_path),
    }
    report_path = out_dir / "ecommerce_external_eval.json"
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "predictions": str(prediction_path),
                      "metrics": {k: {"in_scope_accuracy": v["in_scope"]["accuracy"],
                                      "in_scope_macro_f1": v["in_scope"]["macro_f1_observed_labels"],
                                      "auto_accept_coverage": v["frozen_accept_policy"]["coverage"],
                                      "false_accept_rate_ood": v["frozen_accept_policy"]["false_accept_rate_ood"]}
                                  for k, v in metrics.items()}},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
