"""Measure learning, decomposition, and review policies on authored ecommerce cases."""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from support_router.classification import classify_text_multi, split_request_clauses
from support_router.evaluation import wilson_upper
from support_router.models import TemperatureProbabilityModel, fit_model, fit_temperature
from support_router.paths import project_root
from support_router.robustness_metrics import intent_set_metrics
from support_router.rules import detect_signals
from support_router.semantic_encoder import encode
from support_router.taxonomy import INTENTS
from support_router.text import preprocess, preprocess_batch
from support_router.train import add_domain_training
from support_router.utils import sha256_file

from .evaluate_calibration import load_splits

FOCUS_INTENTS = (
    "payment_issue", "check_payment_methods", "track_refund", "get_refund", "track_order", "delivery_period",
)
CANDIDATES = ("linsvc_char_C1", "semantic_svc_C1")
BASELINE = "linsvc_char_C1/bitext"
TARGET_ERROR = 0.10
TARGET_OOD = 0.10
SCORE_NAMES = ("confidence", "margin", "lexical", "semantic")
POLICIES = (("confidence",), ("confidence", "margin"), ("confidence", "lexical"), ("confidence", "semantic"))
FLOORS = {
    "confidence": (0.0, 0.50, 0.70, 0.85, 0.95, 0.99),
    "margin": (0.0, 0.15, 0.35, 0.55, 0.75),
    "lexical": (0.0, 0.20, 0.35, 0.50, 0.65, 0.80),
    "semantic": (0.0, 0.30, 0.45, 0.60, 0.75, 0.90),
}


def read_cases(directory: Path, bitext: dict):
    paths = {role: directory / f"{role}.tsv" for role in ("train", "dev", "test")}
    frames = {role: pd.read_csv(path, sep="\t", keep_default_na=False) for role, path in paths.items()}
    texts = set().union(*(set(frame.text.map(preprocess)) for frame in bitext.values()))
    case_ids = set()
    for role, frame in frames.items():
        labels = set(FOCUS_INTENTS) if role == "train" else {*FOCUS_INTENTS, "OOD", "AMBIGUOUS"}
        normalized = frame.text.map(preprocess)
        if set(frame.intent) != labels or frame.case_id.eq("").any() or normalized.eq("").any():
            raise ValueError(f"{role}: expected non-empty cases with every declared label")
        if frame.case_id.duplicated().any() or normalized.duplicated().any():
            raise ValueError(f"{role}: duplicate case IDs or texts")
        if texts.intersection(normalized) or case_ids.intersection(frame.case_id):
            raise ValueError(f"{role}: overlap with Bitext or another domain split")
        texts.update(normalized)
        case_ids.update(frame.case_id)
    return frames, {role: sha256_file(path) for role, path in paths.items()}


def model_scores(probability_model, texts):
    probabilities = probability_model.predict_proba(texts)
    order = np.argsort(-probabilities, axis=1)
    confidence, runner_up = np.take_along_axis(probabilities, order[:, :2], axis=1).T
    return probability_model.classes_[order[:, :3]], confidence, confidence - runner_up


def focus_metrics(frame, top_three):
    known = frame.intent.isin(FOCUS_INTENTS).to_numpy()
    truth = frame.intent.to_numpy()[known]
    ranked = top_three[known]
    predicted = ranked[:, 0]
    return {
        "n": int(len(truth)),
        "macro_f1": float(f1_score(truth, predicted, labels=FOCUS_INTENTS, average="macro", zero_division=0)),
        "accuracy": float(np.mean(truth == predicted)),
        "top3_accuracy": float(np.mean(np.any(ranked == truth[:, None], axis=1))),
        "recall": {
            name: {"n": int((truth == name).sum()), "correct": int(((truth == name) & (predicted == name)).sum())}
            for name in FOCUS_INTENTS
        },
    }


def policy_metrics(frame, predicted, accepted):
    truth = frame.intent.to_numpy()
    known = frame.intent.isin(FOCUS_INTENTS).to_numpy()
    correct = known & (truth == predicted)
    ood = truth == "OOD"
    ambiguous = truth == "AMBIGUOUS"
    n = int(accepted.sum())
    errors = int((accepted & ~correct).sum())
    ood_accepted = int((accepted & ood).sum())
    return {
        "n": len(frame),
        "accepted": n,
        "coverage": float(accepted.mean()),
        "errors": errors,
        "error_rate": errors / n if n else None,
        "error_wilson_95_upper": wilson_upper(errors, n),
        "ood_accepted": ood_accepted,
        "ood_n": int(ood.sum()),
        "ood_false_accept_rate": ood_accepted / int(ood.sum()),
        "ood_wilson_95_upper": wilson_upper(ood_accepted, int(ood.sum())),
        "ambiguous_accepted": int((accepted & ambiguous).sum()),
        "ambiguous_n": int(ambiguous.sum()),
    }


def accepted_mask(scores, thresholds):
    mask = ~scores["force_review"]
    for signal, minimum in thresholds.items():
        mask &= scores[signal] >= minimum
    return mask


def select_policies(frame, predictions, scores):
    results = {}
    for signals in POLICIES:
        best = None
        for floors in product(*(FLOORS[name] for name in signals)):
            thresholds = dict(zip(signals, floors, strict=True))
            m = policy_metrics(frame, predictions, accepted_mask(scores, thresholds))
            if not m["accepted"] or m["error_rate"] > TARGET_ERROR or m["ood_false_accept_rate"] > TARGET_OOD:
                continue
            key = (m["accepted"], -m["errors"], -m["ood_accepted"], floors)
            if best is None or key > best[0]:
                best = (key, thresholds, m)
        name = "+".join(signals)
        results[name] = {"thresholds": best[1], "dev": best[2]} if best else {"thresholds": None, "dev": None}
    return results


def novelty_scores(frame, vectorizer, lexical_train, semantic_train):
    texts = frame.text.tolist()
    semantic = encode(preprocess_batch(texts))
    lexical = vectorizer.transform(texts)
    flags = [detect_signals(text) for text in texts]
    return {
        "lexical": (lexical @ lexical_train.T).max(axis=1).toarray().ravel(),
        "semantic": np.max(semantic @ semantic_train.T, axis=1),
        "force_review": np.asarray([bool(flag["input_reasons"] or flag["risk_flags"]) for flag in flags]),
    }


def multi_diagnostics(model, cases):
    expected, automatic, reference, rows = [], [], [], []
    def boundary(clause):
        return preprocess(clause).strip(" .?!,;:")

    for case in cases:
        result = classify_text_multi(case["text"], model)
        classification = result.get("classification") or {}
        if "intents" in classification:
            predicted = {item["intent"] for item in classification["intents"]}
        else:
            predicted = {classification["intent"]["label"]} if classification else set()
        clauses = split_request_clauses(case["text"])
        ranked, _, _ = model_scores(model, case["clauses"])
        oracle = set(ranked[:, 0])
        expected.append(set(case["intents"]))
        automatic.append(predicted)
        reference.append(oracle)
        rows.append({
            **case,
            "automatic_fragments": clauses,
            "boundary_exact": list(map(boundary, clauses)) == list(map(boundary, case["clauses"])),
            "automatic_intents": sorted(predicted),
            "reference_fragment_intents": sorted(oracle),
        })
    return {
        "boundary_exact": sum(row["boundary_exact"] for row in rows),
        "single_request_over_split": sum(len(row["intents"]) == 1 and len(row["automatic_fragments"]) > 1 for row in rows),
        "automatic": intent_set_metrics(expected, automatic),
        "reference": intent_set_metrics(expected, reference),
        "cases": rows,
    }


def run(processed: Path, data: Path, out: Path) -> dict:
    bitext, bitext_hashes = load_splits(processed)
    domain, domain_hashes = read_cases(data, bitext)
    multi_path = data / "multi.json"
    multi_cases = json.loads(multi_path.read_text(encoding="utf-8"))
    training, calibration, validation = (bitext[role] for role in ("train", "calibration", "val"))
    augmented = add_domain_training(training, bitext, data / "train.tsv")
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=preprocess, lowercase=False)
    lexical_train = vectorizer.fit_transform(training.text)
    semantic_train = encode(preprocess_batch(training.text))
    dev_signals = novelty_scores(domain["dev"], vectorizer, lexical_train, semantic_train)
    models, results = {}, {}
    for name in CANDIDATES:
        for train_name, train_frame in (("bitext", training), ("augmented", augmented)):
            key = f"{name}/{train_name}"
            base = fit_model(name, train_frame)
            temp = fit_temperature(base.decision_function(calibration.text), calibration.intent, base.classes_)
            model = TemperatureProbabilityModel(base, temp)
            dev_top, confidence, margin = model_scores(model, domain["dev"].text)
            policies = select_policies(domain["dev"], dev_top[:, 0], {**dev_signals, "confidence": confidence, "margin": margin})
            val_top, _, _ = model_scores(model, validation.text)
            models[key] = model
            results[key] = {
                "temperature": temp,
                "train_rows": len(train_frame),
                "dev": focus_metrics(domain["dev"], dev_top),
                "bitext_validation_macro_f1": float(f1_score(validation.intent, val_top[:, 0], labels=INTENTS,
                                                             average="macro", zero_division=0)),
                "policies": policies,
            }
            print(f"{key} dev macro-F1={results[key]['dev']['macro_f1']:.3f}", flush=True)

    selected = max(results, key=lambda key: results[key]["dev"]["macro_f1"])
    test_signals = novelty_scores(domain["test"], vectorizer, lexical_train, semantic_train)
    rows = []
    for key, model in models.items():
        top, confidence, margin = model_scores(model, domain["test"].text)
        scores = {**test_signals, "confidence": confidence, "margin": margin}
        results[key]["test"] = focus_metrics(domain["test"], top)
        for policy in results[key]["policies"].values():
            floors = policy["thresholds"]
            policy["test"] = policy_metrics(domain["test"], top[:, 0], accepted_mask(scores, floors)) if floors else None

        # A fixed, comparable acceptance point for diagnostics when no policy meets the dev targets.
        results[key]["confidence_at_0_85"] = policy_metrics(
            domain["test"], top[:, 0], accepted_mask(scores, {"confidence": 0.85}),
        )
        rows.append(domain["test"][["case_id", "intent"]].assign(
            model=key, predicted=top[:, 0], top_3=[" ".join(labels) for labels in top],
            **{name: scores[name] for name in (*SCORE_NAMES, "force_review")},
        ))
    report = {
        "bitext_hashes": bitext_hashes,
        "domain_hashes": {**domain_hashes, "multi": sha256_file(multi_path)},
        "source": "synthetic cases authored and labelled by a single assistant in one session",
        "counts": {role: frame.intent.value_counts().to_dict() for role, frame in domain.items()},
        "selected_on_dev_macro_f1": selected,
        "policy_targets": {"accepted_error_rate": TARGET_ERROR, "ood_false_accept_rate": TARGET_OOD},
        "models": results,
        "multi": {key: multi_diagnostics(models[key], multi_cases) for key in dict.fromkeys((BASELINE, selected))},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "domain_intent_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.concat(rows, ignore_index=True).to_csv(out / "domain_intent_predictions.csv", index=False, lineterminator="\n")
    return report


def main():
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=root / "data/processed/intent_v1")
    parser.add_argument("--data", type=Path, default=root / "data/domain_intent")
    parser.add_argument("--output", type=Path, default=root / "reports")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.processed, args.data, args.output)


if __name__ == "__main__":
    main()
