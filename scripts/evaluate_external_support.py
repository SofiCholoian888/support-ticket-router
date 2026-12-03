"""Compare exported models on full support-router responses and simulate review thresholds."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from support_router.artifacts import load_bundle, save_bundle
from support_router.classification import classify_batch, routing_decision
from support_router.evaluation import calibration_diagnostics, wilson_upper
from support_router.models import calibrate_on_domain, fit_calibrated_bundle
from support_router.paths import project_root
from support_router.rules import detect_signals
from support_router.taxonomy import INTENTS, category_for_intent
from support_router.text import preprocess
from support_router.utils import sha256_file

from .evaluate_calibration import load_splits
from .evaluate_domain_intents import multi_diagnostics

BASELINE = "char_bitext"
CANDIDATES = {
    BASELINE: ("linsvc_char_C1", []),
    "minilm_bitext": ("semantic_svc_C1", []),
    "minilm_authored": ("semantic_svc_C1", ["authored"]),
    "char_external": ("linsvc_char_C1", ["authored", "abcd", "while-ai"]),
    "minilm_abcd": ("semantic_svc_C1", ["authored", "abcd"]),
    "minilm_external": ("semantic_svc_C1", ["authored", "abcd", "while-ai"]),
}
TARGET_ERROR, TARGET_OOD = 0.10, 0.10
THRESHOLDS = list(product((0.55, 0.70, 0.85, 0.95), (0.0, 0.20, 0.45, 0.65), (0.0, 0.25, 0.40, 0.55)))


def load_external(directory, bitext, authored):
    roles = ("test", "dev", "calibration", "neurocheckout_transfer", "train")
    occupied = {preprocess(text) for frame in [*bitext.values(), *authored.values()] for text in frame.text}
    groups = set()
    frames = {}
    for role in roles:
        frame = pd.read_csv(directory / f"{role}.tsv", sep="\t", keep_default_na=False)
        normalized = frame.text.map(preprocess)
        labels = set(INTENTS)
        if role in {"dev", "test", "neurocheckout_transfer"}:
            labels.update(("OOD", "AMBIGUOUS"))
        if set(frame.intent) - labels or normalized.eq("").any() or not frame.case_id.is_unique:
            raise ValueError(f"{role}: invalid cases or labels")
        if not normalized.is_unique or not frame.group_id.is_unique or occupied.intersection(normalized) or groups.intersection(frame.group_id):
            raise ValueError(f"{role}: duplicate texts or overlapping conversations")
        occupied.update(normalized)
        groups.update(frame.group_id)
        frames[role] = frame
    return frames


def predictions(model, frame):
    rows = []
    for case, response in zip(frame.itertuples(), classify_batch(frame.text, model, top_k=3), strict=True):
        classification = response.get("classification") or {}
        intent = classification.get("intent") or {}
        top = intent.get("top_k", [])
        predicted = [intent["label"]] if intent else [part["intent"] for part in classification.get("intents", [])]
        rows.append({
            "case_id": case.case_id, "gold": case.intent, "predicted": predicted,
            "top3": [entry["label"] for entry in top],
            "confidence": intent.get("confidence"),
            "margin": top[0]["confidence"] - top[1]["confidence"] if len(top) > 1 else None,
            "similarity": response["similarity"] if "similarity" in response else None,
            "status": response["status"], "signals": detect_signals(case.text),
            "possible_multiple": "POSSIBLE_MULTIPLE_REQUESTS" in response["reason_codes"],
        })
    return rows


def classification_metrics(rows):
    known = [row for row in rows if row["gold"] in INTENTS]
    predicted = [row["predicted"][0] if len(row["predicted"]) == 1 else "" for row in known]
    gold = [row["gold"] for row in known]
    labels = sorted(set(gold))
    correct = sum(a == b for a, b in zip(gold, predicted, strict=True))
    return {
        "n": len(known), "exact": correct,
        "accuracy": correct / len(known),
        "macro_f1": float(f1_score(gold, predicted, labels=labels, average="macro", zero_division=0)),
        "top3": sum(row["gold"] in row["top3"] for row in known),
        "false_splits": sum(len(row["predicted"]) > 1 for row in known),
        "per_intent": {label: {"n": gold.count(label), "exact": sum(
            expect == found == label for expect, found in zip(gold, predicted, strict=True)
        )} for label in labels},
        "label_counts": dict(Counter(row["gold"] for row in rows)),
    }


def policy_for(floors):
    confidence, margin, similarity = floors
    return {"validation_status": "VALIDATED", "minimum_confidence": confidence,
            "minimum_margin": margin, "minimum_similarity": similarity}


def would_accept(row, policy):
    if row["status"] != "MANUAL_REVIEW" or row["possible_multiple"] or row["margin"] is None:
        return False
    return not routing_decision(policy, row["signals"], row["confidence"], row["margin"], row["similarity"])[1]


def policy_metrics(rows, accepted):
    ood = sum(row["gold"] == "OOD" for row in rows)
    false_ood = sum(row["gold"] == "OOD" for row in accepted)
    errors = sum(row["predicted"] != [row["gold"]] for row in accepted)
    return {
        "n": len(rows), "accepted": len(accepted), "coverage": len(accepted) / len(rows),
        "errors": errors, "error_rate": errors / len(accepted) if accepted else None,
        "error_upper_95": wilson_upper(errors, len(accepted)),
        "ood": ood, "ood_accepted": false_ood, "ood_upper_95": wilson_upper(false_ood, ood),
        "ambiguous_accepted": sum(row["gold"] == "AMBIGUOUS" for row in accepted),
    }


def policy_curve(rows, floors):
    return [{"thresholds": list(values), **policy_metrics(
        rows, [row for row in rows if would_accept(row, policy_for(values))]
    )} for values in floors]


def select_policy(curve):
    choices = [point for point in curve if point["accepted"] and point["error_rate"] <= TARGET_ERROR
               and point["ood_accepted"] / point["ood"] <= TARGET_OOD]
    return max(choices, key=lambda x: (x["accepted"], -x["errors"], -x["ood_accepted"]), default=None)


def export_reload(bundle, directory):
    save_bundle(bundle, directory)
    return load_bundle(directory, trust_local_artifact=True)[0]


def run(root, output):
    bitext_path = root / "data/processed/intent_v1"
    bitext, bitext_hashes = load_splits(bitext_path)
    test_file = bitext_path / "test.csv"
    test_hash = sha256_file(test_file)
    manifest = json.loads((bitext_path / "split_manifest.json").read_text())
    if test_hash != manifest["splits"]["test"]["sha256"]:
        raise ValueError("Unexpected Bitext test split hash")
    bitext_hashes["test"] = test_hash
    bitext["test"] = pd.read_csv(bitext_path / "test.csv", keep_default_na=False)
    external_dir, authored_dir = (root / f"data/{name}" for name in ("external_support", "domain_intent"))
    authored = {role: pd.read_csv(authored_dir / f"{role}.tsv", sep="\t", keep_default_na=False)
                for role in ("train", "dev", "test")}
    external = load_external(external_dir, bitext, authored)
    authored_train = authored["train"].assign(source="authored", group_id=lambda f: f.case_id,
                                              original_label=lambda f: f.intent)
    source_blocks = {"authored": authored_train, **dict(tuple(external["train"].groupby("source")))}
    audit = pd.read_csv(external_dir / "text_label_audit.tsv", sep="\t", keep_default_na=False)
    joined = audit.merge(external["test"][["case_id", "intent"]], on="case_id", validate="one_to_one",
                         suffixes=("_text_review", "_mapping"))
    if len(joined) != len(audit):
        raise ValueError("The text label audit contains unknown test IDs")
    training_rows = {}
    reports, candidates, outputs = {}, {}, []
    holdout = external["test"]
    holdout_id = holdout[holdout.intent.isin(INTENTS)].assign(category=lambda f: f.intent.map(category_for_intent))
    transfer = external["neurocheckout_transfer"]
    transfer_id = transfer[transfer.intent.isin(INTENTS)].assign(category=lambda f: f.intent.map(category_for_intent))
    cases = json.loads((authored_dir / "multi.json").read_text())
    with TemporaryDirectory() as temp_dir:
        for name, (architecture, sources) in CANDIDATES.items():
            addon = pd.concat([source_blocks[key] for key in sources], ignore_index=True) if sources else None
            training_rows[name] = addon
            training = bitext["train"]
            if addon is not None:
                training = pd.concat([training, addon.assign(group="supplement:" + addon.case_id)], ignore_index=True)
            bundle = fit_calibrated_bundle(architecture, training, bitext["calibration"], method="temperature")
            bitext_temperature = bundle.model.temperature
            uncalibrated = bundle.model
            fitted_temperature, temperature = calibrate_on_domain(bundle, external["calibration"])
            bundle = export_reload(bundle, Path(temp_dir))
            baseline_model = export_reload(replace(bundle, model=uncalibrated), Path(temp_dir)) if name == BASELINE else None
            candidates[name] = bundle
            dev = predictions(bundle, external["dev"])
            authored_dev = predictions(bundle, authored["dev"])
            reports[name] = {
                "train_rows": len(training), "bitext_temperature": bitext_temperature,
                "domain_temperature": temperature, "unconstrained_domain_temperature": fitted_temperature,
                "abcd_dev": classification_metrics(dev),
                "authored_dev": classification_metrics(authored_dev),
                "bitext_validation_f1": float(f1_score(bitext["val"].intent, bundle.predict(bitext["val"].text), labels=INTENTS, average="macro")),
            }
            if baseline_model is not None:
                candidates["current_bitext_artifact"] = baseline_model
            print(name, reports[name]["abcd_dev"]["macro_f1"], reports[name]["authored_dev"]["macro_f1"], flush=True)
        selected = max(reports, key=lambda name: (reports[name]["abcd_dev"]["macro_f1"] + reports[name]["authored_dev"]["macro_f1"]) / 2)
        for name, bundle in candidates.items():
            abcd_test = predictions(bundle, holdout)
            domain_test = predictions(bundle, authored["test"])
            transfer_test = predictions(bundle, transfer)
            report = reports.setdefault(name, {})
            report["abcd_test"] = classification_metrics(abcd_test)
            report["authored_test"] = classification_metrics(domain_test)
            report["neurocheckout_transfer"] = classification_metrics(transfer_test)
            report["abcd_test_calibration"] = calibration_diagnostics(bundle, holdout_id)
            report["transfer_calibration"] = calibration_diagnostics(bundle, transfer_id)
            if name == selected:
                old = bundle.model
                bundle.model = type(old)(bundle.base_model, report["unconstrained_domain_temperature"])
                report["transfer_calibration_unconstrained"] = calibration_diagnostics(bundle, transfer_id)
                bundle.model = old
            outputs.extend({"model": name, "suite": suite, **row} for suite, rows in (
                ("abcd_test", abcd_test), ("authored_test", domain_test), ("neurocheckout_transfer", transfer_test),
            ) for row in rows)
            if name != selected:
                continue
            report["multi"] = multi_diagnostics(bundle, cases)
            dev_rows = predictions(bundle, external["dev"])
            curve = policy_curve(dev_rows, THRESHOLDS)
            point = select_policy(curve)
            nonempty = [row for row in curve if row["accepted"]]
            diagnostic = min(nonempty, key=lambda row: (
                max(row["error_rate"], row["ood_accepted"] / row["ood"]), -row["accepted"],
            ), default=None) if point is None else None
            report.update(dev_policy_curve=curve, proposed_on_dev=point, diagnostic_on_dev=diagnostic, heldout_policy=None)
            if point or diagnostic:
                floors = (point or diagnostic)["thresholds"]
                bundle.policy = policy_for(floors)
                simulated = predictions(bundle, holdout)
                accepted = [row for row in simulated if row["status"] == "CLASSIFIED"]
                if {row["case_id"] for row in accepted} != {
                    row["case_id"] for row in abcd_test if would_accept(row, bundle.policy)
                }:
                    raise AssertionError("Simulation disagrees with served acceptance")
                report["heldout_policy"] = {
                    "status": "TESTED_CANDIDATE" if point else "DIAGNOSTIC_ONLY",
                    **policy_metrics(simulated, accepted),
                }
                transfer_sim = predictions(bundle, transfer)
                report["transfer_policy"] = policy_metrics(
                    transfer_sim, [row for row in transfer_sim if row["status"] == "CLASSIFIED"],
                )
                bundle.policy = {}
    output.mkdir(parents=True, exist_ok=True)
    if training_rows[selected] is not None:
        training_rows[selected].to_csv(output / "external_candidate_training.tsv", sep="\t", index=False, lineterminator="\n")
    record = {
        "selected_on_dev_mean_macro_f1": selected, "policy_targets": {"error": TARGET_ERROR, "ood": TARGET_OOD},
        "external_hashes": {role: sha256_file(external_dir / f"{role}.tsv") for role in external},
        "text_label_audit": {
            "n": len(joined), "agreements": int(joined.intent_text_review.eq(joined.intent_mapping).sum()),
            "sha256": sha256_file(external_dir / "text_label_audit.tsv"),
        },
        "bitext_hashes": bitext_hashes, "candidates": reports,
    }
    (output / "external_support_results.json").write_text(json.dumps(record, indent=2) + "\n")
    pd.DataFrame(outputs).drop(columns="signals").to_csv(output / "external_support_predictions.csv", index=False, lineterminator="\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=project_root() / "reports")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(project_root(), args.output)


if __name__ == "__main__":
    main()
