"""Refit the MiniLM head on retail examples, select on dev, and compare the exported models."""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion
from threadpoolctl import threadpool_limits

from support_router.artifacts import load_bundle, save_bundle
from support_router.bge_encoder import REVISION, BgeSentenceEncoder
from support_router.evaluation import calibration_diagnostics, hierarchical_metrics
from support_router.intake_filter import FORWARD, load_intake_filter
from support_router.models import TemperatureProbabilityModel, calibrate_on_domain, fit_temperature
from support_router.paths import project_root
from support_router.taxonomy import INTENTS
from support_router.text import preprocess
from support_router.utils import sha256_file

from .evaluate_calibration import load_splits
from .evaluate_domain_intents import multi_diagnostics
from .evaluate_ecommerce_external import LOCKED_CSV_SHA256
from .evaluate_external_support import classification_metrics, load_external, predictions

PARENT_SHA = "d1c9b09f4ce1d35fe0808ec49e12c1cad54dbd76d1c031e5c9d57d6675add99e"


def run(parent, output, report_path):
    root = project_root()
    if parent.resolve() == output.resolve():
        raise ValueError("Choose a separate output directory for the candidate")
    old, meta = load_bundle(parent, trust_local_artifact=True)
    if meta["artifact_sha256"] != PARENT_SHA:
        raise ValueError("Expected the frozen pre-refinement pilot")
    current, _ = load_bundle(parent, trust_local_artifact=True)
    processed = root / "data/processed/intent_v1"
    bitext, _ = load_splits(processed)
    manifest = json.loads((processed / "split_manifest.json").read_text())
    if sha256_file(processed / "test.csv") != manifest["splits"]["test"]["sha256"]:
        raise ValueError("Unexpected Bitext test partition")
    bitext["test"] = pd.read_csv(processed / "test.csv", keep_default_na=False)
    domain = root / "data/domain_intent"
    authored = {role: pd.read_csv(domain / f"{role}.tsv", sep="\t") for role in ("train", "dev", "test")}
    external = load_external(root / "data/external_support", bitext, authored)
    locked_file = root / "data/eval/ecommerce_external_locked.csv"
    if sha256_file(locked_file) != LOCKED_CSV_SHA256:
        raise ValueError("Unexpected ecommerce challenge file")
    locked = pd.read_csv(locked_file).rename(columns={"prompt": "text", "gold_intent": "intent", "example_id": "case_id"})

    clinc_file = root / "data/eval/clinc_retail_transfer.tsv"
    clinc = pd.read_csv(clinc_file, sep="\t")
    retail_file = domain / "retail_train.tsv"
    retail = pd.read_csv(retail_file, sep="\t")
    normalized = retail.text.map(preprocess)
    if not normalized.is_unique or not retail.case_id.is_unique or set(retail.intent) != set(INTENTS):
        raise ValueError("Expected distinct retail examples covering the taxonomy")
    for frame in [*bitext.values(), *authored.values(), *external.values(), locked, clinc]:
        if set(normalized) & set(frame.text.map(preprocess)):
            raise ValueError("Retail text overlaps with an existing partition")

    train_texts = [*current.reference_texts, *retail.text]
    labels = [*current.reference_intents, *retail.intent]
    old_n = len(current.reference_texts)
    domain_start = old_n - current.metadata["domain_training_rows"]
    if current.reference_texts[:domain_start] != list(bitext["train"].text):
        raise ValueError("Unexpected training reference order")

    dev_frames = {"authored": authored["dev"], "abcd": external["dev"], "bitext": bitext["val"]}
    dev = {key: frame[frame.intent.isin(INTENTS)] for key, frame in dev_frames.items()}
    mini = current.base_model.named_steps["features"]
    bge = BgeSentenceEncoder().fit([])
    encoders = {"minilm": mini, "bge": bge}
    encoded = {}
    for name, encoder in encoders.items():
        texts = retail.text if name == "minilm" else train_texts
        train = encoder.transform([preprocess(t) for t in texts])
        if name == "minilm":
            train = np.vstack([current.reference_matrix, train])
        encoded[name] = {"train": train, **{k: encoder.transform(frame.text.map(preprocess)) for k, frame in dev.items()}}
    # Unit-normalized blocks give the two encoders equal weight in the joint feature space.
    scale = np.float32(1 / np.sqrt(2))
    joint = FeatureUnion([("minilm", mini), ("bge", bge)], transformer_weights={"minilm": scale, "bge": scale})
    joint.fit([""])
    encoders["joint"] = joint
    encoded["joint"] = {key: np.hstack([encoded["minilm"][key] * scale, encoded["bge"][key] * scale])
                        for key in encoded["minilm"]}

    def dev_metrics(clf, matrices):
        return {key: float(f1_score(frame.intent, clf.predict(matrices[key]), labels=sorted(set(frame.intent)),
                                   average="macro")) for key, frame in dev.items()}

    baseline = dev_metrics(old.base_model[-1], encoded["minilm"])
    grid = []
    best = None
    best_key = ((baseline["authored"] + baseline["abcd"]) / 2, baseline["bitext"])
    for name, matrices in encoded.items():
        weights_grid = [(1, 1), (1, 4), (1, 16)]
        if name == "minilm":
            weights_grid += [(4, 4), (4, 16)]
        for c, (old_weight, retail_weight) in product((0.25, 1, 4), weights_grid):
            weights = np.ones(len(labels))
            weights[domain_start:old_n] = old_weight
            weights[old_n:] = retail_weight
            head = clone(old.base_model[-1]).set_params(C=c).fit(matrices["train"], labels, sample_weight=weights)
            scores = dev_metrics(head, matrices)
            setting = {"encoder": name, "C": c, "existing_domain_weight": old_weight,
                       "retail_weight": retail_weight, "dev_macro_f1": scores}
            grid.append(setting)
            key = ((scores["authored"] + scores["abcd"]) / 2, scores["bitext"])
            if scores["bitext"] >= baseline["bitext"] - 0.005 and key > best_key:
                best, best_key = (head, setting), key
        print("Finished dev selection for", name, flush=True)
    if best is None:
        raise ValueError("No candidate improves development metrics within the Bitext guard")
    head, winner = best
    name = winner["encoder"]
    print("Selected on dev:", winner, flush=True)
    current.model_name = f"semantic_{name}_retail_svc"
    current.base_model.set_params(features=encoders[name], clf=head)
    matrix = encoded[name]["train"]
    raw = current.base_model.decision_function(bitext["calibration"].text)
    temperature = fit_temperature(raw, bitext["calibration"].intent, head.classes_)
    current.model = TemperatureProbabilityModel(current.base_model, temperature)
    fitted, applied = calibrate_on_domain(current, external["calibration"])
    current.reference_matrix = matrix
    current.reference_texts = train_texts
    current.reference_intents = labels
    current.novelty_matrix = current.novelty_vectorizer.fit_transform(train_texts).tocsr()
    digest = sha256_file(retail_file)
    current.model_id += f"-{name}-retail-{digest[:12]}-C{winner['C']}-w{winner['existing_domain_weight']}-{winner['retail_weight']}"
    current.metadata.update(parent_artifact_sha256=PARENT_SHA, retail_train_sha256=digest, retail_rows=len(retail),
                            training_rows=len(labels), model_name=current.model_name, trained_by="scripts.refine_retail_intents",
                            bge_revision=REVISION if name != "minilm" else None,
                            selected_setting=winner, domain_temperature_fit=fitted, domain_temperature_applied=applied)
    val = bitext["val"]
    validation = {"split": "val", "split_sha256": manifest["splits"]["val"]["sha256"],
                  "metrics": hierarchical_metrics(val.intent, current.predict(val.text)),
                  "calibration": calibration_diagnostics(current, val)}
    save_bundle(current, output, validation_metrics=validation)
    new, new_meta = load_bundle(output, trust_local_artifact=True)
    report = {"parent_sha256": PARENT_SHA, "candidate_sha256": new_meta["artifact_sha256"],
              "retail_train_sha256": digest, "clinc_sha256": sha256_file(clinc_file), "baseline_dev_macro_f1": baseline, "grid": grid, "selected": winner, "test": {}}
    intake = load_intake_filter()
    suites = {"abcd": external["test"], "authored": authored["test"], "neurocheckout": external["neurocheckout_transfer"],
              "clinc": clinc, "ecommerce": locked, "bitext": bitext["test"].reset_index(names="case_id")}
    for name, frame in suites.items():
        known = frame[frame.intent.isin(INTENTS)]
        actions = {case.case_id: intake.decide(case.text).action for case in known.itertuples()}
        result = {}
        for model_name, model in (("previous", old), ("candidate", new)):
            rows = predictions(model, frame)
            metrics = classification_metrics(rows)
            metrics["correct_after_intake"] = sum(row["predicted"] == [row["gold"]] and actions.get(row["case_id"]) == FORWARD
                                                  for row in rows if row["gold"] in INTENTS)
            metrics["known_forwarded"] = sum(action == FORWARD for action in actions.values())
            result[model_name] = metrics
        report["test"][name] = result
        print(name, [(r["exact"], r["top3"], r["n"]) for r in result.values()], flush=True)
    cases = json.loads((domain / "multi.json").read_text())
    report["multi_request"] = {name: multi_diagnostics(model, cases)["automatic"]
                               for name, model in (("previous", old), ("candidate", new))}
    report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.parent, args.output, args.report)
