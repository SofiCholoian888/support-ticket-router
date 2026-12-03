"""Compare intake models on frozen sources and authored support-channel scenarios."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from threadpoolctl import threadpool_limits

from scripts.train_intake_filter import ABCD, EDGE_CASES, ROOT, SOURCES, LegacyIntakeFilter, load_corpora
from support_router.intake_filter import CLARIFY, FORWARD, QUARANTINE, context_decision, intake_features
from support_router.semantic_encoder import encode

DOMAIN = ROOT / "data/intake/support_frontdoor.tsv"
LEGACY_REVISION = "af564a5d2350ad68f4a27ec7f8a24871100b9cc8"
LEGACY_SHA = "b05ae7ff0d49b2f6afddc394531388b837adfe79947d3c4fd54791d6e59f858d"
SUPPORT, SPAM, INSUFFICIENT = "SUPPORT", "SPAM", "INSUFFICIENT_CONTEXT"


@dataclass(frozen=True)
class Case:
    text: str
    label: str
    previous: str = ""
    group: str = ""

    def features(self, use_context):
        return intake_features(self.text, self.previous if use_context else None)


def binary_cases(rows):
    return [Case(text, SPAM if label else SUPPORT) for text, label in rows]


def authored_cases():
    groups = {}
    cases = defaultdict(list)
    with DOMAIN.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            role = row["split"]
            assert groups.setdefault(row["group"], role) == role, row["group"]
            cases[role].append(Case(row["text"], row["label"], row["previous_agent_message"], row["group"]))
    return cases


def features_model():
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    return make_pipeline(FeatureUnion([("words", words), ("chars", chars)]),
                         LogisticRegression(C=10, class_weight="balanced", max_iter=500, random_state=37))


def preferred_threshold(cases, scores, use_context):
    protected = [score for case, score in zip(cases, scores) if case.label != SPAM and context_decision(
        case.text, previous_agent_message=case.previous if use_context else None,
    ) is None]
    return min(1.0, (math.floor(max(protected) * 10_000) + 1) / 10_000)


def actions(cases, scores, threshold, use_context):
    results = []
    for case, score in zip(cases, scores):
        context = context_decision(case.text, previous_agent_message=case.previous if use_context else None)
        results.append(context.action if context else QUARANTINE if score >= threshold else FORWARD)
    return results


def summarize(cases, decisions):
    counts = Counter((case.label, decision) for case, decision in zip(cases, decisions))
    return {label: {action: counts[label, action] for action in (FORWARD, CLARIFY, QUARANTINE)}
            for label in (SUPPORT, SPAM, INSUFFICIENT)}


def diagnostics(heldout, incumbent):
    diagnostic, misses = {}, []
    for name, cases in heldout.items():
        spam = [case for case in cases if case.label == SPAM]
        if not spam:
            continue
        scores = incumbent.model.predict_proba([case.features(False) for case in spam])[:, 1]
        reasons = defaultdict(Counter)
        for case, score in zip(spam, scores):
            actual = incumbent.decide(case.text)
            reasons[actual.reason]["total"] += 1
            reasons[actual.reason]["at_or_above_old_cutoff"] += int(score >= incumbent.threshold)
            if actual.action != QUARANTINE:
                case_id = case.group or hashlib.sha256(case.features(False).encode()).hexdigest()[:16]
                misses.append((name, case_id, actual.reason, round(float(score), 8)))
        diagnostic[name] = dict(reasons)
    return diagnostic, misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--legacy-model", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--misses", type=Path)
    parser.add_argument("--skip-semantic", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    legacy = args.legacy_model or args.cache / "intake-v1.joblib"
    if not legacy.exists() and not args.legacy_model:
        from urllib.request import urlopen

        url = ("https://raw.githubusercontent.com/SofiCholoian888/support-ticket-router/"
               f"{LEGACY_REVISION}/src/support_router/intake_model/filter.joblib")
        with urlopen(url, timeout=30) as response:
            payload = response.read(1_000_001)
        if hashlib.sha256(payload).hexdigest() != LEGACY_SHA:
            raise ValueError("Legacy model checksum mismatch")
        legacy.write_bytes(payload)
    payload = legacy.read_bytes()
    if hashlib.sha256(payload).hexdigest() != LEGACY_SHA:
        raise ValueError("Legacy model checksum mismatch")
    incumbent = LegacyIntakeFilter(joblib.load(io.BytesIO(payload)), 0.95, "legacy")

    with threadpool_limits(limits=1):
        sms, abcd_train, abcd_dev, abcd_test, youtube_train, youtube_dev, youtube_test, banking = load_corpora(args.cache)
        authored = authored_cases()
        train = binary_cases(sms["train"] + abcd_train + youtube_train) + authored["train"]
        dev = binary_cases(sms["dev"] + abcd_dev + youtube_dev) + authored["dev"]
        heldout = {
            "sms": binary_cases(sms["test"]), "youtube": binary_cases(youtube_test), "abcd": binary_cases(abcd_test),
            "banking77": binary_cases(banking), "support_scenarios": authored["test"],
        }
        regression_guards = [Case(text, SUPPORT) for text, action, context in EDGE_CASES
                             if action == FORWARD and not context]
        calibration = dev + regression_guards
        datasets = {"dev": dev, "authored_dev": authored["dev"], "known_support_guards": regression_guards, **heldout}
        legacy_model_decisions = {}
        for name, cases in datasets.items():
            legacy_model_decisions[name] = summarize(cases, [incumbent.decide(case.text).action for case in cases])
        missed_spam, missed_rows = diagnostics(heldout, incumbent)
        report = {
            "data_sha256": {
                **{name: sha for name, (_, sha) in SOURCES.items()},
                **{f"abcd_{role}": hashlib.sha256((ABCD / f"{role}.tsv").read_bytes()).hexdigest()
                   for role in ("train", "dev", "test")},
                "authored": hashlib.sha256(DOMAIN.read_bytes()).hexdigest(),
            },
            "train_size": len(train),
            "legacy_threshold": incumbent.threshold,
            "legacy_missed_spam": missed_spam,
            "legacy_decisions": legacy_model_decisions,
            "candidates": {},
        }

        def fit(use_context, semantic, authored_weight=1):
            model = LogisticRegression(C=10, class_weight="balanced", max_iter=500,
                                       random_state=37) if semantic else features_model()
            texts = [case.features(use_context) for case in train]
            weights = np.ones(len(train))
            weights[-len(authored["train"]):] = authored_weight
            weight_param = {"sample_weight" if semantic else "logisticregression__sample_weight": weights}
            model.fit(encode(texts) if semantic else texts, [int(case.label == SPAM) for case in train], **weight_param)
            return model

        candidates = {
            "legacy_score_only": (incumbent.model, False, False),
            "tfidf_text": (fit(False, False), False, False),
            "tfidf_context": (fit(True, False), True, False),
            **{f"tfidf_context_weight_{weight}": (fit(True, False, weight), True, False)
               for weight in (4, 12, 30)},
        }
        if not args.skip_semantic:
            candidates.update(minilm_text=(fit(False, True), False, True),
                              minilm_context=(fit(True, True), True, True))
        for candidate, (model, use_context, semantic) in candidates.items():
            def scores(cases):
                texts = [case.features(use_context) for case in cases]
                return model.predict_proba(encode(texts) if semantic else texts)[:, 1]

            threshold = preferred_threshold(calibration, scores(calibration), use_context)
            stats = {}
            for name, cases in datasets.items():
                values = scores(cases)
                labels = [int(case.label == SPAM) for case in cases]
                stats[name] = {
                    "actions": summarize(cases, actions(cases, values, threshold, use_context)),
                    "average_precision": float(average_precision_score(labels, values)) if any(labels) else None,
                }
                if candidate == "legacy_score_only":
                    stats[name]["at_legacy_cutoff"] = summarize(
                        cases, actions(cases, values, incumbent.threshold, use_context))
            report["candidates"][candidate] = {"threshold": threshold, "datasets": stats}

        # Select using only dev. The serving comparison uses context-aware TF-IDF candidates
        # so both FastAPI and Colab can load the same CPU artifact without an encoder.
        def serving_rank(name):
            stats = report["candidates"][name]["datasets"]
            return (stats["authored_dev"]["actions"][SPAM][QUARANTINE], stats["dev"]["actions"][SPAM][QUARANTINE])

        selected = max((name for name in candidates if name.startswith("tfidf_context")), key=serving_rank)
        report["serving_candidate"] = selected
        if args.model_dir:
            model = candidates[selected][0]
            args.model_dir.mkdir(parents=True, exist_ok=True)
            artifact = args.model_dir / "filter.joblib"
            joblib.dump(model, artifact, compress=3, protocol=4)
            sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
            manifest = {"model_id": f"intake-tfidf-logreg-v2-{sha[:12]}", "sha256": sha,
                        "threshold": report["candidates"][selected]["threshold"], "policy": "scored"}
            (args.model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.misses:
        args.misses.parent.mkdir(parents=True, exist_ok=True)
        with args.misses.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("dataset", "case_id", "legacy_reason", "score_without_legacy_rules"))
            writer.writerows(missed_rows)


if __name__ == "__main__":
    main()
