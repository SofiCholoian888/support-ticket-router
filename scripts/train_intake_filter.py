"""Reproduce the intake model and publish aggregate evaluation without source texts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import FeatureUnion, make_pipeline
from threadpoolctl import threadpool_limits

from support_router.intake_filter import CLARIFY, FORWARD, QUARANTINE, IntakeFilter, normalize_spam_text

SOURCES = {
    "sms.zip": (
        "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
    ),
    "youtube.zip": (
        "https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip",
        "bd6182891adb3cfc8334b82c062176dfbebc563bf0ba07e31c2645f916865a0a",
    ),
    "banking.csv": (
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
        "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    ),
}
ROOT = Path(__file__).resolve().parents[1]
ABCD = ROOT / "data/external_support"
EDGE_CASES = [
    ("???", CLARIFY, {}),
    ("asdfgh", CLARIFY, {}),
    ("hello", CLARIFY, {}),
    ("    ", CLARIFY, {}),
    ("???", FORWARD, {"open_ticket": True}),
    ("qwerty", FORWARD, {"clarification_attempted": True}),
    ("refund", FORWARD, {}),
    ("1234", FORWARD, {}),
    ("Где мой заказ?", FORWARD, {}),
    ("My promo code doesn’t work", FORWARD, {}),
    ("your app is trash, I was charged twice", FORWARD, {}),
    ("I received a scam text telling me to claim a cash prize at https://example.com", FORWARD, {}),
    ("Why did my card get declined after I clicked a discount link?", FORWARD, {}),
    ("https://example.com/screenshot", FORWARD, {}),
    ("Stop sending me ads that say 'claim your prize' at https://example.com", FORWARD, {}),
    ("Claim your cash prize now! Call today to collect £1000!", QUARANTINE, {}),
    ("Congratulations! You've won a cash prize. Claim now at https://example.com/win", QUARANTINE, {}),
]


def source_bytes(cache, name):
    url, sha = SOURCES[name]
    path = cache / name
    if not path.exists():
        with urlopen(url, timeout=30) as response:
            payload = response.read(4_000_001)
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError(f"Checksum mismatch from {url}")
        path.write_bytes(payload)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch for {name}")
    return payload


def unique_rows(rows, exclude=()):
    labels = {}
    for text, label in rows:
        key = normalize_spam_text(text)
        if key:
            labels.setdefault(key, {})[label] = text
    return [(next(iter(value.values())), next(iter(value))) for key, value in sorted(labels.items())
            if len(value) == 1 and key not in exclude]


def sms_splits(payload):
    with ZipFile(io.BytesIO(payload)) as archive:
        raw = archive.read("SMSSpamCollection").decode("utf-8")
    rows = unique_rows((text, int(label == "spam")) for label, text in
                       (line.split("\t", 1) for line in raw.splitlines() if "\t" in line))
    keys = [normalize_spam_text(text) for text, _ in rows]
    features = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2).fit_transform(keys)
    neighbors = NearestNeighbors(radius=0.22, metric="cosine", algorithm="brute").fit(features)
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for start in range(0, len(rows), 200):
        for index, group in enumerate(neighbors.radius_neighbors(features[start:start + 200], return_distance=False),
                                      start=start):
            for other in group:
                a, b = sorted((root(index), root(other)))
                parent[b] = a
    splits = {"train": [], "dev": [], "test": []}
    for index, row in enumerate(rows):
        bucket = int(hashlib.sha256(keys[root(index)].encode()).hexdigest()[:8], 16) % 100
        role = "train" if bucket < 70 else "dev" if bucket < 85 else "test"
        splits[role].append(row)
    return splits


def metrics(rows, filter_):
    counts = Counter((label, filter_.decide(text).action) for text, label in rows)
    real = sum(counts[0, action] for action in (FORWARD, CLARIFY, QUARANTINE))
    spam = sum(counts[1, action] for action in (FORWARD, CLARIFY, QUARANTINE))
    caught = counts[1, QUARANTINE]
    false = counts[0, QUARANTINE]
    return {
        "spam": spam, "non_spam": real, "spam_quarantined": caught, "non_spam_quarantined": false,
        "non_spam_clarified": counts[0, CLARIFY], "spam_clarified": counts[1, CLARIFY],
        "quarantine_precision": caught / (caught + false) if caught + false else None,
        "quarantine_recall": caught / spam if spam else None,
    }


def abcd_rows(role):
    with (ABCD / f"{role}.tsv").open(encoding="utf-8") as stream:
        return [(row["text"], 0) for row in csv.DictReader(stream, delimiter="\t")
                if row["source"] == "abcd" and row["intent"] != "AMBIGUOUS"]


def keys(rows):
    return {normalize_spam_text(text) for text, _ in rows}


def youtube_splits(payload, exclude):
    videos = []
    with ZipFile(io.BytesIO(payload)) as archive:
        for name in sorted(archive.namelist()):
            if name.startswith("Youtube"):
                lines = io.StringIO(archive.read(name).decode("utf-8-sig"))
                videos.append([(row["CONTENT"], int(row["CLASS"])) for row in csv.DictReader(lines)])
    train, dev, test = videos[0] + videos[1], videos[2], videos[3] + videos[4]
    test = unique_rows(test, exclude)
    dev = dedupe_against(unique_rows(dev, exclude | keys(test)), test)
    train = dedupe_against(unique_rows(train, exclude | keys(test + dev)), test + dev)
    return train, dev, test


def dedupe_against(rows, protected):
    reference = sorted(keys(protected))
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2)
    vectors = vectorizer.fit_transform(reference)
    nearest = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vectors)
    distances = nearest.kneighbors(vectorizer.transform([normalize_spam_text(text) for text, _ in rows]),
                                  return_distance=True)[0].ravel()
    return [row for row, distance in zip(rows, distances) if distance > 0.22]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        sms = sms_splits(source_bytes(args.cache, "sms.zip"))
        abcd_test = unique_rows(abcd_rows("test"), keys(sms["train"] + sms["dev"]))
        abcd_dev = unique_rows(abcd_rows("dev"), keys(sms["train"] + sms["test"] + abcd_test))
        abcd_train = unique_rows(abcd_rows("train"), keys(sms["train"] + sms["dev"] + sms["test"] + abcd_dev + abcd_test))
        base_rows = sms["train"] + sms["dev"] + sms["test"] + abcd_train + abcd_dev + abcd_test
        yt_train, yt_dev, yt_test = youtube_splits(source_bytes(args.cache, "youtube.zip"), keys(base_rows))
        words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        chars = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
        model = make_pipeline(FeatureUnion([("words", words), ("chars", chars)]),
                              LogisticRegression(C=10, class_weight="balanced", random_state=37, max_iter=500))
        train = sms["train"] + abcd_train + yt_train
        model.fit([normalize_spam_text(text) for text, _ in train], [label for _, label in train])
        dev = sms["dev"] + abcd_dev + yt_dev
        candidates = [(threshold, metrics(dev, IntakeFilter(model, threshold, "dev")))
                      for threshold in (0.80, 0.85, 0.90, 0.95, 0.98, 1.0)]
        threshold, dev_result = max((pair for pair in candidates if pair[1]["non_spam_quarantined"] == 0),
                                    key=lambda pair: (pair[1]["spam_quarantined"], pair[0]))

    buffer = io.BytesIO()
    joblib.dump(model, buffer, compress=3, protocol=4)
    artifact = buffer.getvalue()
    sha = hashlib.sha256(artifact).hexdigest()
    model_id = f"intake-tfidf-logreg-v1-{sha[:12]}"
    filter_ = IntakeFilter(model, threshold, model_id)
    excluded = keys(train + dev + sms["test"] + abcd_test + yt_test)
    banking = unique_rows(((row["text"], 0) for row in csv.DictReader(
        io.StringIO(source_bytes(args.cache, "banking.csv").decode("utf-8")))), excluded)
    edge_results = Counter()
    for text, expected, context in EDGE_CASES:
        actual = filter_.decide(text, **context).action
        edge_results[f"{expected}_as_{actual}"] += 1

    args.model_dir.mkdir(parents=True, exist_ok=True)
    (args.model_dir / "filter.joblib").write_bytes(artifact)
    manifest = {"model_id": model_id, "sha256": sha, "threshold": threshold}
    (args.model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report = {
        **manifest,
        "sources": {name: {"url": url, "sha256": digest} for name, (url, digest) in SOURCES.items()},
        "abcd_sha256": {role: hashlib.sha256((ABCD / f"{role}.tsv").read_bytes()).hexdigest()
                        for role in ("train", "dev", "test")},
        "train_counts": {"sms_spam": sum(label for _, label in sms["train"]),
                         "sms_non_spam": sum(1 - label for _, label in sms["train"]), "abcd": len(abcd_train), "youtube_spam": sum(label for _, label in yt_train),
                         "youtube_non_spam": sum(1 - label for _, label in yt_train)},
        "threshold_dev": dev_result,
        "test": {name: metrics(rows, filter_) for name, rows in {
            "sms": sms["test"], "abcd": abcd_test, "banking77": banking, "youtube_heldout_videos": yt_test,
        }.items()},
        "authored_checks": edge_results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
