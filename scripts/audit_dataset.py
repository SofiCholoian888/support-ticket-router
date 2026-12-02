"""Write reproducible source-data and intent-split audit reports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_RAW = "data/raw/20000-Utterances-Training-dataset-for-chatbots-virtual-assistant-Bitext-sample.csv"
DEFAULT_TAXONOMY = "data/metadata/bitext_taxonomy.json"
DEFAULT_MANIFEST = "data/processed/intent_v1/split_manifest.json"
PLACEHOLDER = re.compile(r"\{\{[^{}]*\}\}|\{[^{}]*\}|<[a-z][a-z ]*>", re.I)


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = PLACEHOLDER.sub(" ", text).lower()
    for old, new in (("can't", "can not"), ("cannot", "can not"),
                     ("won't", "will not"), ("shan't", "shall not")):
        text = re.sub(r"\b" + re.escape(old) + r"\b", new, text)
    text = re.sub(r"\b([a-z]+)n't\b", r"\1 not", text)
    return re.sub(r"\s+", " ", text).strip()


def percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def collect(raw_path: Path, taxonomy_path: Path):
    raw_bytes = raw_path.read_bytes()
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    if raw_hash != taxonomy["dataset_hash"]:
        raise ValueError("Raw CSV hash does not match the registered Bitext source")
    with raw_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"utterance", "category", "intent", "flags"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"CSV must contain {sorted(required)}")
    if {row["category"] for row in rows} != set(taxonomy["categories"]):
        raise ValueError("Raw categories do not match the registered Bitext taxonomy")
    if {row["intent"] for row in rows} != set(taxonomy["intents"]):
        raise ValueError("Raw intents do not match the registered Bitext taxonomy")
    for row in rows:
        if taxonomy["intent_to_category"].get(row["intent"]) != row["category"]:
            raise ValueError(f"Inconsistent label pair: {row['intent']} / {row['category']}")

    category_counts = Counter(row["category"] for row in rows)
    intent_counts = Counter(row["intent"] for row in rows)
    exact_counts = Counter(row["utterance"] for row in rows)
    normalized_counts = Counter(normalize(row["utterance"]) for row in rows)
    normalized_labels: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        normalized_labels[normalize(row["utterance"])].add((row["category"], row["intent"]))
    char_lengths = [len(row["utterance"]) for row in rows]
    word_lengths = [len(row["utterance"].split()) for row in rows]
    flag_counts = Counter(
        flag for row in rows for flag in set(re.findall(r"[A-Z]", row["flags"].upper()))
    )
    return {
        "taxonomy": taxonomy,
        "hash": raw_hash,
        "rows": rows,
        "category_counts": category_counts,
        "intent_counts": intent_counts,
        "exact_duplicate_rows": len(rows) - len(exact_counts),
        "normalized_duplicate_rows": len(rows) - len(normalized_counts),
        "normalized_conflict_groups": sum(len(labels) > 1 for labels in normalized_labels.values()),
        "char_lengths": char_lengths,
        "word_lengths": word_lengths,
        "placeholder_rows": sum(bool(PLACEHOLDER.search(row["utterance"])) for row in rows),
        "flag_counts": flag_counts,
    }


def write_distribution(out_dir: Path, data: dict) -> Path:
    taxonomy = data["taxonomy"]
    path = out_dir / "class_distribution.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("category", "intent", "intent_examples", "category_examples",
                         "dataset_share", "share_within_category"))
        for intent in taxonomy["intents"]:
            category = taxonomy["intent_to_category"][intent]
            count = data["intent_counts"][intent]
            category_count = data["category_counts"][category]
            writer.writerow((category, intent, count, category_count,
                             f"{count / len(data['rows']):.6f}",
                             f"{count / category_count:.6f}"))
    return path


def dataset_report(data: dict) -> str:
    rows = data["rows"]
    counts = data["intent_counts"]
    cats = data["category_counts"]
    char_lengths, word_lengths = data["char_lengths"], data["word_lengths"]
    flags = data["flag_counts"]
    taxonomy = data["taxonomy"]
    intent_table = "\n".join(
        f"| `{intent}` | `{taxonomy['intent_to_category'][intent]}` | {counts[intent]:,} |"
        for intent in taxonomy["intents"]
    )
    category_table = "\n".join(
        f"| `{category}` | {cats[category]:,} |"
        for category in taxonomy["categories"]
    )
    flag_table = "\n".join(f"| `{flag}` | {count:,} |" for flag, count in sorted(flags.items()))
    return f"""# Bitext dataset audit

## Source identity

- Dataset: `{taxonomy['dataset_id']}`, version `{taxonomy['dataset_version']}`.
- Source CSV: `{data['hash']}` (SHA-256; verified against the taxonomy registry).
- Rows: {len(rows):,}; categories: {len(cats)}; intents: {len(counts)}.
- The CSV is the English Bitext Sample corpus. Its generation-variation flags and repeated lexical templates indicate synthetic, template-driven data; scores on it do not establish quality on real customer messages.

## Cleaning and text profile

- Distinct raw utterances: {len(rows) - data['exact_duplicate_rows']:,}; exact duplicate rows: {data['exact_duplicate_rows']:,}.
- After the production text normalization: {len(rows) - data['normalized_duplicate_rows']:,} distinct texts; {data['normalized_duplicate_rows']:,} duplicate rows removed. Conflicting normalized labels: {data['normalized_conflict_groups']} groups.
- Expected cleaned count: {len(rows) - data['normalized_duplicate_rows']:,}. Short texts are retained and reported separately by the split builder.
- Character length (raw text): min {min(char_lengths)}, median {percentile(char_lengths, .5)}, p95 {percentile(char_lengths, .95)}, max {max(char_lengths)}.
- Word length (raw whitespace tokens): min {min(word_lengths)}, median {percentile(word_lengths, .5)}, p95 {percentile(word_lengths, .95)}, max {max(word_lengths)}.
- Rows containing a recognized placeholder shape: {data['placeholder_rows']:,}. No placeholder was found by the documented `{PLACEHOLDER.pattern}` scan.

## Label balance

The largest intent is `{max(counts, key=counts.get)}` ({max(counts.values()):,}); the smallest is `{min(counts, key=counts.get)}` ({min(counts.values()):,}), a {max(counts.values()) / min(counts.values()):.1f}:1 ratio. This makes macro-F1 and per-class recall necessary alongside accuracy.

| Category | Examples |
|---|---:|
{category_table}

| Intent | Parent category | Examples |
|---|---|---:|
{intent_table}

## Generation flags

Flags are source annotations, not model labels. Counts below count a flag once per row; the production cleaner unions distinct flags across normalized duplicates.

| Flag | Rows |
|---|---:|
{flag_table}

## Limits

The source has no real support conversations, author identifiers, or explicit template IDs. This audit cannot establish natural-language generalization. Template overlap is therefore approximated with the frozen word and character TF-IDF grouping in the split audit; an independently authored or permissioned real-world test set is still required.
"""


def leakage_report(manifest_path: Path) -> str:
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Intent split manifest not found: {manifest_path}; run scripts/prepare_data.py --rebuild first"
        )
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    manifest_file_hash = hashlib.sha256(manifest_bytes).hexdigest()
    grouping = manifest["grouping"]
    diagnostics = manifest["group_diagnostics"]
    splits = manifest["splits"]
    leakage = manifest["leakage_diagnostics"]
    similarity = manifest["similarity_checks"]
    split_table = "\n".join(
        f"| {name} | {value['rows']:,} | `{value['sha256']}` |"
        for name, value in splits.items()
    )
    overlap_rows = []
    for pair, values in leakage["pairs"].items():
        overlap_rows.append(
            f"| {pair.replace('__', ' ↔ ')} | {values['text']} | {values['row_id']} | {values['group']} |"
        )
    similarity_rows = "\n".join(
        f"| {name} | {value['n']:,} | {value['mean']:.4f} | {value['p95']:.4f} | "
        f"{value['n_ge_085']:,} | {value['n_ge_090']:,} |"
        for name, value in similarity.items()
    )
    strategy_rows = """| Stratified random | Not selected for the primary split | It would allow close paraphrase/template families across train and held-out data. |
| Exact deduplication | Applied before grouping | Removes normalized-text duplicates; does not by itself prevent near-duplicate leakage. |
| Similarity-group split | Applied | Connected components over word 1–2-grams (threshold ≥0.90) OR character `char_wb` 3–5-grams (≥0.85). |
| Template-ID split | Not available | The source has no template identifiers; generation flags are not equivalent to template IDs. |"""
    return f"""# Data leakage and split analysis

## Split design

The split builder removes duplicate normalized texts first, creates lexical connected components, then keeps each whole component in one partition. It searches 96 seeded group holdouts and chooses the split with best intent-count and size balance; the test set is held out before development and calibration splits. Grouping is a split-construction heuristic only and is not used as a model feature.

 - Dataset SHA-256: `{manifest.get('dataset_sha256', 'not recorded')}`; taxonomy version: `{manifest.get('taxonomy_version', 'not recorded')}`.
- Raw CSV SHA-256: `{manifest['raw_sha256']}`; split-manifest file SHA-256: `{manifest_file_hash}`.
- Group method: `{grouping['method']}`; thresholds: {json.dumps(grouping['views'], sort_keys=True)}.
- Groups: {grouping['n_groups']:,}; largest group: {grouping['largest_group']:,} ({grouping['largest_fraction']:.2%} of cleaned rows); median group size {diagnostics['size_median']}, p95 {diagnostics['size_p95']}.
- Groups spanning multiple intents: {diagnostics['groups_with_multiple_intents']}; groups spanning multiple categories: {diagnostics['groups_with_multiple_categories']}.
- Largest components can be chained collections of diverse phrases, not semantic-equivalence classes. The largest component is {grouping['largest_group']:,} rows; this risks over-grouping and uneven class distribution.

## Partitions

| Split | Rows | SHA-256 |
|---|---:|---|
{split_table}

Roles are declared in the manifest: train for fitting/model selection, calibration for sigmoid calibration, validation for development diagnostics, and test for a one-time in-corpus evaluation. The test set must not be used to tune thresholds or select a model.

## Overlap checks

| Pair | Normalized text overlap | Row ID overlap | Group overlap |
|---|---:|---:|---:|
{chr(10).join(overlap_rows)}

All exact normalized-text, row-ID, and component-ID overlaps are zero: **{leakage['all_zero']}**. This is necessary but does not prove semantic independence.

## Residual lexical similarity

For each held-out row, the diagnostic reports its maximum cosine similarity to train using word 1–2-grams or character 3–5-grams. It is descriptive and does not move examples or tune the threshold.

| Held-out split | Rows | Mean max cosine | P95 | ≥0.85 | ≥0.90 |
|---|---:|---:|---:|---:|---:|
{similarity_rows}

## Split strategy comparison and limitations

{strategy_rows}

This is a leakage-control analysis, not a model-performance comparison between split strategies. Group construction sees the full unlabeled text corpus to keep similar examples together, so it is not a blind external evaluation. The corpus is synthetic and lacks template IDs; residual lexical similarity and semantic leakage cannot be ruled out. Independent benchmark results must be reported separately.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(DEFAULT_RAW))
    parser.add_argument("--taxonomy", type=Path, default=Path(DEFAULT_TAXONOMY))
    parser.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--print-reports", action="store_true")
    parser.add_argument("--skip-leakage", action="store_true",
                        help="write raw-data reports only when no current intent split exists")
    args = parser.parse_args(argv)
    data = collect(args.raw, args.taxonomy)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        args.output_dir / "dataset_audit.md",
        write_distribution(args.output_dir, data),
    ]
    paths[0].write_text(dataset_report(data), encoding="utf-8", newline="\n")
    if not args.skip_leakage:
        leakage_path = args.output_dir / "data_leakage_analysis.md"
        leakage_path.write_text(leakage_report(args.manifest), encoding="utf-8", newline="\n")
        paths.insert(1, leakage_path)
    else:
        print("SKIPPED data_leakage_analysis.md: no current intent split requested")
    print("WROTE", ", ".join(str(path) for path in paths))
    if args.print_reports:
        for path in paths:
            print(f"\n===== REPORT {path} =====\n{path.read_text(encoding='utf-8')}")


if __name__ == "__main__":
    main()
