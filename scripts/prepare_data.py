"""Rebuild or verify the reproducible intent split without fitting a model."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import support_router as sc
from support_router.train import DEFAULT_RAW, build_splits

SPLIT_NAMES = ("train", "calibration", "val", "test")
EXTRA_FILES = ("short_examples_retained.csv",)


def _differences(reference: dict, candidate: dict) -> list[str]:
    problems = []
    for key in ("dataset_id", "dataset_version", "dataset_sha256", "taxonomy_version", "raw_sha256", "seed", "roles"):
        if reference.get(key) != candidate.get(key):
            problems.append(f"{key} differs")
    ref_splits, new_splits = reference.get("splits", {}), candidate.get("splits", {})
    for name in SPLIT_NAMES:
        ref, new = ref_splits.get(name, {}), new_splits.get(name, {})
        for key in ("rows", "sha256", "intent_counts", "category_counts"):
            if ref.get(key) != new.get(key):
                problems.append(f"{name}.{key} differs")
    ref_grouping, new_grouping = reference.get("grouping", {}), candidate.get("grouping", {})
    for key in ("method", "n_groups", "largest_group", "largest_fraction", "threshold"):
        if ref_grouping.get(key) != new_grouping.get(key):
            problems.append(f"grouping.{key} differs")
    return problems


def _copy_processed(source: Path, target: Path):
    target.mkdir(parents=True, exist_ok=True)
    for name in (*SPLIT_NAMES, *EXTRA_FILES):
        src = source / f"{name}.csv"
        if src.exists():
            shutil.copyfile(src, target / f"{name}.csv")
    shutil.copyfile(source / "split_manifest.json", target / "split_manifest.json")


def main(argv=None):
    root = sc.project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=root / DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=root / "data/processed/intent_v1")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--rebuild", action="store_true")
    parser.add_argument("--allow-new-manifest", action="store_true")
    args = parser.parse_args(argv)
    raw, out = Path(args.raw), Path(args.out)
    if not raw.is_file():
        sys.exit(f"Raw data not found: {raw}")
    manifest_path = out / "split_manifest.json"
    reference = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    if reference is None and not (args.rebuild and args.allow_new_manifest):
        sys.exit(f"Reference manifest not found: {manifest_path}; use --allow-new-manifest explicitly")

    with tempfile.TemporaryDirectory(prefix="support-router-intent-data-") as temp:
        generated = Path(temp)
        _, candidate = build_splits(raw, generated)
        if reference is not None:
            problems = _differences(reference, candidate)
            if problems:
                print("SPLIT_MISMATCH")
                for problem in problems:
                    print(" -", problem)
                return 2
            print("SPLIT_MATCH")
            print("raw_sha256:", candidate["raw_sha256"])
            for name in SPLIT_NAMES:
                entry = candidate["splits"][name]
                print(f"{name}: rows={entry['rows']} sha256={entry['sha256']}")
        if args.rebuild:
            _copy_processed(generated, out)
            print(f"WROTE {out}")
        else:
            print("VERIFIED (no files written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
