"""Build or verify a release manifest for the current intent-classification experiment."""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import support_router as sc
from support_router.identity import identity_from_meta
from support_router.utils import sha256_file, write_json


def _git(root, *args):
    try:
        return subprocess.run(["git", "-C", str(root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def _hash_if_exists(path):
    return sha256_file(path) if Path(path).is_file() else None


def _inputs(root):
    eval_dir = root / "data/eval"
    report_dir = root / "reports"
    datasets = {path.relative_to(root).as_posix(): _hash_if_exists(path)
                for path in sorted(eval_dir.glob("*intent*.csv"))} if eval_dir.exists() else {}
    reports = {path.relative_to(root).as_posix(): _hash_if_exists(path)
               for path in sorted(report_dir.glob("*intent*")) if path.is_file()}
    return datasets, reports


def build(root, models, out):
    meta = json.loads((models / "intent_classifier_meta.json").read_text(encoding="utf-8"))
    identity = identity_from_meta(meta, root)
    datasets, reports = _inputs(root)
    manifest = {
        "schema": "intent-classification-release-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": identity.experiment_id,
        "identity": identity.as_dict(),
        "commits": {
            "source_commit": _git(root, "rev-parse", "HEAD"),
            "release_commit": _git(root, "rev-parse", "HEAD"),
        },
        "git_branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "evaluation_datasets": datasets,
        "reports": reports,
        "warning": "A dirty working tree does not describe a committed release.",
    }
    write_json(out, manifest)
    return manifest


def verify(root, models, out):
    problems = []
    if not out.is_file():
        return [f"manifest missing: {out}"]
    manifest = json.loads(out.read_text(encoding="utf-8"))
    try:
        meta = json.loads((models / "intent_classifier_meta.json").read_text(encoding="utf-8"))
        expected = identity_from_meta(meta, root)
    except (OSError, KeyError, ValueError) as exc:
        return [f"intent model metadata unavailable: {type(exc).__name__}: {exc}"]
    if manifest.get("experiment_id") != expected.experiment_id:
        problems.append("experiment_id does not match the current model, dataset, and taxonomy")
    for key, value in expected.as_dict().items():
        if (manifest.get("identity") or {}).get(key) != value:
            problems.append(f"identity.{key} differs")
    if manifest.get("git_dirty"):
        problems.append("manifest was built from a dirty working tree")
    datasets, reports = _inputs(root)
    for field, current in (("evaluation_datasets", datasets), ("reports", reports)):
        stored = manifest.get(field) or {}
        if stored != current:
            problems.append(f"{field} hashes differ")
    return problems


def main(argv=None):
    root = Path(sc.project_root())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=root / "models")
    parser.add_argument("--out", type=Path, default=root / "reports/intent_release_manifest.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.verify:
        problems = verify(root, args.models, args.out)
        if problems:
            print("MANIFEST_MISMATCH")
            for problem in problems:
                print(" -", problem)
            return 2
        print("MANIFEST_OK")
        return 0
    manifest = build(root, args.models, args.out)
    print(json.dumps({"manifest": str(args.out), "experiment_id": manifest["experiment_id"],
                      "model_id": manifest["identity"]["model_id"],
                      "taxonomy_version": manifest["identity"]["taxonomy_version"],
                      "git_dirty": manifest["git_dirty"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
