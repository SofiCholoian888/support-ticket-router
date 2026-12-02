"""Bind experiment reports to a specific intent artifact and data protocol."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import VERSION
from .paths import project_root
from .utils import sha256_file

RAW_DATA = "data/raw/20000-Utterances-Training-dataset-for-chatbots-virtual-assistant-Bitext-sample.csv"
BENCHMARK_PROTOCOL = "docs/independent_intent_benchmark_protocol.md"
SPLIT_MANIFEST = "data/processed/intent_v1/split_manifest.json"


class ExperimentIdentityError(ValueError):
    """Raised when an evaluation report cannot be tied to the current artifact."""


@dataclass(frozen=True)
class ExperimentIdentity:
    code_version: str
    model_id: str
    model_name: str
    artifact_sha256: str
    decision_code_sha256: str
    dataset_id: str
    dataset_version: str
    dataset_sha256: str
    taxonomy_version: str
    split_manifest_sha256: str | None
    benchmark_protocol_sha256: str | None

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def experiment_id(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hash(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() else None


def identity_from_meta(meta: dict, root: Path | None = None) -> ExperimentIdentity:
    root = Path(root) if root is not None else project_root()
    provenance = meta.get("provenance") or {}
    return ExperimentIdentity(
        code_version=VERSION,
        model_id=str(meta["model_id"]),
        model_name=str(meta["model_name"]),
        artifact_sha256=str(meta["artifact_sha256"]),
        decision_code_sha256=str(meta["module_sha256"]),
        dataset_id=str(meta["dataset_id"]),
        dataset_version=str(provenance.get("dataset_version", "unknown")),
        dataset_sha256=str(meta["dataset_sha256"]),
        taxonomy_version=str(meta["taxonomy_version"]),
        split_manifest_sha256=_hash(root / SPLIT_MANIFEST),
        benchmark_protocol_sha256=_hash(root / BENCHMARK_PROTOCOL),
    )


def identity_from_manifest(manifest: dict) -> ExperimentIdentity:
    identity = manifest.get("identity") or {}
    fields = ExperimentIdentity.__dataclass_fields__
    values = {name: identity.get(name) for name in fields}
    return ExperimentIdentity(**values)


def report_identity(report: dict) -> dict:
    identity = report.get("identity") or report.get("provenance") or {}
    return {name: identity.get(name, report.get(name)) for name in ExperimentIdentity.__dataclass_fields__} | {
        "experiment_id": identity.get("experiment_id", report.get("experiment_id"))
    }


def validate_report_identity(meta: dict, report: dict, expected_benchmark_sha: str | None = None,
                             *, root: Path | None = None) -> dict:
    expected = identity_from_meta(meta, root)
    actual = report_identity(report)
    required = ("model_id", "artifact_sha256", "dataset_sha256", "taxonomy_version")
    missing = [field for field in required if not actual.get(field)]
    if missing:
        raise ExperimentIdentityError("Report is not bound to an intent model; missing: " + ", ".join(missing))
    checks = {}
    for field in ExperimentIdentity.__dataclass_fields__:
        want, got = getattr(expected, field), actual.get(field)
        if want is None:
            continue
        if got is None:
            raise ExperimentIdentityError(f"Report is missing {field}")
        if str(got) != str(want):
            raise ExperimentIdentityError(f"Report {field} mismatch")
        checks[field] = "MATCH"
    benchmark = expected_benchmark_sha or expected.benchmark_protocol_sha256
    if benchmark and actual.get("benchmark_protocol_sha256") != benchmark:
        raise ExperimentIdentityError("Benchmark protocol hash mismatch")
    expected_id = expected.experiment_id
    if actual.get("experiment_id") and actual["experiment_id"] != expected_id:
        raise ExperimentIdentityError("experiment_id does not match the intent model and repository state")
    return {"status": "CURRENT", "expected": expected.as_dict(), "actual": actual,
            "checks": checks, "experiment_id": expected_id}


def is_current(meta: dict, report: dict, *, root: Path | None = None) -> bool:
    try:
        validate_report_identity(meta, report, root=root)
        return True
    except ExperimentIdentityError:
        return False
