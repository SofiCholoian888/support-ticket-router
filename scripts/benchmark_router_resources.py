"""Measure local single-process classifier latency, throughput, load time, and RSS."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from support_router.classification import classify_text_multi  # noqa: E402
from support_router.models import fit_calibrated_bundle  # noqa: E402


def rss_bytes() -> dict[str, int | None]:
    """Return current and peak working-set bytes using correctly typed OS APIs."""
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"rss_current_bytes": int(counters.WorkingSetSize),
                "rss_peak_bytes": int(counters.PeakWorkingSetSize),
                "private_bytes": int(counters.PrivateUsage)}
    if sys.platform.startswith("linux"):
        with open("/proc/self/statm", encoding="ascii") as stream:
            resident_pages = int(stream.read().split()[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        import resource
        return {"rss_current_bytes": resident_pages * page_size,
                "rss_peak_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                "private_bytes": None}
    raise RuntimeError(f"RSS measurement is not implemented for {sys.platform}")


def load_probe(path: str) -> None:
    before = rss_bytes()
    started = time.perf_counter()
    model = joblib.load(path)
    elapsed = time.perf_counter() - started
    after = rss_bytes()
    probe_text = "where is my order?"
    model.predict_proba([probe_text])
    predicted = rss_bytes()
    print(json.dumps({"load_seconds": elapsed, "before_load": before,
                      "after_load": after, "after_first_prediction": predicted,
                      "model_name": model.model_name}, sort_keys=True))


def percentiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {f"p{q}_ms": float(np.percentile(array, q)) for q in (50, 95, 99)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--load-probe":
        load_probe(sys.argv[2])
        return
    data_dir = ROOT / "data" / "processed" / "intent_v1"
    train = pd.read_csv(data_dir / "train.csv", keep_default_na=False)
    calibration = pd.read_csv(data_dir / "calibration.csv", keep_default_na=False)
    validation = pd.read_csv(data_dir / "val.csv", keep_default_na=False)
    before_fit = rss_bytes()
    fit_started = time.perf_counter()
    with threadpool_limits(limits=1):
        bundle = fit_calibrated_bundle("linsvc_char_C1", train, calibration)
    fit_seconds = time.perf_counter() - fit_started
    after_fit = rss_bytes()

    sample = validation.text.tolist()
    latency_runs = []
    with threadpool_limits(limits=1):
        for run in range(3):
            for text in sample[:20]:
                classify_text_multi(text, bundle)
            latency_values = []
            latency_started = time.perf_counter()
            for index in range(500):
                started = time.perf_counter()
                classify_text_multi(sample[index % len(sample)], bundle)
                latency_values.append((time.perf_counter() - started) * 1000)
            latency_total = time.perf_counter() - latency_started
            latency_runs.append({**percentiles(latency_values), "loop_seconds": latency_total,
                                 "throughput_requests_per_second": len(latency_values) / latency_total})
    latency_summary = {
        **{key: float(np.median([run[key] for run in latency_runs]))
           for key in ("p50_ms", "p95_ms", "p99_ms", "throughput_requests_per_second")},
        "p99_range_ms": [min(run["p99_ms"] for run in latency_runs),
                         max(run["p99_ms"] for run in latency_runs)],
        "runs": latency_runs, "requests_per_run": 500,
    }

    request_count = 1000
    sustained_runs = []
    with threadpool_limits(limits=1):
        for run in range(3):
            throughput_started = time.perf_counter()
            for index in range(request_count):
                classify_text_multi(sample[(index + run) % len(sample)], bundle)
            single_seconds = time.perf_counter() - throughput_started
            sustained_runs.append({"seconds": single_seconds,
                                   "requests_per_second": request_count / single_seconds})
    sustained_summary = {
        "requests_per_run": request_count,
        "median_requests_per_second": float(np.median([run["requests_per_second"] for run in sustained_runs])),
        "range_requests_per_second": [min(run["requests_per_second"] for run in sustained_runs),
                                      max(run["requests_per_second"] for run in sustained_runs)],
        "runs": sustained_runs,
    }

    batch_size, batch_count = 64, 20
    batch_runs = []
    with threadpool_limits(limits=1):
        for run in range(3):
            batch_started = time.perf_counter()
            for batch_index in range(batch_count):
                start = (batch_index * batch_size + run) % (len(sample) - batch_size)
                batch = sample[start:start + batch_size]
                bundle.predict_proba(batch)
                bundle.similarity(batch)
            batch_seconds = time.perf_counter() - batch_started
            batch_runs.append(batch_size * batch_count / batch_seconds)
    batch_summary = {
        "batch_size": batch_size, "batches_per_run": batch_count,
        "examples_per_run": batch_size * batch_count,
        "median_examples_per_second": float(np.median(batch_runs)),
        "range_examples_per_second": [min(batch_runs), max(batch_runs)],
        "runs_examples_per_second": batch_runs,
    }

    with tempfile.TemporaryDirectory(prefix="router-resource-") as directory:
        model_path = Path(directory) / "intent-bundle.joblib"
        joblib.dump(bundle, model_path, compress=0)
        model_size = model_path.stat().st_size
        child = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--load-probe", str(model_path)],
            capture_output=True, text=True, check=True,
        )
        child_load = json.loads(child.stdout.strip().splitlines()[-1])

    report = {
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "scikit_learn": sklearn.__version__, "numpy": np.__version__,
                        "threadpool_limit": 1},
        "scope": "single-process in-memory classifier; excludes HTTP/network latency and concurrent server load",
        "fit": {"seconds": fit_seconds, "rss_before_bytes": before_fit,
                "rss_after_bytes": after_fit,
                "rss_delta_bytes": after_fit["rss_current_bytes"] - before_fit["rss_current_bytes"]},
        "model": {"name": bundle.model_name, "joblib_uncompressed_bytes": model_size},
        "bitext_split_sha256": {name: sha256(data_dir / f"{name}.csv")
                                for name in ("train", "calibration", "val")},
        "fresh_process_load_probe": child_load,
        "classify_text_multi_single_request": latency_summary,
        "sustained_sequential_classify_text_multi": sustained_summary,
        "batched_model_predict_and_similarity": batch_summary,
    }
    out = ROOT / "reports" / "router_resource_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(out), **report}, indent=2))


if __name__ == "__main__":
    main()
