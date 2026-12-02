"""Compare raw margin softmax, Platt, isotonic, and temperature calibration.

Fits the selected char TF-IDF + LinearSVC candidate on train, fits calibrators
on calibration, and reports diagnostics on validation. The blind test is never
opened by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from threadpoolctl import threadpool_limits

from support_router.evaluation import calibration_diagnostics, hierarchical_metrics
from support_router.models import fit_model
from support_router.paths import project_root
from support_router.taxonomy import DATASET_HASH, INTENTS, category_for_intent
from support_router.utils import sha256_file

ROLES = ("train", "calibration", "val")
MODEL_NAME = "linsvc_char_C1"
FIELDS = (
    "method", "base_model", "dataset_sha256", "train_sha256",
    "calibration_sha256", "validation_sha256", "train_rows",
    "calibration_rows", "validation_rows", "temperature",
    "intent_accuracy", "intent_macro_f1", "intent_weighted_f1",
    "intent_log_loss", "intent_multiclass_brier", "intent_ece_top_label",
    "category_accuracy", "category_macro_f1", "category_log_loss",
    "category_multiclass_brier",
)


class TemperatureProbabilityModel:
    """Expose softmax probabilities from a frozen multiclass margin model."""

    def __init__(self, base_model, temperature: float):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.base_model = base_model
        self.temperature = float(temperature)
        self.classes_ = np.asarray(base_model.classes_)

    def predict_proba(self, texts):
        scores = np.asarray(self.base_model.decision_function(list(texts)), dtype=float)
        if scores.ndim != 2 or scores.shape[1] != len(self.classes_):
            raise ValueError("Expected one decision score column per intent")
        if not np.isfinite(scores).all():
            raise ValueError("Decision scores must be finite")
        return softmax(scores / self.temperature, axis=1)


def _nll(scores: np.ndarray, indices: np.ndarray, temperature: float) -> float:
    probabilities = softmax(scores / temperature, axis=1)
    chosen = probabilities[np.arange(len(indices)), indices]
    return float(-np.log(np.clip(chosen, 1e-15, 1.0)).mean())


def fit_temperature(scores, labels, classes) -> float:
    """Fit one positive scalar on calibration margins by multiclass log loss."""
    scores = np.asarray(scores, dtype=float)
    classes = list(map(str, classes))
    labels = list(map(str, labels))
    if scores.ndim != 2 or scores.shape != (len(labels), len(classes)):
        raise ValueError("Scores must have shape (n_examples, n_classes)")
    if not len(labels) or not np.isfinite(scores).all():
        raise ValueError("Temperature fitting requires finite non-empty scores")
    index = {label: i for i, label in enumerate(classes)}
    if set(labels) - set(index):
        raise ValueError("Calibration labels must be present in model classes")
    y = np.asarray([index[label] for label in labels], dtype=int)
    result = minimize_scalar(
        lambda log_temperature: _nll(scores, y, math.exp(log_temperature)),
        bounds=(math.log(0.05), math.log(20.0)),
        method="bounded",
        options={"xatol": 1e-7},
    )
    if not result.success or not math.isfinite(float(result.fun)):
        raise RuntimeError("Temperature optimization did not converge")
    return float(math.exp(result.x))


def load_splits(processed: Path):
    """Read and verify only train, calibration, and validation files."""
    manifest_path = processed / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_sha256") != DATASET_HASH:
        raise ValueError("Split manifest dataset hash does not match the registered Bitext source")

    frames = {}
    hashes = {}
    for role in ROLES:
        path = processed / f"{role}.csv"
        expected = manifest.get("splits", {}).get(role, {}).get("sha256")
        actual = sha256_file(path)
        if not expected or actual != expected:
            raise ValueError(f"{role} split hash does not match the manifest")
        frame = pd.read_csv(path, keep_default_na=False)
        required = {"text", "intent", "category", "group"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{role} split is missing required columns")
        if set(frame.intent) != set(INTENTS):
            raise ValueError(f"{role} split must contain all 27 Bitext intents")
        if any(category_for_intent(intent) != category for intent, category in zip(frame.intent, frame.category, strict=True)):
            raise ValueError(f"{role} split contains a category inconsistent with its intent")
        frames[role] = frame
        hashes[role] = actual

    groups = {role: set(frame.group) for role, frame in frames.items()}
    for i, left in enumerate(ROLES):
        for right in ROLES[i + 1:]:
            if groups[left] & groups[right]:
                raise ValueError(f"{left} and {right} group IDs overlap")
    return frames, hashes


def _fit_probability_models(training, calibration):
    base = fit_model(MODEL_NAME, training)
    calibration_text = calibration.text.tolist()
    calibration_labels = calibration.intent.tolist()
    scores = np.asarray(base.decision_function(calibration_text), dtype=float)
    temperature = fit_temperature(scores, calibration_labels, base.classes_)

    probability_models = {
        "raw_margin_softmax": TemperatureProbabilityModel(base, 1.0),
        "temperature": TemperatureProbabilityModel(base, temperature),
    }
    with threadpool_limits(limits=1):
        for method, name in (("sigmoid", "platt_sigmoid"), ("isotonic", "isotonic")):
            calibrated = CalibratedClassifierCV(
                FrozenEstimator(base),
                method=method,
                ensemble="auto",
            )
            calibrated.fit(calibration_text, calibration_labels)
            probability_models[name] = calibrated
    return probability_models, temperature


def evaluate_calibrators(frames, hashes):
    training, calibration, validation = (frames[role] for role in ROLES)
    models, temperature = _fit_probability_models(training, calibration)
    rows = []
    reliability = {}
    for method, model in models.items():
        probabilities = np.asarray(model.predict_proba(validation.text.tolist()), dtype=float)
        labels = [str(label) for label in model.classes_]
        predictions = np.asarray(model.classes_)[probabilities.argmax(axis=1)].tolist()
        hierarchical = hierarchical_metrics(validation.intent.tolist(), predictions)
        diagnostics = calibration_diagnostics(model, validation)
        rows.append({
            "method": method,
            "base_model": MODEL_NAME,
            "dataset_sha256": DATASET_HASH,
            "train_sha256": hashes["train"],
            "calibration_sha256": hashes["calibration"],
            "validation_sha256": hashes["val"],
            "train_rows": len(training),
            "calibration_rows": len(calibration),
            "validation_rows": len(validation),
            "temperature": temperature if method == "temperature" else (1.0 if method == "raw_margin_softmax" else ""),
            "intent_accuracy": hierarchical["intent"]["accuracy"],
            "intent_macro_f1": hierarchical["intent"]["macro_f1"],
            "intent_weighted_f1": hierarchical["intent"]["weighted_f1"],
            "intent_log_loss": diagnostics["intent_log_loss"],
            "intent_multiclass_brier": diagnostics["intent_multiclass_brier"],
            "intent_ece_top_label": diagnostics["intent_ece_top_label"],
            "category_accuracy": hierarchical["category"]["accuracy"],
            "category_macro_f1": hierarchical["category"]["macro_f1"],
            "category_log_loss": diagnostics["category_log_loss"],
            "category_multiclass_brier": diagnostics["category_multiclass_brier"],
        })
        reliability[method] = diagnostics["intent_reliability_bins"]
        if len(labels) != len(INTENTS) or set(labels) != set(INTENTS):
            raise ValueError("Calibrator changed the registered intent class set")
    return rows, reliability, temperature


def render_report(rows, reliability, temperature):
    table = [
        "| Метод | Intent NLL ↓ | Intent Brier ↓ | Top-label ECE ↓ | Intent macro-F1 | Category NLL ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        table.append(
            f"| {row['method']} | {row['intent_log_loss']:.6f} | "
            f"{row['intent_multiclass_brier']:.6f} | {row['intent_ece_top_label']:.6f} | "
            f"{row['intent_macro_f1']:.6f} | {row['category_log_loss']:.6f} |"
        )
    lines = [
        "# Калибровка вероятностей интентов",
        "",
        f"Базовая модель: {MODEL_NAME}. Она обучается только на train ({rows[0]['train_rows']} строк).",
        f"Platt sigmoid, isotonic и temperature подгоняются только на calibration ({rows[0]['calibration_rows']} строк); temperature для margin softmax = {temperature:.6f}.",
        f"Сравнение считается на validation ({rows[0]['validation_rows']} строк). CSV содержит SHA-256 трёх split-файлов и исходного Bitext CSV.",
        "Скрипт читает только train, calibration и val. Файл test.csv и его метки не открываются.",
        "",
        "Raw margin softmax — нескалиброванная точка отсчёта, а не вероятностная модель. NLL, Brier и ECE меньше — лучше; macro-F1 включён для проверки, но не меняет правила выбора модели.",
        "",
        "## Результаты validation",
        "",
        *table,
        "",
        "Вероятности категории получены суммированием вероятностей дочерних интентов. Их качество оценивается отдельно; оно не предполагается автоматически откалиброванным.",
        "",
        "## Ограничения",
        "",
        "Это внутридатасетная проверка на синтетических шаблонных формулировках. Validation используется для сравнения методов и потому не является независимым locked test. Авторские OOD, risk и multi-intent примеры также post-selection. Порог автоматического принятия не выбран: API сохраняет MANUAL_REVIEW по умолчанию. Перед чтением blind test необходимо заморозить модель и политику.",
        "",
        "Reliability bins (top-label, validation):",
        "",
    ]
    for method, bins in reliability.items():
        lines.append(f"### {method}")
        lines.extend([
            "",
            "| Нижняя граница | Верхняя граница | n | Средняя confidence | Accuracy |",
            "|---:|---:|---:|---:|---:|",
        ])
        lines.extend(
            f"| {b['low']:.1f} | {b['high']:.1f} | {b['n']} | {b['confidence']:.6f} | {b['accuracy']:.6f} |"
            for b in bins
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=root / "data/processed/intent_v1")
    parser.add_argument("--csv-output", type=Path, default=root / "reports/intent_calibration_comparison.csv")
    parser.add_argument("--report-output", type=Path, default=root / "reports/intent_calibration.md")
    parser.add_argument("--print-report", action="store_true")
    args = parser.parse_args(argv)

    frames, hashes = load_splits(args.processed)
    rows, reliability, temperature = evaluate_calibrators(frames, hashes)
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = render_report(rows, reliability, temperature)
    args.report_output.write_text(report, encoding="utf-8")
    print(f"WROTE {args.csv_output}; methods={len(rows)}; blind test was not read")
    print(f"WROTE {args.report_output}")
    if args.print_report:
        print(report)


if __name__ == "__main__":
    main()
