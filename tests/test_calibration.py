from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts import evaluate_calibration
from support_router.evaluation import category_probability_matrix
from support_router.taxonomy import DATASET_HASH, INTENTS, category_for_intent
from support_router.utils import sha256_file


def test_temperature_fit_does_not_worsen_calibration_nll():
    scores = np.asarray([[3.0, 0.0], [0.0, 3.0], [2.0, 0.0], [0.0, 2.0]])
    labels = ["a", "b", "a", "b"]

    temperature = evaluate_calibration.fit_temperature(scores, labels, ["a", "b"])
    y = np.asarray([0, 1, 0, 1])

    assert 0.05 <= temperature <= 20.0
    assert evaluate_calibration._nll(scores, y, temperature) <= evaluate_calibration._nll(scores, y, 1.0)


def test_temperature_probability_model_is_stable_for_large_scores():
    classes = np.asarray(INTENTS)
    base = SimpleNamespace(
        classes_=classes,
        decision_function=lambda texts: np.tile(np.arange(len(classes), dtype=float) * 1000, (len(texts), 1)),
    )
    model = evaluate_calibration.TemperatureProbabilityModel(base, temperature=0.5)

    probabilities = model.predict_proba(["example"])

    assert probabilities.shape == (1, len(INTENTS))
    assert np.isfinite(probabilities).all()
    assert np.isclose(probabilities.sum(axis=1), 1.0).all()


def test_category_probability_matrix_normalizes_rounding_excess():
    first_intent = INTENTS[0]
    parent = category_for_intent(first_intent)
    sibling = next(intent for intent in INTENTS[1:] if category_for_intent(intent) == parent)
    probabilities = np.zeros((1, len(INTENTS)))
    probabilities[0, INTENTS.index(first_intent)] = 0.9999999999999999
    probabilities[0, INTENTS.index(sibling)] = 3e-16

    assert probabilities.sum(axis=1)[0] > 1.0

    category_probabilities = category_probability_matrix(probabilities, INTENTS)

    assert np.isfinite(category_probabilities).all()
    assert (category_probabilities >= 0.0).all()
    assert (category_probabilities <= 1.0).all()
    assert np.allclose(category_probabilities.sum(axis=1), 1.0)
    assert category_probabilities.max(axis=1)[0] == 1.0


def test_calibration_split_loader_never_reads_test_csv(tmp_path, monkeypatch):
    processed = Path(tmp_path)
    hashes = {}
    for role in evaluate_calibration.ROLES:
        frame = pd.DataFrame({
            "text": [f"{role} example {intent}" for intent in INTENTS],
            "intent": list(INTENTS),
            "category": [category_for_intent(intent) for intent in INTENTS],
            "group": [f"{role}-{intent}" for intent in INTENTS],
        })
        path = processed / f"{role}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        hashes[role] = sha256_file(path)

    (processed / "test.csv").write_text("should_not_be_read\n", encoding="utf-8")
    (processed / "split_manifest.json").write_text(
        json.dumps({
            "dataset_sha256": DATASET_HASH,
            "splits": {role: {"sha256": digest} for role, digest in hashes.items()},
        }),
        encoding="utf-8",
    )

    read_paths = []
    original_read_csv = pd.read_csv

    def tracking_read_csv(path, *args, **kwargs):
        read_paths.append(Path(path).name)
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(evaluate_calibration.pd, "read_csv", tracking_read_csv)

    frames, loaded_hashes = evaluate_calibration.load_splits(processed)

    assert set(frames) == {"train", "calibration", "val"}
    assert loaded_hashes == hashes
    assert set(read_paths) == {"train.csv", "calibration.csv", "val.csv"}
