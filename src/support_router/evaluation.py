"""Metrics for original Bitext intent and derived category predictions."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss

from .models import checked_proba
from .taxonomy import (
    CATEGORIES,
    INTENT_TO_CATEGORY,
    INTENTS,
    aggregate_category_probabilities,
    category_for_intent,
)


def classification_metrics(y_true, y_pred, labels=INTENTS):
    y_true, y_pred = list(y_true), list(y_pred)
    labels = list(labels)
    if set(y_true) - set(INTENTS) or set(y_pred) - set(INTENTS):
        raise ValueError("Evaluation labels must be original Bitext intents")
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Truth and prediction must have the same non-zero length")
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "errors": int(np.sum(np.asarray(y_true) != np.asarray(y_pred))),
        "labels": labels,
        "per_intent": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def hierarchical_metrics(y_true_intents, y_pred_intents):
    y_true_intents, y_pred_intents = list(y_true_intents), list(y_pred_intents)
    if len(y_true_intents) != len(y_pred_intents) or not y_true_intents:
        raise ValueError("Truth and prediction must have the same non-zero length")
    for intent in y_true_intents + y_pred_intents:
        if intent not in INTENT_TO_CATEGORY:
            raise ValueError(f"Unknown Bitext intent: {intent}")
    true_categories = [category_for_intent(intent) for intent in y_true_intents]
    predicted_categories = [category_for_intent(intent) for intent in y_pred_intents]
    return {
        "intent": classification_metrics(y_true_intents, y_pred_intents),
        "category": {
            "n": len(true_categories),
            "accuracy": float(accuracy_score(true_categories, predicted_categories)),
            "macro_f1": float(f1_score(
                true_categories, predicted_categories, labels=CATEGORIES, average="macro", zero_division=0
            )),
            "weighted_f1": float(f1_score(
                true_categories, predicted_categories, labels=CATEGORIES, average="weighted", zero_division=0
            )),
            "labels": list(CATEGORIES),
        },
        "hierarchical_exact_match": float(np.mean(np.asarray(y_true_intents) == np.asarray(y_pred_intents))),
        "parent_child_consistency": 1.0,
    }


def category_probability_matrix(intent_probabilities, classes):
    classes = [str(label) for label in classes]
    if len(classes) != len(INTENTS) or set(classes) != set(INTENTS):
        raise ValueError("Probability model must contain all 27 Bitext intents")
    probabilities = np.asarray(intent_probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("Intent probabilities must be a 2D matrix with one column per intent")
    category_probabilities = np.asarray([
        list(aggregate_category_probabilities({label: float(row[i]) for i, label in enumerate(classes)}).values())
        for row in probabilities
    ], dtype=float).reshape(-1, len(CATEGORIES))
    # Bucket sums can drift by a few ulps; restore the probability simplex before scoring.
    return category_probabilities / category_probabilities.sum(axis=1, keepdims=True)


def calibration_diagnostics(model, frame, bins=10):
    """Summarize multiclass intent and taxonomy-summed category calibration."""
    if bins < 1:
        raise ValueError("bins must be positive")
    probabilities = checked_proba(model, frame.text.tolist())
    classes = [str(label) for label in model.classes_]
    predicted_indices = probabilities.argmax(axis=1)
    truth_indices = np.asarray([classes.index(label) for label in frame.intent], dtype=int)
    confidence = probabilities.max(axis=1)
    correct = (predicted_indices == truth_indices).astype(float)
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    reliability = []
    for index in range(bins):
        mask = (confidence >= boundaries[index]) & (
            confidence <= boundaries[index + 1] if index == bins - 1 else confidence < boundaries[index + 1]
        )
        if mask.any():
            reliability.append({
                "low": float(boundaries[index]),
                "high": float(boundaries[index + 1]),
                "n": int(mask.sum()),
                "confidence": float(confidence[mask].mean()),
                "accuracy": float(correct[mask].mean()),
            })
    category_probs = category_probability_matrix(probabilities, classes)
    category_labels = list(CATEGORIES)
    category_index = {category: i for i, category in enumerate(category_labels)}
    category_truth = np.zeros_like(category_probs)
    for row, category in enumerate(frame.category):
        category_truth[row, category_index[category]] = 1.0
    return {
        "n": len(frame),
        "intent_log_loss": float(log_loss(frame.intent, probabilities, labels=classes)),
        "intent_multiclass_brier": float(np.mean(np.sum((probabilities - np.eye(len(classes))[truth_indices]) ** 2, axis=1))),
        "intent_ece_top_label": float(sum(
            item["n"] * abs(item["confidence"] - item["accuracy"]) for item in reliability
        ) / len(frame)),
        "intent_reliability_bins": reliability,
        "category_log_loss": float(log_loss(
            frame.category, category_probs, labels=category_labels
        )),
        "category_multiclass_brier": float(np.mean(np.sum((category_probs - category_truth) ** 2, axis=1))),
        "category_probability_source": "sum of child intent probabilities; category calibration is reported separately",
    }


def wilson_upper(errors, n, z=1.959963984540054):
    if n <= 0:
        return None
    p = errors / n
    denominator = 1 + z * z / n
    center = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (center + spread) / denominator)
