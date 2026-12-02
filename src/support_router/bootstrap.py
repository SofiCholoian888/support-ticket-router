"""Cluster bootstrap for fixed-split intent model comparisons."""

from __future__ import annotations

import numpy as np


def paired_group_bootstrap(
    y_true,
    predictions,
    groups,
    labels,
    reference_model,
    replicates=1000,
    seed=42,
):
    """Return point scores and paired percentile intervals, resampling whole groups."""
    y_true = np.asarray(y_true, dtype=object)
    groups = np.asarray(groups, dtype=object)
    labels = list(labels)
    if not len(y_true) or len(y_true) != len(groups):
        raise ValueError("Truth and groups must have the same non-zero length")
    if replicates < 1 or not labels or reference_model not in predictions:
        raise ValueError("Bootstrap needs labels, replicates, and a reference prediction")

    label_index = {label: index for index, label in enumerate(labels)}
    if set(y_true) - set(labels):
        raise ValueError("Truth contains labels outside the declared label set")
    true_index = np.asarray([label_index[value] for value in y_true], dtype=np.int64)
    model_indices = {}
    for name, values in predictions.items():
        values = np.asarray(values, dtype=object)
        if len(values) != len(y_true) or set(values) - set(labels):
            raise ValueError(f"Predictions for {name} do not match the truth/label set")
        model_indices[name] = np.asarray([label_index[value] for value in values], dtype=np.int64)

    unique_groups, group_index = np.unique(groups, return_inverse=True)
    if len(unique_groups) < 2:
        raise ValueError("Cluster bootstrap requires at least two distinct groups")
    rng = np.random.default_rng(seed)
    model_names = list(model_indices)
    macro_scores = {name: np.empty(replicates) for name in model_names}
    accuracy_scores = {name: np.empty(replicates) for name in model_names}
    point_macro = {}
    point_accuracy = {}
    n_labels = len(labels)

    def score(predicted_index, weights):
        flat = true_index * n_labels + predicted_index
        matrix = np.bincount(flat, weights=weights, minlength=n_labels * n_labels).reshape(
            n_labels, n_labels
        )
        true_positive = np.diag(matrix)
        denominator = 2 * true_positive + matrix.sum(axis=0) - true_positive + matrix.sum(axis=1) - true_positive
        class_f1 = np.divide(
            2 * true_positive,
            denominator,
            out=np.zeros(n_labels, dtype=float),
            where=denominator > 0,
        )
        total = matrix.sum()
        return float(class_f1.mean()), float(true_positive.sum() / total)

    for name, predicted_index in model_indices.items():
        macro, accuracy = score(predicted_index, np.ones(len(y_true)))
        point_macro[name] = macro
        point_accuracy[name] = accuracy

    for replicate in range(replicates):
        sampled_groups = rng.integers(0, len(unique_groups), size=len(unique_groups))
        group_weights = np.bincount(sampled_groups, minlength=len(unique_groups))
        row_weights = group_weights[group_index]
        for name, predicted_index in model_indices.items():
            macro_scores[name][replicate], accuracy_scores[name][replicate] = score(
                predicted_index, row_weights
            )

    reference_scores = macro_scores[reference_model]
    output = []
    for name in model_names:
        delta = macro_scores[name] - reference_scores
        output.append(
            {
                "model_name": name,
                "intent_macro_f1": float(point_macro[name]),
                "macro_f1_ci_low": float(np.quantile(macro_scores[name], 0.025)),
                "macro_f1_ci_high": float(np.quantile(macro_scores[name], 0.975)),
                "intent_accuracy": float(point_accuracy[name]),
                "accuracy_ci_low": float(np.quantile(accuracy_scores[name], 0.025)),
                "accuracy_ci_high": float(np.quantile(accuracy_scores[name], 0.975)),
                "delta_macro_f1_vs_reference": float(point_macro[name] - point_macro[reference_model]),
                "paired_delta_ci_low": float(np.quantile(delta, 0.025)),
                "paired_delta_ci_high": float(np.quantile(delta, 0.975)),
                "reference_model": reference_model,
                "bootstrap_replicates": replicates,
                "validation_groups": len(unique_groups),
            }
        )
    return output
