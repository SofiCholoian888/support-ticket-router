"""Small metrics for multi-intent robustness diagnostics."""


def intent_set_metrics(expected_sets, predicted_sets):
    """Compute exact-set accuracy and micro precision/recall for intent sets."""
    expected_sets = [set(row) for row in expected_sets]
    predicted_sets = [set(row) for row in predicted_sets]
    if not expected_sets or len(expected_sets) != len(predicted_sets):
        raise ValueError("Expected and predicted intent sets must have the same non-zero length")

    true_positive = false_positive = false_negative = exact = 0
    for expected, predicted in zip(expected_sets, predicted_sets, strict=True):
        true_positive += len(expected & predicted)
        false_positive += len(predicted - expected)
        false_negative += len(expected - predicted)
        exact += expected == predicted

    return {
        "n": len(expected_sets),
        "exact": exact,
        "exact_match": exact / len(expected_sets),
        "intent_micro_precision": true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0,
        "intent_micro_recall": true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0,
    }
