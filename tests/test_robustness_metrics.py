import pytest

from support_router.robustness_metrics import intent_set_metrics


def test_intent_set_metrics_counts_exact_and_micro_scores():
    result = intent_set_metrics(
        [["a", "b"], ["a"], ["c"]],
        [["a"], ["a", "b"], ["c"]],
    )

    assert result == {
        "n": 3,
        "exact": 1,
        "exact_match": pytest.approx(1 / 3),
        "intent_micro_precision": pytest.approx(0.75),
        "intent_micro_recall": pytest.approx(0.75),
    }


def test_intent_set_metrics_handles_no_predictions():
    result = intent_set_metrics([["a"]], [[]])

    assert result["exact"] == 0
    assert result["intent_micro_precision"] == 0.0
    assert result["intent_micro_recall"] == 0.0


@pytest.mark.parametrize(
    ("expected", "predicted"),
    [([], []), ([["a"]], [])],
)
def test_intent_set_metrics_rejects_empty_or_mismatched_rows(expected, predicted):
    with pytest.raises(ValueError, match="same non-zero length"):
        intent_set_metrics(expected, predicted)
