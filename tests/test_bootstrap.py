import pytest

from support_router.bootstrap import paired_group_bootstrap


def test_group_bootstrap_is_paired_and_reproducible():
    kwargs = {
        "y_true": ["a", "a", "b"],
        "predictions": {"perfect": ["a", "a", "b"], "majority": ["a", "a", "a"]},
        "groups": ["g1", "g1", "g2"],
        "labels": ["a", "b"],
        "reference_model": "perfect",
        "replicates": 100,
        "seed": 7,
    }

    results = paired_group_bootstrap(**kwargs)
    assert results == paired_group_bootstrap(**kwargs)
    by_name = {row["model_name"]: row for row in results}
    assert by_name["perfect"]["intent_macro_f1"] == 1.0
    assert by_name["perfect"]["intent_accuracy"] == 1.0
    assert by_name["majority"]["intent_macro_f1"] == pytest.approx(0.4)
    assert by_name["majority"]["delta_macro_f1_vs_reference"] == pytest.approx(-0.6)
    assert by_name["majority"]["paired_delta_ci_low"] <= -0.6
    assert by_name["majority"]["paired_delta_ci_high"] >= -0.6


def test_group_bootstrap_rejects_bad_inputs():
    with pytest.raises(ValueError, match="non-zero length"):
        paired_group_bootstrap([], {}, [], ["a"], "ref")
    with pytest.raises(ValueError, match="distinct groups"):
        paired_group_bootstrap(["a", "a"], {"ref": ["a", "a"]}, ["g", "g"], ["a"], "ref")
