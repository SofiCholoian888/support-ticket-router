import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from support_router.rules import detect_signals
from support_router.text import parse_linguistic_flags, preprocess


@pytest.mark.parametrize("text,expected", [
    ("Ask <Order Number> for help", "ask for help"),
    ("Ask {{Order Number}} for help", "ask for help"),
    (" I can't\n log in ", "i can not log in"),
    ("I won’t pay", "i will not pay"),
    (None, ""),
    (123, ""),
])
def test_preprocessing_is_stable_and_preserves_negation(text, expected):
    assert preprocess(text) == expected
    assert preprocess(expected) == expected


def test_negation_produces_distinct_model_features():
    analyzer = TfidfVectorizer(preprocessor=preprocess, lowercase=False,
                               ngram_range=(1, 2)).build_analyzer()
    assert analyzer("I can log in") != analyzer("I can't log in")
    assert "not" in analyzer("I can't log in")


def test_generation_flags_are_parsed_without_changing_taxonomy():
    assert parse_linguistic_flags("BLSZ") == ("B", "L", "S", "Z")
    assert parse_linguistic_flags("unknown") == ("K", "N", "O", "U", "W")


def test_risk_and_input_checks_are_independent_signal_sets():
    threat = detect_signals("I will kill you")
    assert "POSSIBLE_THREAT" in threat["risk_flags"]
    unsupported = detect_signals("Где мой заказ?")
    assert "POSSIBLY_UNSUPPORTED_LANGUAGE" in unsupported["input_reasons"]
