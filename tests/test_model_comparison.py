from types import SimpleNamespace

import numpy as np

from scripts.compare_intent_models import FIELDS, _joint_predict
from support_router.models import make_model
from support_router.taxonomy import CATEGORIES, INTENTS


def test_joint_two_head_reconciliation_uses_taxonomy_parent():
    intent_probabilities = np.zeros((1, len(INTENTS)))
    intent_probabilities[0, INTENTS.index("recover_password")] = 0.6
    intent_probabilities[0, INTENTS.index("cancel_order")] = 0.4
    category_probabilities = np.zeros((1, len(CATEGORIES)))
    category_probabilities[0, CATEGORIES.index("ACCOUNT")] = 0.05
    category_probabilities[0, CATEGORIES.index("ORDER")] = 0.95
    model = SimpleNamespace(
        named_steps={
            "classifier": SimpleNamespace(estimators_=[
                SimpleNamespace(classes_=np.asarray(INTENTS)),
                SimpleNamespace(classes_=np.asarray(CATEGORIES)),
            ]),
        },
        predict_proba=lambda _: [intent_probabilities, category_probabilities],
    )

    assert _joint_predict(model, ["example"]) == ["cancel_order"]


def test_model_comparison_schema_covers_requested_and_unavailable_slices():
    required = {
        "model_name", "architecture", "representation", "training_data", "split_strategy",
        "intent_accuracy", "intent_macro_f1", "intent_weighted_f1", "category_accuracy",
        "category_macro_f1", "hierarchical_exact_match", "parent_child_consistency",
        "natural_accuracy", "natural_macro_f1", "no_keywords_accuracy", "no_keywords_macro_f1",
        "training_time", "inference_latency", "memory_usage", "model_size", "experiment_id",
    }
    assert required <= set(FIELDS)


def test_character_only_linear_svc_uses_character_ngrams():
    model = make_model("linsvc_char_C1")

    vectorizer = model.named_steps["features"]
    assert vectorizer.analyzer == "char_wb"
    assert vectorizer.ngram_range == (3, 5)
