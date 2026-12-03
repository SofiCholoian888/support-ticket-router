from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.compare_intent_models import FIELDS, _joint_predict, _result_row, write_csv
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


def test_comparison_writes_per_intent_validation_metrics(tmp_path):
    train = pd.DataFrame({"intent": ["recover_password"], "text": ["password"], "category": ["ACCOUNT"]})
    validation = pd.DataFrame({
        "intent": ["recover_password", "cancel_order"],
        "text": ["password", "cancel"],
        "category": ["ACCOUNT", "ORDER"],
        "group": ["g1", "g2"],
    })
    manifest = {
        "grouping": {"method": "test_groups", "views": {}},
        "splits": {"train": {"sha256": "train"}, "val": {"sha256": "validation"}},
    }
    row = _result_row(
        name="test_model", architecture="direct_intent", representation="word",
        train=train, validation=validation, predictions=["recover_password", "change_order"],
        training_seconds=1.0, latency=(0.1, 0.2), model_size=100, manifest=manifest,
    )

    write_csv(tmp_path / "intent_model_comparison.csv", [row])

    output = pd.read_csv(tmp_path / "intent_per_class_validation.csv")
    assert len(output) == len(INTENTS)
    assert set(output["model_name"]) == {"test_model"}
    assert set(output["evaluation_status"]) == {"completed_validation"}

def test_semantic_latency_predict_uses_uncached_encoder(monkeypatch):
    from scripts import compare_intent_models

    seen = []
    monkeypatch.setattr(
        compare_intent_models,
        "encode_uncached",
        lambda texts, directory: (seen.extend(texts), np.ones((len(texts), 384)))[1],
    )
    model = SimpleNamespace(
        named_steps={
            "preprocess": SimpleNamespace(transform=lambda texts: [f"clean:{text}" for text in texts]),
            "clf": SimpleNamespace(predict=lambda embeddings: np.asarray(["recover_password"])),
        },
    )

    assert compare_intent_models._semantic_predict_uncached(model, "forgot password") == "recover_password"
    assert seen == ["clean:forgot password"]


def test_semantic_model_size_includes_runtime_assets(tmp_path, monkeypatch):
    from scripts import compare_intent_models

    monkeypatch.setattr(compare_intent_models, "encoder_dir", lambda: tmp_path)
    (tmp_path / "encoder_manifest.json").write_bytes(b"manifest")
    (tmp_path / "model.onnx").write_bytes(b"onnx")
    (tmp_path / "tokenizer.json").write_bytes(b"tokenizer")
    model = {"candidate": "intent"}

    base_size = compare_intent_models._serialized_size_bytes(model)
    full_size = compare_intent_models._serialized_size_bytes(model, include_encoder=True)

    assert full_size == base_size + len(b"manifest") + len(b"onnx") + len(b"tokenizer")


def test_frozen_sentence_encoder_can_skip_persistent_vector_cache(monkeypatch):
    from support_router import semantic_encoder

    calls = []
    monkeypatch.setattr(
        semantic_encoder,
        "encode_uncached",
        lambda texts, directory=None: (calls.extend(texts), np.ones((len(texts), 384)))[1],
    )
    encoder = semantic_encoder.FrozenSentenceEncoder(cache_results=False)

    result = encoder.transform(["support request"])

    assert result.shape == (1, 384)
    assert calls == ["support request"]




def test_training_can_encode_after_serving_cache_was_cleared(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from support_router import semantic_encoder

    tokenizer = SimpleNamespace(encode=lambda text: text)
    directory = str(tmp_path.resolve())
    monkeypatch.setattr(semantic_encoder, "_ENGINES", {directory: (object(), tokenizer)})
    monkeypatch.setattr(semantic_encoder, "_VECTORS", {directory: {"old": np.ones(384)}})
    monkeypatch.setattr(semantic_encoder, "_vector", lambda tokens, session: np.ones(384))
    semantic_encoder.clear_embedding_cache()

    assert semantic_encoder.encode(["new training example"], tmp_path).shape == (1, 384)


def test_domain_calibration_cannot_sharpen_original_temperature(monkeypatch):
    from types import SimpleNamespace

    from support_router import models

    base = SimpleNamespace(classes_=np.array(["a", "b"]), decision_function=lambda texts: np.ones((len(texts), 2)))
    data = SimpleNamespace(text=np.array(["ticket"]), intent=["a"])
    bundle = SimpleNamespace(base_model=base, model=models.TemperatureProbabilityModel(base, 0.2),
                             classes_=base.classes_)
    monkeypatch.setattr(models, "fit_temperature", lambda *args: 0.05)

    assert models.calibrate_on_domain(bundle, data) == (0.05, 0.2)
    assert bundle.model.temperature == 0.2
