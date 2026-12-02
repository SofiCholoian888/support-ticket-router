from types import SimpleNamespace

import numpy as np
import pytest

from support_router.artifacts import ARTIFACT_NAME, METADATA_NAME, load_bundle, save_bundle
from support_router.models import IntentClassifierBundle
from support_router.taxonomy import INTENTS


class ArtifactModel:
    classes_ = list(INTENTS)
    model_id = "artifact-test"

    def predict_proba(self, texts):
        row = np.full(len(INTENTS), 1 / len(INTENTS))
        return np.tile(row, (len(texts), 1))


def bundle():
    model = ArtifactModel()
    base = SimpleNamespace(named_steps={"clf": SimpleNamespace()})
    return IntentClassifierBundle(model=model, base_model=base, reference_matrix=None,
                                  model_name="test-model", model_id=model.model_id)


def test_artifact_round_trip_checks_taxonomy_and_code(tmp_path):
    saved, metadata = save_bundle(bundle(), tmp_path, test_metrics={"scope": "test"})
    assert saved.name == ARTIFACT_NAME
    assert (tmp_path / METADATA_NAME).is_file()
    loaded, loaded_metadata = load_bundle(tmp_path, trust_local_artifact=True)
    assert loaded.model_id == "artifact-test"
    assert loaded.classes_ == list(INTENTS)
    assert loaded_metadata["taxonomy_version"] == metadata["taxonomy_version"]
    assert loaded_metadata["target_column"] == "intent"


def test_untrusted_artifact_is_rejected_and_tampering_detected(tmp_path):
    with pytest.raises(PermissionError):
        load_bundle(tmp_path)
    save_bundle(bundle(), tmp_path)
    artifact = tmp_path / ARTIFACT_NAME
    artifact.write_bytes(artifact.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="SHA256"):
        load_bundle(tmp_path, trust_local_artifact=True)

