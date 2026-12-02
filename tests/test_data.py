import csv
from pathlib import Path

import pandas as pd

from support_router.data import clean_frame
from support_router.taxonomy import CATEGORIES, DATASET_HASH, INTENT_TO_CATEGORY, INTENTS
from support_router.utils import sha256_file

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/20000-Utterances-Training-dataset-for-chatbots-virtual-assistant-Bitext-sample.csv"


def test_source_dataset_identity_and_label_space():
    assert sha256_file(RAW) == DATASET_HASH
    raw = pd.read_csv(RAW, keep_default_na=False)
    assert len(raw) == 21_534
    frame, short, info = clean_frame(raw)
    assert len(frame) == 19_700
    assert set(frame.intent) == set(INTENTS)
    assert set(frame.category) == set(CATEGORIES)
    assert len(short) == info["short_rows_retained"]
    assert info["deduplicated_rows"] == 1_834


def test_multi_intent_examples_use_only_original_bitext_intents():
    path = ROOT / "data/eval/independent_multi.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    for row in rows:
        intents = row["expected_intents"].split()
        categories = row["expected_categories"].split()
        assert len(intents) >= 2
        assert set(intents) <= set(INTENTS)
        assert len(set(intents)) == len(intents)
        assert categories == [INTENT_TO_CATEGORY[intent] for intent in intents]
        assert row["source_type"] == "author_written"
        assert row["split"] == "post_selection_development"
        assert "pending_independent_review" in row["annotation_status"]

