"""Hierarchical text-to-intent classification using the original Bitext taxonomy."""

from .artifacts import load_bundle, save_bundle
from .classification import classify_batch, classify_text, classify_text_multi
from .config import PREPROCESS_VERSION, SCHEMA_VERSION, SEED, VERSION
from .data import assert_split_integrity, clean_frame, lexical_groups, make_splits
from .evaluation import hierarchical_metrics
from .models import CONFIG_NAMES, IntentClassifierBundle, fit_calibrated_bundle, fit_model, make_model
from .paths import models_dir, project_root
from .taxonomy import (
    CATEGORIES,
    CATEGORY_TO_INTENTS,
    DATASET_HASH,
    DATASET_ID,
    INTENTS,
    INTENT_TO_CATEGORY,
    TAXONOMY_VERSION,
)
from .text import preprocess, preprocess_batch

__version__ = VERSION

__all__ = [
    "VERSION",
    "SCHEMA_VERSION",
    "PREPROCESS_VERSION",
    "SEED",
    "CATEGORIES",
    "INTENTS",
    "INTENT_TO_CATEGORY",
    "CATEGORY_TO_INTENTS",
    "DATASET_ID",
    "DATASET_HASH",
    "TAXONOMY_VERSION",
    "preprocess",
    "preprocess_batch",
    "clean_frame",
    "lexical_groups",
    "make_splits",
    "assert_split_integrity",
    "make_model",
    "fit_model",
    "fit_calibrated_bundle",
    "IntentClassifierBundle",
    "CONFIG_NAMES",
    "models_dir",
    "project_root",
    "classify_text",
    "classify_text_multi",
    "classify_batch",
    "hierarchical_metrics",
    "save_bundle",
    "load_bundle",
]
