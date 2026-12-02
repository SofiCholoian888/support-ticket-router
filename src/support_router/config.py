"""Shared non-taxonomic application settings."""
from __future__ import annotations

from .taxonomy import CATEGORIES, INTENTS, TAXONOMY_VERSION


VERSION = "4.0.0"
SCHEMA_VERSION = "4.0"
PREPROCESS_VERSION = "2.0-negation-placeholders"
SEED = 42
MAX_TEXT_CHARS = 5000

# Bitext generation annotations; these describe wording variants, not model labels.
LINGUISTIC_FLAGS = {
    "B": "Basic syntactic structure",
    "S": "Syntactic structure",
    "L": "Lexical variation (synonyms)",
    "M": "Morphological variation (plurals, tenses)",
    "I": "Interrogative structure",
    "C": "Complex/Coordinated syntactic structure",
    "P": "Politeness variation",
    "Q": "Colloquial variation",
    "W": "Offensive language",
    "E": "Expanded abbreviations",
    "D": "Indirect speech",
    "Z": "Noise (spelling, punctuation)",
}
