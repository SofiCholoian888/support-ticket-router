# Data leakage and split analysis

## Split design

The split builder removes duplicate normalized texts first, creates lexical connected components, then keeps each whole component in one partition. It searches 96 seeded group holdouts and chooses the split with best intent-count and size balance; the test set is held out before development and calibration splits. Grouping is a split-construction heuristic only and is not used as a model feature.

- Dataset SHA-256: `19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b`; taxonomy version: `bitext-sample-2020-v1`.
- Raw CSV SHA-256: `19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b`; split-manifest file SHA-256: `f9a3b8915401800e4ad2b97dbd0c1db2d7334ad771a42ad2be8e5456cc833efe`.
- Group method: `connected_components_char_wb_3_5_OR_word_1_2`; thresholds: {"char_wb_3_5": {"cosine_threshold": 0.85, "undirected_edges": 86116, "vocabulary": 14221}, "word_1_2": {"cosine_threshold": 0.9, "undirected_edges": 6147, "vocabulary": 7774}}.
- Groups: 3,646; largest group: 1,891 (9.60% of cleaned rows); median group size 1.0, p95 14.0.
- Groups spanning multiple intents: 14; groups spanning multiple categories: 1.
- Largest components can be chained collections of diverse phrases, not semantic-equivalence classes. The largest component is 1,891 rows; this risks over-grouping and uneven class distribution.

## Partitions

| Split | Rows | SHA-256 |
|---|---:|---|
| train | 11,749 | `afca20259836113a0fe5d8dd23f88431db9d880e575e622dc836ba6af1b547c8` |
| calibration | 2,418 | `cdc9f9f76696b3b7789383e5dacf457c601bc0c419dd774dd1b3d0a430397d8a` |
| val | 2,411 | `bbcc0a332778f671f61533bbb172b9fc5a341a48a013fc107e59addd14103a86` |
| test | 3,122 | `542f5ce1c84f4de7eff94a273723297a809409ddcaf194750517a0978c7af45d` |

Roles are declared in the manifest: train for fitting/model selection, calibration for sigmoid calibration, validation for development diagnostics, and test for a one-time in-corpus evaluation. The test set must not be used to tune thresholds or select a model.

## Overlap checks

| Pair | Normalized text overlap | Row ID overlap | Group overlap |
|---|---:|---:|---:|
| train ↔ calibration | 0 | 0 | 0 |
| train ↔ val | 0 | 0 | 0 |
| train ↔ test | 0 | 0 | 0 |
| calibration ↔ val | 0 | 0 | 0 |
| calibration ↔ test | 0 | 0 | 0 |
| val ↔ test | 0 | 0 | 0 |

All exact normalized-text, row-ID, and component-ID overlaps are zero: **True**. This is necessary but does not prove semantic independence.

## Residual lexical similarity

For each held-out row, the diagnostic reports its maximum cosine similarity to train using word 1–2-grams or character 3–5-grams. It is descriptive and does not move examples or tune the threshold.

| Held-out split | Rows | Mean max cosine | P95 | ≥0.85 | ≥0.90 |
|---|---:|---:|---:|---:|---:|
| calibration | 2,418 | 0.7747 | 0.8581 | 175 | 37 |
| val | 2,411 | 0.7753 | 0.8683 | 266 | 37 |
| test | 3,122 | 0.7778 | 0.8756 | 388 | 39 |

## Split strategy comparison and limitations

| Stratified random | Not selected for the primary split | It would allow close paraphrase/template families across train and held-out data. |
| Exact deduplication | Applied before grouping | Removes normalized-text duplicates; does not by itself prevent near-duplicate leakage. |
| Similarity-group split | Applied | Connected components over word 1–2-grams (threshold ≥0.90) OR character `char_wb` 3–5-grams (≥0.85). |
| Template-ID split | Not available | The source has no template identifiers; generation flags are not equivalent to template IDs. |

This is a leakage-control analysis, not a model-performance comparison between split strategies. Group construction sees the full unlabeled text corpus to keep similar examples together, so it is not a blind external evaluation. The corpus is synthetic and lacks template IDs; residual lexical similarity and semantic leakage cannot be ruled out. Independent benchmark results must be reported separately.
