# BANKING77 external locked evaluation protocol

## Registration state

This protocol and the class mapping are registered on `codex/router-review-fixes` before the BANKING77 test CSV is opened. The upstream test split is public, so this is an operationally locked, one-use evaluation, not a hidden or blind test. After its first evaluation, the split may not be used to change mappings, thresholds, model selection, or cascade rules.

## Source and scope

Use PolyAI's English BANKING77, pinned to upstream commit `57ec275d8078af65b7731c2a98be812d844a6d6b`, from `banking_data/train.csv` and `banking_data/test.csv`. The source describes 13,083 online-banking customer queries across 77 intents, with 10,003 train and 3,080 test examples. The dataset card declares expert-generated labels and CC BY 4.0. Include attribution in any redistribution. The benchmark is a domain-shift challenge for the Bitext customer-support router; its banking domain does not represent real traffic for the project's retail/support categories.

## Annotation

The original BANKING77 labels are retained as provided. A single annotator mapped label definitions to the original 27 Bitext intents using the registry; labels with no defensible equivalent remain `OOD`. The CSV records a rationale for every one of the 77 source labels. This mapping is not independently adjudicated and is exploratory until reviewed by a second annotator. Do not reinterpret `OOD` as a new taxonomy intent.

## Frozen models and policy

- Primary: `linsvc_char_C1`, trained on the registered Bitext train split and calibrated on its calibration split.
- Candidate accept policy: confidence >= 0.88, top-two margin >= 0.80, and training-similarity >= 0.475.
- Candidate hybrid: route to the frozen MiniLM semantic SVC when primary confidence < 0.90 or top-two margin < 0.90; otherwise retain the primary prediction.
- These constants were selected/evaluated only on the previously used Bitext validation split. That split is post-selection; it does not establish production validity. No parameter may be changed after the external test is opened.
- The threshold candidate accepted 2,378/2,411 validation examples with zero observed errors. This is an empirical development observation and likely optimistic due prior model selection.

Frozen input fingerprints, recorded before scoring: mapping CSV SHA-256 `90a32b26a2ec1a36f3ddfc5c1342d5d46f66f80d668153eefdbedbfd8c9e104f55`; source test file Git blob SHA `799687a8367359432985b8b13d85a2baf73f92dd`; LF-normalized local copy SHA-256 `bb9b6db30293f59ae5fe670cde2db9f852efd318c8957054b445d1bcbbed8a0b3` (236,881 bytes; expected 3,080 rows).

## Locked evaluation procedure

1. Verify the pinned upstream revision and source-file SHA-256.
2. Read the test rows only after this commit exists; never train or calibrate on them.
3. Apply the frozen 77-label mapping. Exclude ambiguous/OOD rows from closed-set intent F1 but count them in OOD acceptance metrics.
4. Report sample counts per original and mapped label, mapped-intent accuracy/macro-F1, category accuracy, OOD/ambiguous false acceptance and recall, selective risk/coverage, and cascade corrections/regressions.
5. Do not change thresholds or mapping after observing results. Any later iteration is a new post-selection benchmark and requires a different external split.

## Limits

BANKING77's test is publicly labeled and the mapping is single-annotator. Results can falsify a policy under this domain shift, but they cannot certify production performance or substitute for two-person adjudication and consented customer messages. Fine-tuned transformer evaluation must use the same Bitext train/calibration/validation rows and the same locked external test, with its model revision and training recipe pinned before the test is read.
