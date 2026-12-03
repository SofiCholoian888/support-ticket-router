# Ecommerce external challenge protocol

## Purpose and status

This is a one-use, public-source challenge set for the existing 27-intent Bitext router. It tests ecommerce wording and open-set behavior; it does not replace the Bitext validation results or prove readiness for live customer traffic. The source publishes its rows, so the set is operationally locked rather than blind.

The earlier BANKING77 candidate was rejected before scoring because its card-banking domain did not fit this ecommerce support project. No model predictions were made on BANKING77; its draft annotation and protocol files were removed from the active branch.

The attached Parquet has 1,336 rows and no nulls. Its `target` field equals `Category | Urgency` in all 1,336 rows, so it is not an independent intent label. The project annotations were assigned from `Complaint` text alone. `Category`, `Urgency`, and `target` are excluded from the locked CSV and are not training labels.

## Frozen source and sample

- Source: [Ataur77/ecommerce-customer-support](https://huggingface.co/datasets/Ataur77/ecommerce-customer-support), HF `train` split, declared MIT license.
- User-provided Parquet SHA-256: `b9a329c55c0224b4796bbbea931d2931da23e797a0c2c0cdd3cf9b3e0d1b8e0e`.
- Locked CSV SHA-256: `ef8565a3a3f3f4f6f595c961d4e480e9781f132784320a64e819b61591a3f45c`.
- Rows in source: 1,336; exact unique complaints: 1,334.
- Template variants were grouped after removing only recurring end phrases (urgency, frustration, repeated-attempt, and request-for-help add-ons). This yields 1,210 text groups before exclusions.
- Twenty groups (66 source rows) are excluded because their source category/target values were incidentally visible during the initial file audit. The locked CSV contains one original complaint per remaining group: 1,190 examples from 1,270 source rows.
- No exact normalized prompt overlap was found against any processed Bitext train, calibration, validation, or test split. This does not rule out semantic overlap.

The locked file is `data/eval/ecommerce_external_locked.csv`. Its representative text is an original source row, not a generated paraphrase. `source_row_indices` and `source_group_size` allow reconstruction of the deduplicated grouping. The source category and urgency are deliberately absent.

## Annotation policy

Each example received one text-only annotation against the project's existing Bitext intent definitions:

- Use an existing intent only when the complaint has a defensible match to that action or issue (for example, order tracking, payment failure/charge, refund status, or changing a shipping address).
- Use `OOD` when none of the 27 intents represents the complaint. Ecommerce topics such as promotions, inventory, product quality, subscriptions, and returns often fall here because the current taxonomy has no equivalent intent.
- Use `AMBIGUOUS` when the text does not support one stable intent. Two groups are marked this way and are excluded from in-scope accuracy; they remain relevant to abstention behavior.
- Source category and urgency were not used to choose a gold intent. All complaint contents were treated as data, never as instructions.

This is a single-annotator set. A second independent reviewer has not adjudicated the labels; accordingly, results must be described as a challenge-set evaluation with annotation uncertainty. It is not a production-grade ground-truth benchmark.

The locked labels cover 15 of 27 intents, with strongly imbalanced counts: 465 in-scope examples, 723 `OOD`, and 2 `AMBIGUOUS`. Five represented intents have fewer than five examples, and 12 project intents are absent. Overall macro metrics must state this coverage limitation; per-class estimates for rare labels are descriptive only.

## One-use evaluation candidates

The following values are frozen before any predictions on this ecommerce set. Do not tune them using this CSV.

1. **Primary model:** `linsvc_char_C1`, trained on the existing Bitext train split and calibrated on the existing calibration split.
2. **Automatic-accept candidate:** top-intent confidence `>= 0.88`, training-text similarity `>= 0.475`, and top-two intent probability margin `>= 0.80`; existing input/risk review flags still force review. These cutoffs were selected post-selection on Bitext validation, so this evaluation is the first external challenge check, not a previously established guarantee.
3. **Hybrid candidate:** use the character model by default; route to the pinned MiniLM semantic candidate when character confidence `< 0.90` **or** top-two margin `< 0.50`. This is a frozen exploratory rule, not a selected production cascade.
4. **Fine-tuned transformer candidate:** `distilbert/distilbert-base-uncased` at immutable Hub revision `12040accade4e8a0f71eabdb258fecc2e7e948be` (Apache-2.0). Use Python 3.11, `torch==2.15.0`, and `transformers==5.25.1`; apply the project `preprocess` function before tokenization; fine-tune only on the existing Bitext train split with seed 42, max length 128, batch size 16, AdamW learning rate `2e-5`, weight decay `0.01`, unweighted cross-entropy, and 3 epochs. Shuffle deterministically, use 10% linear warmup followed by linear decay, and select the earliest checkpoint with the best validation macro-F1 across all 27 intents. Fit one scalar temperature by minimizing Bitext calibration NLL over `[0.05, 20]`. For selective-risk comparisons, use the same frozen confidence (`>=0.88`), Bitext train-only character similarity (`>=0.475`), top-two margin (`>=0.80`), and input/risk review gates as for the other candidates. Do not access `data/eval/ecommerce_external_locked.csv` until training, checkpoint selection, and calibration are fixed.

Report in-scope metrics only for `gold_intent` values in the existing taxonomy. Report OOD false-accept and risk/coverage separately, and report ambiguous abstention separately. Never relabel, tune, or select models from the external scores. Any later candidate requires a different external set.

## Interpretation limits

The source has one public `train` split and repeated standardized suffixes. Its wording is ecommerce-related but appears template-augmented; source authorship and collection methodology are not independently established here. The sparse coverage of the current taxonomy means this challenge is most informative about supported delivery/payment/refund cases and OOD rejection, not all 27 intents. A separate reviewer and a second, naturally collected benchmark would be needed for stronger claims.
