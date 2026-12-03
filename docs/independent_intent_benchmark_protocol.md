# Independent intent benchmark protocol

## Current status

The repository does **not** yet contain a qualifying locked intent benchmark. Existing data must not be presented as one:

| File | Current labels and size | Permitted use |
|---|---|---|
| `data/eval/independent_id.csv` | 110 author-written examples with category labels only; 55 natural and 55 no-keyword cases | Historical, post-selection category diagnostics; cannot measure 27-way intent accuracy |
| `data/eval/independent_multi.csv` | 12 author-written two-intent cases with original Bitext intent labels and derived categories | Post-selection regression/development only; labels await independent review |
| `data/eval/independent_ood.csv` | 20 author-written OOD cases | Exploratory OOD regression only |
| `data/eval/independent_risk.csv` | 16 author-written risk cases | Exploratory rule regression only |

No real, de-identified customer conversations are included. The current inventory has zero examples that qualify for a locked, independently adjudicated intent test. Existing benchmark results in `reports/independent_benchmark.json` are historical; they include category-level metrics and labels from the previous taxonomy, so they are not results for the new intent classifier.

The multi-intent fixtures use only the original 27 intents and derive each category through the taxonomy registry. Their source, split, and annotation status are recorded in the CSV. They remain `post_selection_development` because prior project reports already evaluated this family of cases.

## Priority distinctions for new annotations

The [ecommerce predictions](../reports/ecommerce_external_predictions.csv) identify three high-priority pairs for collecting fresh examples. Label the customer’s requested action or the issue supported by the text. If two requests can be acted on separately, retain both for multi-intent evaluation.

| Pair | Annotation distinction |
|---|---|
| `payment_issue` / `check_payment_methods` | A failed, missing or incorrect transaction versus a question about which payment methods are available. |
| `track_order` / `delivery_period` | Location, current state or updated ETA of an existing shipment versus a question about standard delivery time or a promised delivery window. |
| `track_refund` / `get_refund` | Status of a refund already requested or promised versus asking for money back. |

Include implicit phrasing, nearby OOD topics and pairs that are genuinely ambiguous. Use fresh origins for development, calibration and final evaluation. The already scored [public ecommerce challenge](ecommerce_external_benchmark_protocol.md) remains an archived diagnostic.

## Required record fields

Every single-intent record must contain:

`text, intent, category, source_type, difficulty, generation_method, annotation_status, origin_id, split`

For a multi-intent record, use ordered `expected_intents` and `expected_categories` lists of equal length, with one category per intent. OOD examples may leave intent/category empty only when the annotation records why no Bitext intent applies; do not force an OOD utterance into one of the 27 labels.

Allowed `source_type` values are `human_deidentified`, `author_written`, and `llm_generated`. Bitext rows are kept in the Bitext training corpus and are never counted as independent examples. Store consent/de-identification provenance for real conversations without retaining direct identifiers.

## Annotation and adjudication

1. Freeze the annotation guide, dataset hash, and taxonomy version before labeling.
2. Have two annotators independently label each candidate. They must be able to select `OOD`, `ambiguous`, or `insufficient_context` as a review outcome rather than inventing an intent.
3. Derive category from `intent_to_category`; do not label category independently.
4. Ask a third reviewer to adjudicate disagreements and all multi-intent decompositions. Keep the original labels, decision, and short rationale in an adjudication log.
5. Label generated examples as generated. An LLM-written set is a challenge set, not evidence of performance on real customer messages.

The current author-written fixtures have not gone through this two-annotator process. Their annotation state is therefore pending, even when the authored label maps to an existing intent.

## Collection targets and splits

The target is 50 examples per intent (1,350 total) as an initial floor, then 100 per intent (2,700 total). Grow the dataset in batches and publish actual counts by intent; do not duplicate or lightly rewrite examples to meet a quota.

Use five roles: `train`, `development`, `calibration`, `validation`, and `locked_test`. Split by conversation/origin first, then by template and lexical-similarity group. No source conversation, template family, or similarity group may cross roles. Keep the locked test in access-controlled storage outside the public training checkout. Commit only its protocol, schema, and SHA-256 until evaluation is authorized.

The locked test is opened once after model, preprocessing, thresholds, and metrics are frozen. Any examples inspected during model selection become `post_selection`; they must not be relabeled as blind or locked afterward. The existing author-written sets have already been exposed in prior reports and remain post-selection permanently.

## Reporting

Report counts by intent, category, source type, difficulty, and split. Include the dataset and split-manifest hashes, taxonomy version, annotation status, number of disagreements, adjudication rate, and examples excluded as ambiguous/OOD. Report intent and derived-category metrics separately. Until a locked test exists, label all scores as development, regression, or post-selection results and state that they do not estimate performance on real traffic.
