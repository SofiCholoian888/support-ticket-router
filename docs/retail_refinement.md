# Retail intent evaluation

The Gradio demo ranks 27 English intents for agent review. The first suggestion is scored against the annotated intent. For a single-intent case, a split into multiple predictions counts as an error. Top three means that the annotated intent appears in the three suggestions for a single message.

## Training and selection

The starting point is the frozen MiniLM pilot from commit `91afb178ed9270a4c0f8dc737a6de308e6932193`. Its training references contain 11,749 Bitext examples and 982 supplemental support messages. We added 108 authored English training examples, four for each intent. They cover distinctions such as changing the address on an existing shipment versus storing an address for future orders. They are synthetic. The training script checks normalized texts for duplicates and overlap with the calibration, development and test sets. [Retail training examples](../data/domain_intent/retail_train.tsv)

We compared MiniLM, BGE-small-en-v1.5, and their concatenated embeddings. Both encoders are frozen. The classifier is a class-balanced LinearSVC. We varied its regularization and the weights for supplemental examples. The selection criterion was mean macro-F1 on the known intents of ABCD dev and authored dev. We required Bitext validation macro-F1 to stay within 0.005 of the previous pilot or improve. Bitext validation macro-F1 broke ties. We calibrated the selected head on Bitext and ABCD calibration partitions and kept agent confirmation enabled.

The selected model combines MiniLM and BGE with equal weights and uses C = 1. Each supplemental example receives the same weight as a Bitext row before class balancing. Macro-F1 on authored dev rose from 0.7852 to 0.9086. ABCD dev was 0.9742 for both models, and Bitext validation was 0.9850 for the previous model and 0.9851 for the selected one.

## Transfer check on CLINC150

We used the official CLINC150 test split for three compatible intents. We mapped `order` to `place_order`, `order_status` to `track_order` and `card_declined` to `payment_issue`. Of 90 rows, 89 remained after removing normalized duplicates and overlaps with project data. The file preserves the original texts and intent labels and adds Bitext labels and source row identifiers. CLINC150 was used only for evaluation. The CLINC150 result covers those three intents. The other test suites have been used in earlier project comparisons.

Stefan Larson et al. (2019), *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*. The official data file has SHA-256 `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`. [Pinned source](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json) · [License, CC BY 3.0](../data/eval/LICENSE-CLINC.txt) · [Mapped examples](../data/eval/clinc_retail_transfer.tsv)

## Test results

| Dataset | Known-intent cases | First suggestion correct | Intent in top three | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| ABCD | 99 | 99 → 99 | 99 → 99 | 1.000 → 1.000 |
| Authored support | 48 | 37 → 40 | 43 → 46 | 0.810 → 0.859 |
| NeuroCheckout | 28 | 14 → 14 | 22 → 24 | 0.397 → 0.427 |
| CLINC150 (three intents) | 89 | 70 → 86 | 79 → 89 | 0.821 → 0.977 |
| Ecommerce challenge | 465 | 265 → 267 | 365 → 376 | 0.377 → 0.402 |
| Bitext | 3,122 | 3,110 → 3,110 | 3,116 → 3,120 | 0.992 → 0.991 |

The full set of intents matched in 9 of 12 multi-request cases for both models. Across the 465 known-intent ecommerce cases, the candidate's first choice was correct in 57.4% of cases and the top three contained the right intent in 80.9%. These cases use a single annotator. Measuring performance on live tickets requires customer support data. In the authored intake test it recommended quarantine for 4 of 12 spam cases, forwarded all 15 legitimate tickets and requested clarification for all three messages that lacked context. [Model metrics](../reports/retail_refinement.json) · [Intake filter evaluation](intake_filter.md)

## Reproduction

Run these commands from the repository root with Python 3.11 or later on x86-64 Linux. The parent model must come from the specified revision. The script exports the selected model, reloads it and evaluates it through the same classification function used by Gradio. The report includes per-intent counts, macro-F1, top-three results and exact matches after the intake filter.

```bash
python -m pip install -e ".[demo,semantic]"
python scripts/prepare_data.py --rebuild --allow-new-manifest
mkdir -p /tmp/router-parent
git show 91afb178ed9270a4c0f8dc737a6de308e6932193:models/colab/intent_classifier.joblib > /tmp/router-parent/intent_classifier.joblib
git show 91afb178ed9270a4c0f8dc737a6de308e6932193:models/colab/intent_classifier_meta.json > /tmp/router-parent/intent_classifier_meta.json
python -m scripts.refine_retail_intents --parent /tmp/router-parent --output /tmp/router-candidate --report /tmp/retail-results.json
```
