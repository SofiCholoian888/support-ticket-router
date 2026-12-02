# Model selection protocol

## Evaluation boundary

`scripts/compare_intent_models.py` compares candidates on the frozen Bitext 2020 train and validation partitions. It verifies the raw CSV hash, split file hashes, complete 27-intent coverage, and no overlap between train and validation group IDs. It opens only train and validation rows; it does not score or read the blind test rows. Calibration rows are reserved for probability calibration and are not used by this uncalibrated model comparison.

Every candidate uses the same train and validation files. Direct models predict one original Bitext intent; the category is derived from that intent through the taxonomy registry. The category-first candidate first predicts a category, then limits the conditional intent model to that category's children. The joint candidate is a shared fixed TF-IDF representation with separate Logistic Regression intent and category heads; it combines their probabilities under the registered parent mapping. It is a transparent lexical two-head baseline, not a neural multi-task model or a hierarchical-loss implementation.

The report includes intent accuracy, macro-F1 and weighted-F1; derived category accuracy and macro-F1; exact intent match; parent-child consistency; training duration; p50/p95 single-example inference latency; serialized model size; and per-intent precision, recall, F1 and support in `reports/intent_per_class_validation.csv`. `memory_usage` remains blank because the shared process's peak RSS cannot be attributed to one candidate. Latencies and training times describe the specific CI run and are not production capacity guarantees.

Natural and no-keywords metrics remain blank until those evaluation sets contain intent labels with provenance and independent review. A category-only result cannot be converted into intent accuracy.

## Candidate set

- Stratified prior-sampling DummyClassifier and most-frequent majority baseline.
- Balanced TF-IDF Logistic Regression and Multinomial Naive Bayes.
- Balanced LinearSVC with word 1–2 grams at several C values, character `char_wb` 3–5 grams, and combined word/character features.
- SGD modified-Huber text baseline.
- Category-first conditional Logistic Regression and shared-feature two-head Logistic Regression.
- Pinned local MiniLM Logistic Regression and SVC only if the verified encoder files are already present; otherwise the CSV records `not_run` and explains why. No weights are fetched as a side effect of comparison.

The runner does not currently fine-tune DistilBERT/BERT/ModernBERT or compare MPNet/LaBSE; those models are not silently represented by the sparse baseline results. The public Bitext embedding study is summarized separately in [the public benchmark report](../reports/public_bitext_benchmark.md).

## Selection rule

Select candidates by validation intent macro-F1 first, while checking per-intent recall, category macro-F1, latency, model size, and calibration readiness. If candidates are within 0.01 macro-F1, prefer the simpler candidate with lower latency and smaller artifact. Do not tune this rule on the blind test. Record the chosen model and reason here only after the CI comparison result is available; then evaluate the locked in-corpus test once and report it separately.

**Current phase-4 candidate:** `linsvc_char_C1`, carried forward to calibration and reliability analysis. In successful CI run 17 on commit `c8d67c7`, its validation intent macro-F1 was 0.987362. The combined word+character model scored 0.988652, only 0.001290 higher, while taking 1.0647 ms p50 vs 0.4414 ms and serializing to 1,860,048 vs 1,268,256 bytes. Both were within the predeclared 0.01 tie band, so the smaller, faster, single-view character model is the simpler candidate under the stated rule. Its validation accuracy was 0.995438 and category macro-F1 was 1.0.

This is a candidate for the next reliability phase, not a production approval or locked final benchmark result. The comparison used the in-corpus group split; its synthetic templated source limits generalization claims. The prior MiniLM timing used an already populated embedding cache and its artifact size omitted runtime encoder files, so those MiniLM latency/size values are invalid and excluded from selection. Commit `817bb2a` fixes those measurement paths; a successful run on that commit is still required before retaining any MiniLM comparison. The blind test was not read. Do not evaluate it until calibration, abstention, and cost policy are frozen.
