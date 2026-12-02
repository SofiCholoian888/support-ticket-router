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

## Uncertainty estimates

The comparison runner also writes `reports/intent_bootstrap_validation.csv` and `reports/intent_confusion_matrix.csv`. Confidence intervals resample the 547 validation groups together (1,000 replicates, fixed seed); paired delta intervals use the same group draws for every candidate and compare each candidate with `linsvc_char_C1`. The runner and these outputs passed [CI run #29](https://github.com/SofiCholoian888/support-ticket-router/actions/runs/46968329940). They describe uncertainty only within this synthetic validation split and use no multiple-comparison correction. A non-zero interval is not evidence of generalization to real support traffic.

## Selection rule

Select candidates by validation intent macro-F1 first, while checking per-intent recall, category macro-F1, latency, model size, and calibration readiness. If candidates are within 0.01 macro-F1, prefer the simpler candidate with lower latency and smaller artifact. Do not tune this rule on the blind test. Record the chosen model and reason here only after the CI comparison result is available; then evaluate the locked in-corpus test once and report it separately.

**Current phase-4 candidate:** `linsvc_char_C1`, based on successful [CI run #27](https://github.com/SofiCholoian888/support-ticket-router/actions/runs/46956773399) for commit `d84c9a0de6db0da691836628bd63a28cd0f2a037`. The runner evaluated all 14 candidates on the same validation split. This candidate reached intent macro-F1 0.987362, accuracy 0.995438 and category macro-F1 1.000000.

The combined word+character LinearSVC reached macro-F1 0.988652, a 0.001290 gain inside the predeclared 0.01 tie band. It used 1,860,048 bytes and measured 0.6341 ms p50 / 0.6917 ms p95, compared with 1,268,256 bytes and 0.2465 / 0.2802 ms for the character model on that runner. MiniLM SVC scored macro-F1 0.987731, with 23,601,010 bytes and 1.5259 / 1.8148 ms p50/p95. The paired group bootstrap estimated word+char minus character macro-F1 at +0.001290 with a 95% interval of 0.000000 to 0.015300; MiniLM SVC minus character was +0.000368 with interval −0.009524 to 0.017173. Neither interval supports a superiority claim. The simpler character candidate is therefore carried through reliability diagnostics under the existing rule, not promoted as a production winner. All p50/p95 values are from one hosted CI run and are runner-specific.

The blind test remains unopened. The source is synthetic and templated, so validation results do not establish performance on natural customer requests. Natural/no-keywords intent scores, p99/throughput, and attributable peak memory are not available. MiniLM was timed through uncached single-text encoding and its size includes the pinned runtime files.
