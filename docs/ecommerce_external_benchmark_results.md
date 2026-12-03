# Ecommerce external benchmark results

## Scope

This report records the one-shot evaluation defined in [the frozen protocol](ecommerce_external_benchmark_protocol.md). It scores the 1,190 deduplicated, independently text-labeled rows against the existing 27 Bitext intents. The set contains 465 in-scope examples, 723 `OOD`, and 2 `AMBIGUOUS`; only 15 of 27 intents appear. Labels have one annotator and the source is public, so the results are a challenge-set check, not a blind or production benchmark.

All models were fitted on the Bitext train split and calibrated on its calibration split. Thresholds and the cascade rule were frozen before scoring. The ecommerce labels were not used for fitting, calibration, threshold selection, or model selection.

## Closed-set intent and automatic acceptance

| Candidate | In-scope accuracy | Macro-F1 on observed intents | Auto-accepted / all | In-scope accepted / 465 | Correct among accepted in-scope | Correct in-scope / all accepted | OOD auto-accepted / 723 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Char TF-IDF (`linsvc_char_C1`) | 45.2% | 0.229 | 78 / 1,190 (6.6%) | 49 (10.5%) | 35 / 49 (71.4%) | 35 / 78 (44.9%) | 29 (4.0%) |
| MiniLM semantic SVC (`semantic_svc_C1`) | 47.5% | 0.313 | 59 / 1,190 (5.0%) | 44 (9.5%) | 39 / 44 (88.6%) | 39 / 59 (66.1%) | 15 (2.1%) |
| Frozen hybrid cascade | 48.4% | 0.314 | 102 / 1,190 (8.6%) | 66 (14.2%) | 49 / 66 (74.2%) | 49 / 102 (48.0%) | 36 (5.0%) |

The automatic-accept policy was `confidence >= 0.88`, train-text similarity `>= 0.475`, top-two probability margin `>= 0.80`, with every input or risk flag forcing review. It accepts few supported requests and still accepts some OOD requests. The candidate does not meet a reasonable standard for unattended routing; do not enable it from these results.

The similarity floor alone rejects 85.3% of OOD examples, but also rejects 78.3% of in-scope examples. Its OOD-versus-in-scope AUROC is 0.618. Confidence AUROC is 0.669 for char, 0.620 for semantic SVC, and 0.628 for the hybrid. These values show limited separation on this set.

## Hybrid cascade

The frozen cascade sends a request to MiniLM when char confidence is below 0.90 **or** the top-two margin is below 0.50. It routes 954 of 1,190 examples (80.2%). On the 465 in-scope examples, it corrects 61 char predictions and regresses 46, increasing accuracy from 45.2% to 48.4%. This is a small net gain with most requests sent through the slower semantic path; it is an exploratory result, not a production recommendation.

## Local latency, throughput, and memory

The resource run used the actual `classify_text_multi` classification path in one warm, in-memory process on Windows 10, Python 3.11.18, scikit-learn 1.8.0, with BLAS thread pools limited to one. It excludes HTTP serialization, network delay, and concurrent server load.

| Measurement | Result |
|---|---:|
| Single request latency, median of three 500-call runs: p50 / p95 / p99 | 30.00 / 60.92 / 89.47 ms |
| p99 range across the three runs | 45.85–89.92 ms |
| Sequential throughput, median of three 1,000-call runs | 36.46 requests/s (range 34.10–38.31) |
| Batched model probability + similarity, batch 64 | 617.69 examples/s (1,280 examples; range 608.41–620.92) |
| Char bundle fit time | 6.97 s in the recorded run |
| Fresh-process `joblib.load` time | 0.180 s |
| Uncompressed serialized bundle | 27,918,102 bytes (26.6 MiB) |
| Main-process RSS change after fitting | +35.6 MB |
| Fresh-process RSS change after loading | +35.0 MB; +0.17 MB after first prediction |

The single-request p99 varied from 45.85 to 89.92 ms across the three runs, showing host-level timing noise. These are local, single-process measurements. They do not estimate production concurrency, container limits, or end-to-end API p99. See `reports/router_resource_benchmark.json` for the environment details, split hashes, per-run measurements, and memory counters.

## Fine-tuned transformer

The DistilBERT evaluation uses the pinned recipe in the protocol and runs only through manual GitHub Actions dispatch. Its report and ID-only predictions are retained as a workflow artifact; results will be added here after that run completes.
