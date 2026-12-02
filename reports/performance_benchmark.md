# Производительность моделей классификации интентов

## Источник

Показатели взяты из успешного [CI run #27](https://github.com/SofiCholoian888/support-ticket-router/actions/runs/46956773399), commit `d84c9a0de6db0da691836628bd63a28cd0f2a037`, Python 3.11.18, Ubuntu 26.04.1 x64. Один и тот же фиксированный train/validation split Bitext 2020: 11 749 строк для обучения и 2 411 для validation; исходный SHA-256 `19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b`. Blind test не читался.

p50 — медиана, p95 — 95-й перцентиль задержки одного текста; для каждого кандидата измерены 200 validation-текстов после трёх warm-up вызовов. Время обучения взято из того же CI run. Размер — сериализованный кандидат; для MiniLM учтены encoder, tokenizer и manifest.

## Результаты

| Кандидат | Архитектура | Intent macro-F1 | p50, мс | p95, мс | Обучение, с | Размер, байт |
|---|---|---:|---:|---:|---:|---:|
| `linsvc_char_C1` | Direct intent, char TF-IDF | 0.987362 | 0.2465 | 0.2802 | 1.379 | 1268256 |
| `linsvc_wc_C1` | Direct intent, word + char TF-IDF | 0.988652 | 0.6341 | 0.6917 | 1.812 | 1860048 |
| `semantic_svc_C1` | Direct intent, pinned MiniLM + LinearSVC | 0.987731 | 1.5259 | 1.8148 | 3.062 | 23601010 |
| Category-first conditional LR | Category → child intent | 0.953156 | 0.5063 | 0.5406 | 0.604 | 498549 |
| Shared-feature two-head LR | Joint intent/category heads | 0.975976 | 0.4675 | 0.4954 | 0.625 | 799727 |

Char TF-IDF LinearSVC is the selected phase-4 candidate under the predeclared 0.01 macro-F1 tie band: the combined word/char model scores 0.001290 higher, but is larger and slower in this CI run. MiniLM SVC is close in validation macro-F1, with a larger runtime footprint and higher measured latency. These are validation and runner measurements, not evidence of production performance or generalization to natural customer tickets.

## What this benchmark does not measure

The runner does not report p99, sustained throughput, cold model-load time, CPU utilization or per-candidate peak memory. The CSV's `memory_usage` field is blank because shared-process RSS cannot be attributed to one candidate. Latency is measured on a GitHub-hosted runner, not a deployment target; do not use it as a service SLO. Natural and no-keywords intent scores remain unavailable because the post-selection examples have category labels only.
