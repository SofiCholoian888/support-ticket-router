# Итоговый benchmark и состояние иерархического классификатора

## Протокол и границы вывода

Основная таблица моделей относится к очищенному синтетическому Bitext Sample 2020 и одному групповому разбиению: 11 749 строк train, 2 418 calibration и 2 411 validation. SHA-256 исходного CSV — `19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b`; хеши split сохранены в `intent_model_comparison.csv` и отчёте калибровки. Validation использовался для сравнения и потому не является независимым финальным тестом. Locked `test.csv` не открывался.

Runner сравнения, bootstrap и reliability-отчётов прошёл [CI run #29](https://github.com/SofiCholoian888/support-ticket-router/actions/runs/46968329940).

Confidence intervals рассчитаны кластерным bootstrap по 547 validation-группам, 1 000 повторов, seed 42; целые группы похожих формулировок выбирались совместно. Таблица `intent_bootstrap_validation.csv` содержит percentile 95% интервалы для accuracy и macro-F1 и paired-разницу каждого кандидата относительно заранее выбранного `linsvc_char_C1`. Эти интервалы описывают только данное синтетическое validation-разбиение. Они не исправлены на множественные сравнения и не являются доказательством качества на реальных обращениях.

## Сравнение моделей на Bitext validation

| Кандидат | Тип | Intent accuracy | Intent macro-F1 | Weighted-F1 | Category macro-F1 | p95, мс¹ |
|---|---|---:|---:|---:|---:|---:|
| MajorityClassifier | Majority baseline | 0.046869 | 0.003316 | 0.004197 | 0.010315 | 0.0099 |
| DummyClassifier (stratified) | Случайный prior baseline | 0.055579 | 0.033641 | 0.049863 | 0.086622 | 0.1834 |
| `lr_word (baseline)` | Direct, word TF-IDF + LR | 0.978017 | 0.969741 | 0.978482 | 0.974963 | 0.3199 |
| `linsvc_char_C1` | Direct, char TF-IDF + LinearSVC | 0.995438 | 0.987362 | 0.995389 | 1.000000 | 0.2802 |
| `linsvc_wc_C1` | Direct, word + char TF-IDF + LinearSVC | 0.997511 | 0.988652 | 0.997481 | 1.000000 | 0.6917 |
| `semantic_svc_C1` | Direct, pinned MiniLM + LinearSVC | 0.997511 | 0.987731 | 0.997478 | 0.999570 | 1.8148 |
| Category-first conditional LR | Category head → child intent model | 0.989216 | 0.953156 | 0.989230 | 0.978831 | 0.5406 |
| Shared-feature two-head LR | Joint lexical intent/category heads | 0.990875 | 0.975976 | 0.990902 | 0.982851 | 0.4954 |

¹ p95 приведён из отдельного успешного CI benchmark #27 на GitHub-hosted Ubuntu runner; это задержка одного текста в том окружении, не production SLO. Полные 14 кандидатов и их метрики находятся в [intent_model_comparison.csv](intent_model_comparison.csv); per-intent precision/recall/F1 — в [intent_per_class_validation.csv](intent_per_class_validation.csv). В этой версии проведён lexical two-head baseline, но не neural multi-task model с hierarchical loss.

### Неопределённость и парные сравнения

| Кандидат | Macro-F1, 95% group-bootstrap CI | Δ macro-F1 к `linsvc_char_C1` | Paired 95% CI разницы |
|---|---:|---:|---:|
| `linsvc_char_C1` | 0.89985–0.99737 | 0.00000 | 0.00000–0.00000 |
| `linsvc_wc_C1` | 0.90638–0.99836 | +0.00129 | 0.00000–0.01530 |
| `semantic_svc_C1` | 0.90004–0.99758 | +0.00037 | −0.00952–0.01717 |
| Category-first conditional LR | 0.85893–0.96726 | −0.03421 | −0.06797–−0.00938 |
| Shared-feature two-head LR | 0.88555–0.98547 | −0.01139 | −0.03047–0.00217 |

Для word+char и semantic SVC paired interval включает ноль; оснований заявлять их превосходство над char-моделью нет. У word+char точечный выигрыш `0.00129` меньше заранее принятого tie band `0.01`. Поэтому в reliability-диагностике используется меньшая и более быстрая `linsvc_char_C1`. Это выбор удобного кандидата для дальнейшей проверки, не финальное утверждение о лучшей модели на естественных запросах.

### Иерархические ошибки

У выбранной архитектуры категория берётся из единственного родителя интента в taxonomy registry. Поэтому parent-child consistency равна 100% по конструкции, а hierarchical exact match совпадает с точностью intent: `0.995438` на этом validation split. Категорийная вероятность получается суммой вероятностей дочерних интентов и не считается независимо откалиброванной уверенностью.

Матрица ошибок `linsvc_char_C1` по всем 27 интентам — [intent_confusion_matrix.csv](intent_confusion_matrix.csv), всего 2 411 validation-строк. Самая частая ошибка — `track_refund` → `get_refund` (7 случаев); остальные ошибочные пары в этой матрице встречаются по одному разу. Полная per-class таблица не скрывает малую поддержку редких классов: в validation было 3 `cancel_order` и 1 `set_up_shipping_address`.

## Калибровка вероятностей

Сравнение на calibration/validation показало для temperature scaling NLL `0.022661`, Brier `0.008009`, ECE `0.003354`; для Platt sigmoid — `0.034810`, `0.008830`, `0.018250`. Для всех вариантов подробности есть в [intent_calibration.md](intent_calibration.md). В текущем `fit_calibrated_bundle` используется Platt sigmoid; temperature — исследованный кандидат, который ещё не внедрён в serving bundle. В calibration всего два примера редкого `set_up_shipping_address`, что делает оценку этого класса нестабильной. Уверенность не включает решение об автоматическом принятии: threshold policy не имеет статуса VALIDATED.

## Отдельные диагностики, не являющиеся независимым benchmark

| Область | Наблюдение | Интерпретация |
|---|---|---|
| Авторские OOD-пробы | 20/20 требуют review: 17 `MANUAL_REVIEW`, 3 `OOD` (все три — другой язык) | Ни одна OOD-проба не классифицирована автоматически. Англоязычные off-topic-примеры остаются `MANUAL_REVIEW`, не всегда получают статус `OOD`. Примеры post-selection, истинных intent-меток нет. |
| Авторские multi-intent пробы | Exact-set `5/12` (41.7%); micro precision `0.789`, recall `0.625`; review `12/12` | Эвристика разделения запросов ненадёжна для автоматического применения. Все случаи остаются на проверке человеком. |
| Risk smoke-пробы | Набор flags совпал `16/16` | Это специально подобранные одним автором позитивные и отрицательные формулировки, а не оценка production precision/recall или полноты обнаружения. |
| Cost-sensitive policy | Матрица потерь и согласованные затраты на ошибку/уточнение/передачу человеку отсутствуют | Автоматические пороги не выбирались; `MANUAL_REVIEW` остаётся безопасным текущим действием. |
| Cascade | Отдельные кандидаты сравнивались; последовательного intent cascade нет | Каскад не реализован и не выбран: независимого locked набора для оценки error/cost trade-off нет. |

Подробности: [intent_ood_analysis.md](intent_ood_analysis.md), [multi_intent_analysis.md](multi_intent_analysis.md), [risk_detection.md](risk_detection.md), [cost_sensitive_classification.md](cost_sensitive_classification.md) и [cascade_evaluation.md](cascade_evaluation.md). Авторские примеры созданы после просмотра проекта и помечены `post_selection`; они не доказывают обобщение.

## Покрытие требований и незавершённые измерения

| Показатель или модель | Статус |
|---|---|
| Independent intent macro-F1 ≥ 0.85 | Не измерен: независимо размеченного intent-теста нет. |
| Natural intent accuracy ≥ 0.85 | Не измерена: имеющиеся natural-примеры размечены только category. |
| No-keywords intent metric | Не измерена по той же причине. |
| Parent-child consistency ≥ 100% | Выполнено конструкцией taxonomy mapping; это проверка согласованности, не независимого качества. |
| Hierarchical exact match ≥ 0.85 | `0.995438` на синтетическом Bitext validation; independent результат неизвестен. |
| Multi-intent exact match ≥ 0.85 | Не достигнут на post-selection smoke-наборе: `0.417`; этот набор мал и не независим. |
| Fine-tuned transformer | Не запускался. |
| Hybrid cascade | Не реализован/не оценён на закрытой независимой выборке. |
| Confusion matrix и per-class scores | Confusion matrix сохранена для выбранной модели; per-class precision/recall/F1 — для каждого сравнивавшегося кандидата. |
| Bootstrap | 1 000 кластерных повторов; интервалы и paired-разницы есть в CSV. Независимого статистического вывода и поправки на множественные сравнения нет. |
| Производительность | CI даёт p50/p95, train time и размер. p99, sustained throughput, cold load, CPU и peak memory на кандидата не измерены; см. [performance_benchmark.md](performance_benchmark.md). |

**Вывод:** результат полезен как воспроизводимый учебный baseline и аудит логики. Проект нельзя считать готовым к самостоятельной обработке реальных обращений: шаблонный Bitext validation слишком оптимистичен как единственное основание, авторские проверки post-selection, multi-intent слаб, thresholds не валидированы, а независимого intent benchmark нет. Для следующего шага нужны разрешённые реальные примеры или независимая разметка, отдельные development/calibration/locked test части, заморозка модели и политики, затем однократная финальная оценка. До этого blind test остаётся закрытым.
