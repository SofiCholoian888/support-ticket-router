# Отчёты

В этой папке сохранены результаты нескольких версий проекта. Их нельзя сводить в одну таблицу без учёта целевой переменной и протокола.

## Исторический проект классификации категорий

Большинство существовавших до рефакторинга файлов относятся к модели 3.2.0, которая предсказывала одну из 11 категорий. Файлы результатов, сравнений моделей, risk/OOD проверок, презентационные рисунки и бинарные отчёты сохранены как архив истории. Они не являются метриками классификации 27 интентов и не загружаются новым приложением.

## Аудит таксономии

- taxonomy_audit.md — проверка исходного CSV, хеша, категорий, интентов и старой архитектуры.
- refactor_plan.md — последовательность работ и текущий статус перехода.

## Данные и benchmark интентов

- dataset_audit.md, data_leakage_analysis.md и class_distribution.csv — генерируемые CI отчёты по зафиксированному Bitext CSV и актуальному intent split.
- Независимая оценка описана в [протоколе](../docs/independent_intent_benchmark_protocol.md). Пока в репозитории нет независимого, независимо размеченного и запечатанного теста на 27 интентов; существующие author-written наборы post-selection и category-only там, где это указано.
- [public_bitext_benchmark.md](public_bitext_benchmark.md) — сравнение опубликованных результатов с оговорками о разных версиях и уровнях меток.

## Новые результаты intent-модели

`intent_model_comparison.csv` и `intent_per_class_validation.csv` генерируются runner-ом на одном фиксированном validation split; код и правила выбора описаны в [model_selection.md](../docs/model_selection.md). Таблица не читает blind test; natural/no-keywords intent-показатели остаются пустыми без соответствующей разметки. Отчёты с результатами должны содержать идентификаторы и хеши набора/разбиения. Авторские или синтетические примеры должны явно маркироваться и не называться реальными обращениями.

Новые результаты intent-модели сохранены в `intent_model_comparison.csv` и `intent_per_class_validation.csv` из CI run #27; `intent_bootstrap_validation.csv` и `intent_confusion_matrix.csv` создаются comparison runner-ом. Калибровка — в `intent_calibration.md` и `intent_calibration_comparison.csv`; OOD, multi-intent, risk, cost-sensitive и cascade диагностики — отдельные отчёты, с явной пометкой post-selection. Итоговый benchmark — `final_hierarchical_benchmark.md`; русские документы — в корне проекта. Ограничения latency и недостающие p99/throughput/memory приведены в `performance_benchmark.md`. Независимой intent-разметки и завершённого locked test нет; старые category-метрики остаются историческими.


## Внешний ecommerce challenge

[Результаты эксперимента](../docs/ecommerce_external_benchmark_results.md) связаны с JSON-отчётом `ecommerce_external_eval.json` и таблицей `ecommerce_external_predictions.csv`. В нём участвовали char LinearSVC с Platt, MiniLM и исследовательский каскад. [Локальные измерения](router_resource_benchmark.json) относятся к прежнему символьному bundle.

## Адаптация на внешних обращениях

Сравнение сохранённых артефактов через обработчик приложения находится в external_support_results.json и external_support_predictions.csv. Формирование выборок, происхождение и лицензии данных, результаты и команда запуска пилота описаны в [отчёте по адаптации](../docs/external_support.md).
