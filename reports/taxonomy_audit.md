# Фаза 1 — аудит таксономии Bitext и исходного классификатора

**Репозиторий:** [SofiCholoian888/support-ticket-router](https://github.com/SofiCholoian888/support-ticket-router)  
**Рабочая ветка:** `codex/router-review-fixes`  
**Дата аудита:** 2026-12-02  
**Объём этой фазы:** аудит и план; код модели пока не менялся.

Ветка сравнивается с `main`: она опережает её на 27 коммитов и не отстаёт. Проверка исходников проводилась через подключённый GitHub API. Локальный каталог Codex не является checkout репозитория; прямое клонирование GitHub в этой среде недоступно, поэтому локальные скрипты и тесты в этой фазе не запускались.

## 1. Проверка исходного Bitext

Полный файл `data/raw/20000-Utterances-Training-dataset-for-chatbots-virtual-assistant-Bitext-sample.csv` прочитан с сохранением BOM и переводов строк. SHA-256 вычислен по UTF-8 байтам:

| Проверка | Результат |
|---|---|
| Размер CSV | 1 819 763 байта |
| Строк данных | 21 534 |
| Категории | 11 |
| Интенты | 27 |
| SHA-256 | `19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b` |
| Сверка с заданием и `data/processed/split_manifest.json` | Совпадает |

Исходный CSV и его README согласуются. Признаков смешения с новой версией Bitext или изменения исходных названий меток не найдено.

Ниже приведена восстановленная связь Category → Intent и число строк в исходном CSV. Числа относятся к исходному файлу до очистки и удаления повторов.

| Category | Intent | Примеров |
|---|---|---:|
| ACCOUNT | create_account | 2 122 |
| ACCOUNT | delete_account | 913 |
| ACCOUNT | edit_account | 133 |
| ACCOUNT | recover_password | 986 |
| ACCOUNT | registration_problems | 130 |
| ACCOUNT | switch_account | 273 |
| CANCELLATION_FEE | check_cancellation_fee | 360 |
| CONTACT | contact_customer_service | 2 055 |
| CONTACT | contact_human_agent | 1 026 |
| DELIVERY | delivery_options | 360 |
| DELIVERY | delivery_period | 141 |
| FEEDBACK | complaint | 746 |
| FEEDBACK | review | 580 |
| INVOICES | check_invoices | 1 013 |
| INVOICES | get_invoice | 1 430 |
| NEWSLETTER | newsletter_subscription | 236 |
| ORDER | cancel_order | 36 |
| ORDER | change_order | 926 |
| ORDER | place_order | 70 |
| ORDER | track_order | 1 224 |
| PAYMENT | check_payment_methods | 270 |
| PAYMENT | payment_issue | 4 366 |
| REFUNDS | check_refund_policy | 479 |
| REFUNDS | get_refund | 1 150 |
| REFUNDS | track_refund | 303 |
| SHIPPING | change_shipping_address | 110 |
| SHIPPING | set_up_shipping_address | 96 |
| **Итого** | **27 интентов** | **21 534** |

Распределение сильно неравномерно: в исходном CSV от 36 примеров у `cancel_order` до 4 366 у `payment_issue`. Это нужно учитывать при выборе метрик и разбиении данных.

## 2. Что фактически классифицирует текущая система

Сейчас основная модель — `linsvc_wc_C1`: TF-IDF по словам (1–2 грамма) и символам (3–5 граммов), LinearSVC с сигмоидной калибровкой. Её 11 выходных классов — категории Bitext, а не интенты. Это видно в [паспорте модели](../models/router_meta.json), [обучении](https://github.com/SofiCholoian888/support-ticket-router/blob/abdda19a4057cf126e47ba17baf45f15340bc01c/src/support_router/train.py#L102) и [конфигурации моделей](https://github.com/SofiCholoian888/support-ticket-router/blob/abdda19a4057cf126e47ba17baf45f15340bc01c/src/support_router/models.py#L59-L70).

| Часть | Текущее поведение | Следствие |
|---|---|---|
| Основная цель обучения | `category` | Модель не выбирает один из 27 интентов |
| Верхнеуровневый API-ответ | Категория, уверенность, статус и служебные поля | В обычном ответе нет предсказанного интента |
| Получение категории из интента | Отсутствует | Нет основной схемы Text → Intent → Category |
| Реестр таксономии | `taxonomy.py` и `data/metadata/bitext_taxonomy.json` отсутствуют | Категории и частичные пары intent/category заданы вручную в разных местах |
| LOIO-оценка | Предсказывает категорию при исключении интента из train | Это оценка переноса между интентами одной категории, а не качество intent-классификатора |

В [`evaluation.py`](https://github.com/SofiCholoian888/support-ticket-router/blob/abdda19a4057cf126e47ba17baf45f15340bc01c/src/support_router/evaluation.py#L16-L53) LOIO намеренно включает 25 интентов: исключаются две категории с единственным дочерним интентом — `CANCELLATION_FEE → check_cancellation_fee` и `NEWSLETTER → newsletter_subscription`. Если убрать единственный интент, в обучении не останется его родительской категории. Это объясняет число 25, но такие результаты нельзя представлять как оценку классификации всех 27 интентов.

### Multi-intent

Основная модель интенты не предсказывает. Дополнительный режим в [`multiple_requests.py`](https://github.com/SofiCholoian888/support-ticket-router/blob/abdda19a4057cf126e47ba17baf45f15340bc01c/src/support_router/multiple_requests.py#L23-L55) использует вручную заданные регулярные выражения и покрывает только часть исходных меток. Кроме того, в нём появились несуществующие в Bitext имена: `recover_account`, `change_payment_method`, `invoice_issue`, `subscribe_newsletter`, `unsubscribe_newsletter`. В [`independent_multi.csv`](../data/eval/independent_multi.csv) как ожидаемые метки используются, в частности, `change_payment_method` и `unsubscribe_newsletter`. Например, правило для «set up address» возвращает `change_shipping_address`, хотя в Bitext это отдельный интент `set_up_shipping_address`; обращение в customer service может быть сведено к `contact_human_agent`.

В текущем multi-intent отчёте — 12 авторских примеров, 9 точных совпадений (75%), precision 1.00 и recall 0.75. Это полезная проверка конкретных правил, но не доказательство качества распознавания нескольких интентов в общем потоке и не оценка на 27 исходных классах.

### Queue-логика

Поиск `queue|очеред` выполнен по 76 текстовым файлам, изменённым в этой ветке относительно `main`, до добавления этого отчёта и плана; совпадения найдены в 37 файлах. Это не логика только интерфейса: она встроена в core, API, конфигурацию, оценку, обратную связь, мониторинг, тесты и сохранённые отчёты.

- **Runtime и API:** `src/support_router/config.py`, `routing.py`, `business.py`, `cascade.py`, `multiple_requests.py`, `api.py`, `evaluation.py`, `feedback.py`, `monitoring.py`, `reporting.py`, `__init__.py`, `app.py`, `scripts/benchmark_review.py`.
- **Документация и ноутбук:** `README.md`, `docs/api.md`, `docs/architecture.md`, `docs/audit_change_map.md`, `docs/business_policy.md`, `docs/evaluation_protocol.md`, `docs/runbook.md`, `notebooks/Этапы_1-12_Colab.ipynb`, `pyproject.toml`.
- **Тесты:** `tests/test_api.py`, `test_audit_fixes.py`, `test_audit_remediation.py`, `test_multiple_requests.py`, `test_nonstandard_inputs.py`.
- **Сгенерированные и исторические отчёты:** `models/router_meta.json`, `reports/current_release.json`, `feedback_simulation.json`, `independent_benchmark.json`, `results.json`, `results.md`, `review_benchmark.json`, `stage11_findings.csv`, `stage11_nonstandard_cases.csv`.
- `models/encoder/tokenizer.json` тоже содержит совпадение в словаре токенизатора; это лексическая запись стороннего артефакта, не правило маршрутизации.

Это проверка изменённых текстовых файлов ветки, а не подтверждение полного поиска по неизменённым унаследованным файлам и бинарным артефактам. На фазе 2 полный grep будет повторён в checkout перед удалением старого контракта. Исторические результаты остаются в Git; старый роутер не должен выдаваться за новый intent-классификатор.

## 3. Данные и качество имеющихся результатов

В [`split_manifest.json`](../data/processed/split_manifest.json) зафиксировано: из 21 534 исходных строк после очистки и удаления повторов осталось 19 700; удалено 1 834 строки. Получены 3 646 связных групп похожих фраз. Дубликаты текста, row ID и group ID между train/calibration/val/test отсутствуют. При этом в test есть 448 строк с максимальным лексическим сходством к train не ниже 0.85 и 56 — не ниже 0.90. Сам манифест предупреждает, что эвристические группы могут объединять разные формулировки, а лексическая близость не доказывает смысловую независимость.

Текущие числа ниже относятся к **категориям**:

| Набор | Метрика | Результат | Ограничение |
|---|---|---:|---|
| Bitext test | macro-F1 / accuracy | 0.9963 / 0.9968, 10 ошибок из 3 122 | Категории; синтетический источник и родственные языковые шаблоны |
| Авторский `natural` | top-1 / macro-F1 | 28/55 = 50.9% / 0.439 | Только 5 примеров на каждую из 11 категорий |
| Авторский `no_keywords` | top-1 / macro-F1 | 12/55 = 21.8% / 0.173 | Те же 11 категорий, а не 27 интентов |
| OOD | Ложные теневые авторешения | 1/20 = 5% | Верхняя 95% граница Уилсона — 23.6% |
| Risk | Положительные случаи | 8/8 найдены среди 16 проверок | Нижняя 95% граница Уилсона для recall — около 67.6% |

Текущая LinearSVC существенно теряет качество на авторских формулировках, особенно без очевидных ключевых слов. В [отчёте независимой оценки](independent_benchmark.json) и протоколе набор помечен как `independent_post_selection_benchmark`: он заморожен, но уже не blind test. Это авторские синтетические примеры, не обращения клиентов. У модели в релизе `auto_enabled=false`; теневые результаты не означают, что обращения реально автоматически обрабатывались.

MiniLM-каскад на том же ограниченном категориальном наборе поднял accuracy с 50.9% до 61.8% на `natural` и с 21.8% до 45.5% на `no_keywords`; были 7 исправлений и 1 ухудшение на `natural`, 14 исправлений и 1 ухудшение на `no_keywords`. Это ещё не intent-оценка, а этот же post-selection набор нельзя повторно использовать для подбора решения как blind test.

## 4. Инженерная проверка и конкретные риски

1. **Критично для цели:** основная модель и основная отчётность классифицируют 11 категорий. Требуемая иерархия Intent → Category пока не реализована.
2. **Критично для таксономии:** нет единого реестра; часть multi-intent меток придумана вне Bitext и попадает в тестовые ожидания.
3. **Критично для объёма работ:** логика поддержки-очередей пересекает core, API, интерфейс, мониторинг, тесты, документацию и текущие отчёты. Удаление только поля из ответа оставит активную Queue-модель внутри системы.
4. **Ограничение качества:** 99.6% на Bitext test не переносится на новые формулировки: авторская категориальная accuracy ниже 51%, а на `no_keywords` — около 22%.
5. **Слабая независимая доказательная база:** авторские наборы малы, post-selection и размечены по категориям. Новая locked intent-оценка нужна отдельно; текущий набор нельзя называть blind.
6. **Fail-open в теневой политике:** неверный `deadline_utc` из доверенного CRM добавляет `INVALID_CONTEXT_DEADLINE` в [`rules.py`](https://github.com/SofiCholoian888/support-ticket-router/blob/abdda19a4057cf126e47ba17baf45f15340bc01c/src/support_router/rules.py#L114-L124), но [`routing.py`](https://github.com/SofiCholoian888/support-ticket-router/blob/abdda19a4057cf126e47ba17baf45f15340bc01c/src/support_router/routing.py#L120-L140) удаляет причины из этого списка из блокирующих причин. Для такой даты приоритет остаётся P3, поэтому теневой маршрут может получить статус `AUTO_RECOMMENDED`. Сейчас production auto отключён, но при сохранении подобных правил некорректный контекст должен закрывать автоматическое решение.
7. **CI красный:** workflow run [45279185114](https://github.com/SofiCholoian888/support-ticket-router/actions/runs/45279185114) завершился с 2 failing, 275 passing, 3 skipped; Ruff прошёл. Два теста не смогли запустить `scripts/prepare_data.py --verify` и `scripts/release_manifest.py --verify`: subprocess получил `ModuleNotFoundError: No module named 'support_router'`. В `.github/workflows/ci.yml` зависимости устанавливаются без установки проекта из `src`-layout. Исправить и перепроверить нужно на инженерной фазе.

## 5. План

Последовательность работ и критерии перехода между фазами описаны в [`docs/refactor_plan.md`](../docs/refactor_plan.md). Первая очередь работы по существу: закрепить этот реестр как официальный источник меток, перевести основную цель на 27 интентов и убрать Queue-контракт из актуального кода и интерфейса, не выдавая старые category-метрики за intent-результаты.
