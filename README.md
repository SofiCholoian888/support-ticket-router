# Support Ticket Intent Classifier

**Англоязычное обращение → понятные варианты маршрута → решение оператора.**

[![Version 4.0.0](https://img.shields.io/badge/version-4.0.0-2563eb)](pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/SofiCholoian888/support-ticket-router/ci.yml?branch=codex%2Frouter-review-fixes&label=CI)](https://github.com/SofiCholoian888/support-ticket-router/actions/workflows/ci.yml?query=branch%3Acodex%2Frouter-review-fixes)
[![Coverage pending](https://img.shields.io/badge/coverage-pending-lightgrey)](#contributing-license-и-контакты)
[![License pending](https://img.shields.io/badge/license-pending-lightgrey)](#contributing-license-и-контакты)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Gradio 6](https://img.shields.io/badge/Gradio-6.0-F97316?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](docs/api.md)

[Запустить демо в Colab](https://colab.research.google.com/github/SofiCholoian888/support-ticket-router/blob/bd99ed00bc4714176f526bcd7b1979a8326de371/notebooks/Demo_Gradio_Colab.ipynb) · [Исследование в 12 этапах](https://github.com/SofiCholoian888/support-ticket-router/blob/e9143659fb6e9f2831598f72f5a37ab66a1b2e17/notebooks/%D0%AD%D1%82%D0%B0%D0%BF%D1%8B_1-12_Colab.ipynb) · [Обзор для преподавателя](docs/project_review.md)

## Оглавление

[О проекте](#о-проекте) · [KPI](#kpi) · [Дашборды и визуализация](#дашборды-и-визуализация) · [Архитектура](#архитектура) · [Данные](#источники-данных) · [Установка](#установка-и-запуск) · [Использование](#использование) · [Структура](#структура-проекта) · [Метрики](#метрики-и-результаты) · [Roadmap](#roadmap) · [Участие и контакты](#contributing-license-и-контакты)

## О проекте

В очереди интернет-магазина похожие формулировки могут требовать разных действий. Например, просьба вернуть деньги относится к `get_refund`, а вопрос о ходе возврата — к `track_refund`. Маршрутизатор оценивает входящее сообщение, ранжирует интенты Bitext и связывает их с категориями. Для одиночного запроса Gradio показывает до трёх вариантов. В ecommerce-тесте верный интент вошёл в тройку для **376 из 465** размеченных обращений. [Методика проверки](docs/retail_refinement.md)

- 🧭 **27 интентов и 11 категорий** с оценками модели и поддержкой нескольких просьб в сообщении.
- 🛡️ **Контекстный входной фильтр** предлагает передачу оператору, уточнение или карантин.
- 👤 **Решение оператора** в англоязычной форме Gradio с опциональной записью обратной связи в JSONL.
- 📊 **FastAPI и Prometheus** для одиночных и пакетных запросов, метрик и проверки готовности.

## KPI

| Метрика | Значение | Δ |
| --- | ---: | ---: |
| Ecommerce · верный первый интент | **57,4%** (267/465) | +0,4 п. п. |
| Ecommerce · верный интент в тройке | **80,9%** (376/465) | +2,4 п. п. |
| CLINC150 · верный первый интент, три класса | **96,6%** (86/89) | +18,0 п. п. |
| Bitext test · верный первый интент | **99,6%** (3 110/3 122) | 0,0 п. п. |
| SMS test · спам, предложенный в карантин | **75,9%** (60/79) | +58,2 п. п. |

Δ рассчитана по исходным дробям. Для интентов база сравнения — MiniLM, для карантина — предыдущая версия фильтра. [Отчёт по интентам](reports/retail_refinement.json) · [Отчёт по фильтру](docs/intake_filter.md)

## Дашборды и визуализация

### 1. Динамика качества по версиям

```mermaid
xychart-beta
    title "NeuroCheckout · качество на 28 обращениях"
    x-axis ["Символьный SVC", "MiniLM", "MiniLM + BGE"]
    y-axis "Доля верных ответов, %" 0 --> 100
    bar [28.6, 50.0, 50.0]
    line [42.9, 78.6, 85.7]
```

**NeuroCheckout по порядку версий.** Столбцы показывают Top‑1, линия показывает Top‑3 на одних и тех же 28 обращениях. Верный интент стал чаще попадать в тройку, а две последние версии совпали по Top‑1. [Ранний эксперимент](docs/external_support.md#качество-ответа-приложения) · [Текущая оценка](reports/retail_refinement.json)

### 2. Распределение категорий

```mermaid
pie
    title Bitext · 21 534 исходные реплики
    "PAYMENT" : 4636
    "ACCOUNT" : 4557
    "CONTACT" : 3081
    "INVOICES" : 2443
    "ORDER" : 2256
    "REFUNDS" : 1932
    "Остальные 5 категорий" : 2629
```

**Состав исходного Bitext.** Доли рассчитаны до очистки и разделения. На PAYMENT и ACCOUNT вместе приходится 42,7% реплик, поэтому в отчёте о качестве есть macro‑F1. [Документация Bitext](data/raw/README.txt) · [Распределение по интентам](reports/class_distribution.csv)

### 3. Сравнение версий фильтра

```mermaid
xychart-beta
    title "Доля спама, предложенного в карантин"
    x-axis ["SMS", "YouTube", "Авторские сценарии"]
    y-axis "Доля спама, %" 0 --> 100
    bar [75.9, 62.9, 33.3]
    line [17.7, 20.3, 0.0]
```

**Карантин на трёх тестах.** Столбцы показывают текущий фильтр, линия показывает прежний. На SMS результат вырос с 14 до 60 из 79, а в сценариях поддержки фильтр задержал 4 из 12 спам-сообщений. [Сравнение и ложные срабатывания](docs/intake_filter.md#сравнение-фильтров)

### 4. От тестового корпуса к правильному ответу

```mermaid
flowchart LR
    A["1 190 · весь ecommerce-тест"] --> B["465 · известный интент"]
    A --> C["725 · вне таксономии или неоднозначные"]
    B --> D["376 · верный интент в Top-3"]
    B --> E["89 · верного интента нет в Top-3"]
    D --> F["267 · верный интент на первом месте"]
    D --> G["109 · верный интент на втором или третьем месте"]
```

**Воронка ecommerce-оценки.** Схема показывает, как из полного корпуса получены знаменатели для KPI. Второе и третье места добавили к первому ответу 109 правильных подсказок. [Зафиксированный корпус](data/eval/ecommerce_external_locked.csv) · [Результат](reports/retail_refinement.json)

### 5. Прогресс проекта

```mermaid
timeline
    title Проверяемые вехи
    2026-12-03 : Внешние данные и пилот MiniLM
                : Входной фильтр и SQLite-карантин
    2026-12-04 : Полный англоязычный интерфейс Gradio
                : MiniLM и BGE в текущем демо
```

**Хронология поставки.** Вехи отражают даты коммитов. После появления отдельного фильтра в демо объединили входную проверку, подсказки интентов и решение оператора. [История ветки](https://github.com/SofiCholoian888/support-ticket-router/commits/codex/router-review-fixes/) · [Следующие этапы](#roadmap)

### 6. Архитектура маршрутизации

```mermaid
flowchart TD
    M["Сообщение и контекст"] --> IN["Входной фильтр · контекст и балл спама"]
    IN -->|"FORWARD"| CL["Классификатор · интенты и категории"]
    IN -->|"CLARIFY"| Q["Уточняющий вопрос"]
    IN -->|"QUARANTINE"| DB["SQLite в API enforce"]
    CL --> UI["Gradio · решение оператора"]
    CL --> API["FastAPI · ответ интеграции"]
    UI --> FB["JSONL при включённой записи"]
    API --> P["Prometheus · агрегированные метрики"]
```

**Карта компонентов.** Ветки показывают предложенные действия фильтра. В режиме API `shadow` фактическое действие остаётся `FORWARD`, а рекомендация доступна отдельно. [Контракт фильтра](docs/intake_filter.md#как-подключить)

## Архитектура

| Компонент | Ответственность |
| --- | --- |
| Входной фильтр | Контекст диалога, TF‑IDF и логистическая регрессия. В API режим `enforce` применяет выбранное действие. |
| Классификатор | Текущее демо использует MiniLM + BGE и LinearSVC с калибровкой. Категории определяются реестром Bitext. |
| Gradio | Показывает предложенное действие и интенты. Флаг `--feedback` включает локальную запись решений. |
| FastAPI и Prometheus | API возвращает подсказки и сигнал для очереди. Система поддержки выполняет доставку, Prometheus собирает агрегаты. |

```mermaid
sequenceDiagram
    actor Agent as Оператор
    participant UI as Gradio
    participant Gate as Входной фильтр
    participant Router as Классификатор
    Agent->>UI: Assess ticket
    UI->>Gate: Сообщение и контекст
    Gate-->>UI: Действие и причина
    alt Новый запрос передаётся на разбор
        UI->>Router: Запросить интенты
        Router-->>UI: Интенты, категории и оценки
        UI-->>Agent: Показать подсказки
        Agent->>UI: Confirm decision
    else Уточнение или карантин
        UI-->>Agent: Показать действие фильтра
    end
```

**Сценарий Gradio.** Оператор видит причину решения фильтра до подтверждения маршрута. [Код демо](app.py)

```mermaid
erDiagram
    MESSAGES {
        text id PK
        text request_id UK
        text text
        text reason
        real score
        text model_id
        text created_at
        text released_at
    }
```

**SQLite-карантин.** Единственная таблица `messages` связывает запись с уникальным `request_id` и хранит время выпуска. Повтор запроса с тем же ID и текстом позволяет интеграции получить актуальное действие. [Схема и команды](src/support_router/quarantine.py)

## Источники данных

| Источник | Тип | Ссылка | Лицензия | Частота обновления |
| --- | --- | --- | --- | --- |
| Bitext Customer Support Sample | Обучение, калибровка и тест | [Копия и описание](data/raw/README.txt) | [CDLA‑Sharing 1.0](data/raw/LICENSE.txt) | Снимок 2020 |
| ABCD 1.1 | Разыгранные диалоги, адаптация и оценка | [Зафиксированная версия](https://github.com/asappresearch/abcd/tree/6b8700ce67c6b37b062dd7a60abc76d7ef832a97) | [MIT](data/external_support/LICENSE-ABCD.txt) | Зафиксированный снимок |
| While AI E‑Commerce Intent | Синтетические реплики, обучение | [Зафиксированная версия](https://huggingface.co/datasets/while-ai/ecommerce-intent/tree/d763946298622bef7ee1900f2aec326803769f81) | CC BY 4.0 | Зафиксированный снимок |
| NeuroCheckout | Синтетические сценарии, проверка переноса | [Зафиксированная версия](https://huggingface.co/datasets/neurocheckout-ai/synthetic-ecommerce-support-intents/tree/9348de8280f3dc75537cdd1e9fb61e23a6efec0a) | CC BY 4.0 | Зафиксированный снимок |
| CLINC150 | Внешний тест трёх интентов | [Сопоставленная выборка](data/eval/clinc_retail_transfer.tsv) | [CC BY 3.0](data/eval/LICENSE-CLINC.txt) | Зафиксированный тест |
| Ecommerce challenge | Внешний тест, разметка проекта | [Протокол и исходный датасет](docs/ecommerce_external_benchmark_protocol.md) | MIT у исходного датасета | Зафиксированный тест |
| UCI SMS и YouTube Spam | Обучение и тест фильтра | [SMS](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) · [YouTube](https://archive.ics.uci.edu/dataset/380/youtube+spam+collection) | CC BY 4.0 | Зафиксированные снимки |
| BANKING77 | Внешняя проверка фильтра | [Набор данных](https://huggingface.co/datasets/PolyAI/banking77) | CC BY 4.0 | Зафиксированный тест |
| Авторские сценарии | Дополнительное обучение и раздельные тесты | [Интенты](data/domain_intent/) · [Входной фильтр](data/intake/) | [PLACEHOLDER] | При новых экспериментах |

```mermaid
flowchart LR
    S["Зафиксированные источники"] --> N["Нормализация и контроль пересечений"]
    N --> T["Train · обучение"]
    N --> V["Calibration и dev · настройка"]
    N --> H["Test · отложенные выборки"]
    T --> M["Артефакт модели"]
    V --> M
    H --> E["Оценка через обработчик"]
    M --> E
    E --> R["Отчёты JSON и CSV"]
    R --> D["KPI и графики README"]
```

**Путь данных до дашборда.** Оценка использует загруженный артефакт и тот же обработчик, что и приложение. Таблицы README взяты из сохранённых отчётов. [Воспроизведение эксперимента](docs/retail_refinement.md#reproduction)

## Установка и запуск

Для локального пилота нужны Git, Python 3.11+ и Linux x86‑64 с AVX2. Для контейнерного запуска требуются Docker и Compose. В Colab запустите ячейку ▶ и выберите **Open the full interface in a new tab**. Если публичный туннель недоступен, ячейка предложит личную ссылку и встроенную форму. [Демо в Colab](https://colab.research.google.com/github/SofiCholoian888/support-ticket-router/blob/bd99ed00bc4714176f526bcd7b1979a8326de371/notebooks/Demo_Gradio_Colab.ipynb)

```bash
git clone --branch codex/router-review-fixes https://github.com/SofiCholoian888/support-ticket-router.git
cd support-ticket-router
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api,demo,semantic,dev]'
python app.py --models models/colab
```

Gradio откроется на `http://127.0.0.1:7860`. Для локального API сохраните следующие значения в `.env` в корне проекта.

```dotenv
SUPPORT_ROUTER_MODELS_DIR=./models/colab
SUPPORT_ENCODER_DIR=./models/encoder
SUPPORT_ROUTER_INTAKE_MODE=shadow
ROUTER_LOG_LEVEL=INFO
```

```bash
set -a
source .env
set +a
uvicorn support_router.api:app --host 127.0.0.1 --port 8000
```

Compose собирает API с отдельно обученным символьным LinearSVC. Выполните в активированном окружении из корня проекта.

```bash
python -m support_router.train
docker compose up --build -d
curl --fail http://localhost:8000/ready
```

Swagger UI доступен на порту 8000 по пути `/docs`, Prometheus — на порту 9090. [Compose](docker-compose.yml) · [Настройки мониторинга](monitoring/)

## Использование

С локальным API и настройками `.env` выше проверьте запрос о статусе возврата. Команда выводит выбранные поля настоящего ответа.

```bash
curl -fsS http://127.0.0.1:8000/v1/classify \
  -H 'Content-Type: application/json' \
  -d '{"text":"Where is my refund?"}' |
  python -c 'import json,sys; d=json.load(sys.stdin); c=d["classification"]; print(json.dumps(dict(intent=c["intent"]["label"], category=c["category"]["label"], status=d["status"], review_required=d["review_required"])))'
```

```json
{"intent": "track_refund", "category": "REFUNDS", "status": "MANUAL_REVIEW", "review_required": true}
```

Для нового сообщения с контекстом используйте `POST /v1/intake`. Эта команда показывает, как режим `shadow` обрабатывает число без контекста.

```bash
curl -fsS http://127.0.0.1:8000/v1/intake \
  -H 'Content-Type: application/json' \
  -d '{"text":"123456"}' |
  python -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps({k:d[k] for k in ("mode","action","proposed_action","forward_to_operator","reason")}))'
```

```json
{"mode": "shadow", "action": "FORWARD", "proposed_action": "CLARIFY", "forward_to_operator": true, "reason": "needs_context"}
```

Для пакетной обработки и локального сбора подтверждений доступны команды ниже. Откройте второй процесс на отдельном порту, если основное демо уже запущено. [Контракт API](docs/api.md)

```bash
python app.py --models models/colab --batch reports/app_batch_input.csv --out /tmp/routed.csv
python app.py --models models/colab --port 7861 --feedback var/feedback/reviews.jsonl
```

Результат пакетной команды для приложенного файла — `Classified 19 rows into /tmp/routed.csv`.

## Структура проекта

```text
.
├── app.py                 Gradio, примеры, пакетный CSV
├── src/support_router/    Интенты, API, фильтр, карантин и оценка
├── data/                  Bitext, таксономия и контрольные выборки
├── models/                Готовая модель Colab и ONNX-энкодеры
├── notebooks/             Демо, входной фильтр, EDA и 12 этапов
├── scripts/               Подготовка данных и воспроизводимые оценки
├── reports/               Результаты, предсказания и графики
├── docs/                  Контракты, протоколы и методика
├── monitoring/            Prometheus и правила оповещения
└── tests/                 Проверки артефакта, API и маршрутизации
```

## Метрики и результаты

| Отложенная выборка | Случаи с известным интентом | Top‑1, верно | Top‑3, верно | Macro‑F1 |
| --- | ---: | ---: | ---: | ---: |
| Bitext | 3 122 | 3 110 | 3 120 | 0,991 |
| ABCD, 6 интентов | 99 | 99 | 99 | 1,000 |
| Авторские сценарии | 48 | 40 | 46 | 0,859 |
| CLINC150, 3 интента | 89 | 86 | 89 | 0,977 |
| NeuroCheckout | 28 | 14 | 24 | 0,427 |
| Ecommerce challenge | 465 | 267 | 376 | 0,402 |

Top‑1 и Top‑3 рассчитаны по обращениям с размеченным интентом из таксономии. Macro‑F1 даёт каждому представленному интенту равный вес. Для нескольких просьб весь набор интентов совпал в **9 из 12** сценариев. Внешние выборки отличаются составом классов и происхождением. Качество на потоке реальной поддержки предстоит измерить. [Протокол и отчёт](docs/retail_refinement.md) · [Полные результаты](reports/retail_refinement.json)

## Roadmap

- [x] Сохранить воспроизводимые разбиения Bitext и вывести результаты исследования в ноутбуке.
- [x] Собрать англоязычное демо с входным фильтром, рекомендациями и решением оператора.
- [x] Сравнить MiniLM и MiniLM + BGE на отложенных внешних выборках.
- [ ] Разметить выборку реальных обращений с проверкой двумя разметчиками. Срок [PLACEHOLDER].
- [ ] Измерить долю ошибочных перенаправлений, время разбора и охват в пилоте. Срок [PLACEHOLDER].

## Contributing, License и контакты

**Contributing.** В pull request укажите затронутый компонент, способ проверки и источник новых данных. Для изменений модели приложите сравнение с базой на одинаковых разбиениях.

```bash
python -m pytest -q
ruff check app.py src scripts tests
sha256sum --check docs/ecommerce_external.sha256
```

**License.** Лицензия кода [PLACEHOLDER]. Лицензии данных приведены в таблице выше. Энкодеры поставляются по отдельным лицензиям. [MiniLM · Apache‑2.0](models/encoder/LICENSE) · [BGE · MIT](models/encoder/bge/LICENSE)

**Контакты.** Вопросы и ошибки можно направить через GitHub Issues. Контакт команды [PLACEHOLDER]. Публикуемый отчёт покрытия тестов [PLACEHOLDER]. [GitHub Issues](https://github.com/SofiCholoian888/support-ticket-router/issues)
