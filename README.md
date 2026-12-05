# Support Ticket Intent Classifier

Система разбирает англоязычные обращения в поддержку интернет-магазина и предлагает оператору варианты маршрута. Она различает **27 интентов в 11 категориях**, учитывает несколько просьб в одном сообщении и оценивает, нужен ли уточняющий вопрос или карантин.

[Посмотреть видеодемо](#video-demo) · [Открыть исследование](#research) · [Запустить демо в Colab](https://colab.research.google.com/github/SofiCholoian888/support-ticket-router/blob/90d1b207e95da06c936c9c2bb51cdbefd24b5ca6/notebooks/Demo_Gradio_Colab.ipynb) · [Открыть ноутбук с выводами](notebooks/Этапы_1-12_Colab.ipynb) · [Запустить локально](#quickstart)

**Материалы защиты** · [Презентация, 12 слайдов](docs/defense-slides.pdf) ([PowerPoint](docs/defense-slides.pptx)) · [Текст на 5 минут](PRESENTATION_GUIDE_RU.md) · [Отчёт, 6 страниц](docs/report.pdf)

**«Where is my refund?»** В текущем демо первый вариант — `track_refund` из категории `REFUNDS`. Клиент спрашивает, где деньги по возврату. Просьбе оформить возврат соответствует интент `get_refund`. Оператор видит три подсказки и подтверждает маршрут.

<a name="demo-preview"></a>

[![Англоязычный интерфейс Gradio. Слева вопрос о возврате, справа решение фильтра, три интента и форма подтверждения маршрута](docs/research/gradio-refund.png)](docs/research/gradio-refund.png)

*Текущее демо MiniLM + BGE. На внешней ecommerce-выборке верный интент оказался первым в **267 из 465** случаев и вошёл в тройку в **376 из 465**. Результат относится к обращениям с известным интентом. [Отчёт](docs/retail_refinement.md)*

<a name="video-demo"></a>

## Видеодемонстрация

Запись настоящего англоязычного Gradio с русскими подписями. Вводим новые обращения вручную и смотрим, как модель и входной фильтр отвечают на каждое из них.

[![Фрагмент записи Gradio. Ввод запроса о возврате, рекомендации модели и подтверждение оператором](docs/research/router-demo-preview.gif)](docs/research/router-demo.mp4?raw=true)

**[Полная запись · 59 секунд · MP4](docs/research/router-demo.mp4?raw=true)** · [Файл видео в репозитории](docs/research/router-demo.mp4)

| Сценарий в записи | Что видно в Gradio |
| --- | --- |
| Возврат на карту за наушники | Модель предлагает `track_refund`, оператор выбирает его из списка и подтверждает решение. |
| Пароль и счёт в одной реплике | Приложение показывает оба интента — `recover_password` и `get_invoice`. |
| Письмо с обещанием приза | Фильтр показывает балл спама выше порога и рекомендует карантин. |
| Жалоба на мошенническую рассылку | Фильтр пропускает жалобу оператору. |
| Число `572913` без контекста | Приложение показывает уточняющий вопрос. |
| То же число после запроса номера заказа | Приложение распознаёт ответ на предыдущую реплику и предлагает продолжить текущий диалог. |
| Обращение о доставке на испанском | Оператор видит сообщение о ручной проверке без надёжной подсказки по интенту. |

<a name="research"></a>

## Исследование в 12 этапах

| Данные | Модель | Приложение и проверка |
| --- | --- | --- |
| [01 · Задача](#stage-01) | [05 · Базовые модели](#stage-05) | [09 · Интерфейс оператора](#stage-09) |
| [02 · Знакомство с данными](#stage-02) | [06 · Выбор модели](#stage-06) | [10 · Интеграция](#stage-10) |
| [03 · Разведочный анализ](#stage-03) | [07 · Ошибки и уверенность](#stage-07) | [11 · Внешнее тестирование](#stage-11) |
| [04 · Очистка и разбиение](#stage-04) | [08 · Обработка обращения](#stage-08) | [12 · Итоги и воспроизведение](#stage-12) |

Этапы 6–12 оценивают и проверяют **тот же артефакт MiniLM + BGE**, который запускается в демо. На этапах 5–6 сохранены базовые эксперименты, на которых видно, с чем сравнивали текущую модель. Графики на основной странице взяты из ноутбука в исходном разрешении. [Указатель 61 ячейки с выводом](#output-index) · [Что вошло в текущую версию демо](#current-demo)

<a name="stage-01"></a>

## 01 · Какую задачу решаем

Категория отвечает на вопрос «в какую область поддержки относится сообщение», а **интент** описывает просьбу точнее. Например, `get_invoice` и `check_invoices` входят в одну категорию `INVOICES`. Таксономия связывает каждый интент с одной родительской категорией. Система может выделить несколько намерений, а оператора оставляет в контуре подтверждения.

Зафиксированный прогон использовал **Python 3.12.14**, пакет **4.0.0** и таксономию **`bitext-sample-2020-v1`**. Версия таксономии нужна, чтобы результаты обучения, модель и ответы API описывали одни и те же классы. [Таксономия](docs/bitext_taxonomy.md) · [Реализация](src/support_router/taxonomy.py) · [Окружение](pyproject.toml)

<a name="outputs-01"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 1 (1)</summary>

#### Позиция 1 · Ячейка 1: Подготовка окружения

~~~~text
Этап 1 · Python 3.12.14 · версия пакета 4.0.0
Репозиторий codex/router-review-fixes
Таксономия bitext-sample-2020-v1
Текущая модель демо: models/colab
~~~~

</details>

<a name="stage-02"></a>

## 02 · Что находится в исходных данных

Bitext Customer Support Sample (2020) содержит **21 534** англоязычные реплики. В строке *“I have no online account, open one, please”* реплика хранится в `utterance`, просьба обозначена `create_account`, область поддержки — `ACCOUNT`, а `BPLC` описывает языковые особенности текста.

В корпусе используются 12 лингвистических флагов. Например, `L` обозначает лексические вариации, `I` — вопросительное построение, `Z` — орфографический или пунктуационный шум. У одной строки бывает несколько флагов. Эти метаданные нужны для диагностики по подвыборкам. Бизнес-приоритет задаётся отдельно от разметки Bitext.

| Проверка исходного CSV | Результат |
| --- | ---: |
| Пустые тексты | 0 |
| Строки с распознанными плейсхолдерами | 0 |
| Повторы по `utterance` | 21 |
| Полные дубликаты строк | 12 |
| Строки с флагом шума `Z` | 3 412 (15,8%) |

[![Две гистограммы длины обращения Bitext в словах и символах](docs/research/bitext-lengths.png)](docs/research/bitext-lengths.png)

**Длина реплик Bitext.** Слева показано число слов, справа — число символов. Типичная реплика короткая: медианы составляют **10 слов** и **51 символ**. Короткие обращения нужно отдельно проверить перед очисткой. [Описание и лицензия корпуса](data/raw/README.txt) · [CDLA‑Sharing 1.0](data/raw/LICENSE.txt)

<a name="outputs-02"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 2 (7)</summary>

#### Позиция 3 · Ячейка 2: Загрузка датасета

~~~~text
Bitext Sample 2020: 21,534 строк
SHA-256 19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b
~~~~

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>flags</th>
      <th>utterance</th>
      <th>category</th>
      <th>intent</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>BILC</td>
      <td>I don't have an online account, what do I have...</td>
      <td>ACCOUNT</td>
      <td>create_account</td>
    </tr>
    <tr>
      <th>1</th>
      <td>BILQZ</td>
      <td>can you tell me if i can regisger two accounts...</td>
      <td>ACCOUNT</td>
      <td>create_account</td>
    </tr>
    <tr>
      <th>2</th>
      <td>BPLC</td>
      <td>I have no online account, open one, please</td>
      <td>ACCOUNT</td>
      <td>create_account</td>
    </tr>
    <tr>
      <th>3</th>
      <td>BIPLD</td>
      <td>could you ask an agent how to open an account,...</td>
      <td>ACCOUNT</td>
      <td>create_account</td>
    </tr>
    <tr>
      <th>4</th>
      <td>BLQC</td>
      <td>i want an online account, create one</td>
      <td>ACCOUNT</td>
      <td>create_account</td>
    </tr>
    <tr>
      <th>5</th>
      <td>BSLC</td>
      <td>i want an account, i need help opening one</td>
      <td>ACCOUNT</td>
      <td>create_account</td>
    </tr>
    <tr>
      <th>6</th>
      <td>BLZ</td>
      <td>tell me if I can register  two online accounts...</td>
      <td>ACCOUNT</td>
      <td>create_account</td>
    </tr>
    <tr>
      <th>7</th>
      <td>BPLQ</td>
      <td>i want to know if i could create two profiles ...</td>
      <td>ACCOUNT</td>
      <td>create_account</td>
    </tr>
  </tbody>
</table>

#### Позиция 4 · Ячейка 3: Примеры интентов по категориям

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>category</th>
      <th>intent</th>
      <th>n_intents</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ACCOUNT</td>
      <td>[create_account, delete_account, edit_account,...</td>
      <td>6</td>
    </tr>
    <tr>
      <th>1</th>
      <td>CANCELLATION_FEE</td>
      <td>[check_cancellation_fee]</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>CONTACT</td>
      <td>[contact_customer_service, contact_human_agent]</td>
      <td>2</td>
    </tr>
    <tr>
      <th>3</th>
      <td>DELIVERY</td>
      <td>[delivery_options, delivery_period]</td>
      <td>2</td>
    </tr>
    <tr>
      <th>4</th>
      <td>FEEDBACK</td>
      <td>[complaint, review]</td>
      <td>2</td>
    </tr>
    <tr>
      <th>5</th>
      <td>INVOICES</td>
      <td>[check_invoices, get_invoice]</td>
      <td>2</td>
    </tr>
    <tr>
      <th>6</th>
      <td>NEWSLETTER</td>
      <td>[newsletter_subscription]</td>
      <td>1</td>
    </tr>
    <tr>
      <th>7</th>
      <td>ORDER</td>
      <td>[cancel_order, change_order, place_order, trac...</td>
      <td>4</td>
    </tr>
    <tr>
      <th>8</th>
      <td>PAYMENT</td>
      <td>[check_payment_methods, payment_issue]</td>
      <td>2</td>
    </tr>
    <tr>
      <th>9</th>
      <td>REFUNDS</td>
      <td>[check_refund_policy, get_refund, track_refund]</td>
      <td>3</td>
    </tr>
    <tr>
      <th>10</th>
      <td>SHIPPING</td>
      <td>[change_shipping_address, set_up_shipping_addr...</td>
      <td>2</td>
    </tr>
  </tbody>
</table>

~~~~text

Всего категорий: 11
Всего интентов: 27
~~~~

#### Позиция 5 · Ячейка 4: Примеры флагов

~~~~text
Уникальных непустых значений flags: 511
Примеры (первые 30): ['BILC', 'BILQZ', 'BPLC', 'BIPLD', 'BLQC', 'BSLC', 'BLZ', 'BPLQ', 'BIMLQW', 'BMLQ', 'BIL', 'BILQC', 'BMQ', 'BILCZ', 'BL', 'BPL', 'BSLCZ', 'BLC', 'BLQ', 'BSLQ', 'BML', 'BIC', 'BLQCZ', 'BPSLQWC', 'BI', 'BSLEQCZ', 'BILQ', 'BPLQD', 'BILEQC', 'BPML']
~~~~

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>flag</th>
      <th>definition_from_Bitext</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>B</td>
      <td>Basic syntactic structure</td>
    </tr>
    <tr>
      <th>1</th>
      <td>S</td>
      <td>Syntactic structure</td>
    </tr>
    <tr>
      <th>2</th>
      <td>L</td>
      <td>Lexical variation (synonyms)</td>
    </tr>
    <tr>
      <th>3</th>
      <td>M</td>
      <td>Morphological variation (plurals, tenses)</td>
    </tr>
    <tr>
      <th>4</th>
      <td>I</td>
      <td>Interrogative structure</td>
    </tr>
    <tr>
      <th>5</th>
      <td>C</td>
      <td>Complex/Coordinated syntactic structure</td>
    </tr>
    <tr>
      <th>6</th>
      <td>P</td>
      <td>Politeness variation</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Q</td>
      <td>Colloquial variation</td>
    </tr>
    <tr>
      <th>8</th>
      <td>W</td>
      <td>Offensive language</td>
    </tr>
    <tr>
      <th>9</th>
      <td>E</td>
      <td>Expanded abbreviations</td>
    </tr>
    <tr>
      <th>10</th>
      <td>D</td>
      <td>Indirect speech</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Z</td>
      <td>Noise (spelling, punctuation)</td>
    </tr>
  </tbody>
</table>

~~~~text
Строк без распознанных буквенных флагов: 0
Неизвестные документации коды: []
~~~~

#### Позиция 6 · Ячейка 5: Проверка плейсхолдеров

~~~~text
Строк с плейсхолдерами: 0 (0.00%)
~~~~

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>utterance</th>
    </tr>
  </thead>
  <tbody>
  </tbody>
</table>

#### Позиция 7 · Ячейка 6: Дубликаты и пустые тексты

~~~~text
Дубликаты по utterance: 21
Полные дубликаты:       12
Пустые тексты:          0
Utterance с конфликтом категорий: 0
~~~~

#### Позиция 8 · Ячейка 7: Длины текстов

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n_words</th>
      <th>n_chars</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>21534.00</td>
      <td>21534.00</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>10.86</td>
      <td>52.54</td>
    </tr>
    <tr>
      <th>std</th>
      <td>3.72</td>
      <td>16.79</td>
    </tr>
    <tr>
      <th>min</th>
      <td>2.00</td>
      <td>10.00</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>8.00</td>
      <td>41.00</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>10.00</td>
      <td>51.00</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>13.00</td>
      <td>61.00</td>
    </tr>
    <tr>
      <th>max</th>
      <td>28.00</td>
      <td>128.00</td>
    </tr>
  </tbody>
</table>

[Исходный график в полном разрешении](docs/research/bitext-lengths.png)

#### Позиция 9 · Ячейка 8: Частоты отдельных флагов

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>flag_char</th>
      <th>meaning</th>
      <th>n_utterances</th>
      <th>share_of_rows</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>B</td>
      <td>Basic syntactic structure</td>
      <td>21534</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>L</td>
      <td>Lexical variation (synonyms)</td>
      <td>18752</td>
      <td>0.870809</td>
    </tr>
    <tr>
      <th>2</th>
      <td>I</td>
      <td>Interrogative structure</td>
      <td>12766</td>
      <td>0.592830</td>
    </tr>
    <tr>
      <th>3</th>
      <td>C</td>
      <td>Complex/Coordinated syntactic structure</td>
      <td>10911</td>
      <td>0.506687</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Q</td>
      <td>Colloquial variation</td>
      <td>9552</td>
      <td>0.443578</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Z</td>
      <td>Noise (spelling, punctuation)</td>
      <td>3412</td>
      <td>0.158447</td>
    </tr>
    <tr>
      <th>6</th>
      <td>P</td>
      <td>Politeness variation</td>
      <td>2888</td>
      <td>0.134113</td>
    </tr>
    <tr>
      <th>7</th>
      <td>M</td>
      <td>Morphological variation (plurals, tenses)</td>
      <td>2836</td>
      <td>0.131699</td>
    </tr>
    <tr>
      <th>8</th>
      <td>D</td>
      <td>Indirect speech</td>
      <td>2596</td>
      <td>0.120554</td>
    </tr>
    <tr>
      <th>9</th>
      <td>S</td>
      <td>Syntactic structure</td>
      <td>1884</td>
      <td>0.087490</td>
    </tr>
    <tr>
      <th>10</th>
      <td>W</td>
      <td>Offensive language</td>
      <td>1047</td>
      <td>0.048621</td>
    </tr>
    <tr>
      <th>11</th>
      <td>E</td>
      <td>Expanded abbreviations</td>
      <td>392</td>
      <td>0.018204</td>
    </tr>
  </tbody>
</table>

~~~~text
Сумма долей может быть >100%: у обращения может быть несколько языковых флагов.
~~~~

</details>

<a name="stage-03"></a>

## 03 · Какие закономерности видны в корпусе

### Дисбаланс и повторяющиеся формулировки

[![Частоты 11 категорий и 27 интентов в Bitext](docs/research/bitext-distributions.png)](docs/research/bitext-distributions.png)

**Категории и интенты.** Слева 11 категорий, справа 27 интентов. `payment_issue` встречается примерно в **121 раз** чаще `cancel_order`. Поэтому дальше команда смотрит и общую долю правильных ответов, и **macro‑F1**, которая даёт каждому представленному классу равный вес. Проверка `lower + strip` нашла **1 778** повторов без конфликтов меток в этих группах. [Распределение по интентам](reports/class_distribution.csv)

### Лексика и маркеры

[![Общее облако частотных слов в Bitext](docs/research/bitext-word-cloud.png)](docs/research/bitext-word-cloud.png)

**Облако всего корпуса.** Крупные слова часто встречаются в Bitext. Слова *want*, *ask* и *help* проходят через разные категории, поэтому сами по себе слабо объясняют, о чём запрос.

[![Отдельные облака слов для всех 11 категорий Bitext](docs/research/bitext-category-word-clouds.png)](docs/research/bitext-category-word-clouds.png)

**Облака по категориям.** Для счетов выделяются *bill* и *invoice*, для доставки — *shipping* и *address*. Частоты слов и биграмм в раскрываемом выводе позволяют проверить эти наблюдения численно. Таблица маркеров показывает, насколько слово характерно для категории и где встречается в соседних классах.

### Похожие категории и языковые флаги

[![Тепловая карта косинусного сходства категорий Bitext](docs/research/bitext-category-similarity.png)](docs/research/bitext-category-similarity.png)

**Косинусное сходство TF‑IDF-центроидов.** Чем выше число, тем ближе среднее словарное представление двух категорий. Среди разных классов выше всего оказались `INVOICES ↔ ORDER` (**0,283**), `CONTACT ↔ FEEDBACK` (**0,236**) и `INVOICES ↔ REFUNDS` (**0,230**). Это ориентиры для проверки ошибок на этапе 7. Таблица Cramér’s V и скорректированных p-value описывает связь языковых флагов с категориями в самом корпусе. Влияние флагов на качество изучается отдельно на этапе 5.

<a name="outputs-03"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 3 (9)</summary>

#### Позиция 11 · Ячейка 9: Распределение категорий и интентов

[Исходный график в полном разрешении](docs/research/bitext-distributions.png)

~~~~text
Соотношение самого большого и самого маленького интента: 121.28:1
~~~~

#### Позиция 12 · Ячейка 10: Дубликаты — подробно

~~~~text
Нормализованные дубликаты: 1778
Конфликты по категории: 0
Конфликты по интенту:   0

Топ-10 повторяющихся текстов:
  4× i purchased an item, what do i have to do to modify my purchase?
  4× i purchased an item, what can i do to modify my purchase?
  4× i ordered something, how do i change my order?
  3× i bought an item, i need help modifying my purchase
  3× i want to check the cancellation fee
  3× i ordered something, how can i modify my purchase?
  3× can you ask an agent if i can request some bills?
  3× i want to know if i can see some bills
  3× i bought something, what do i have to do to change my order?
  3× i purchased an item, how do i change my purchase?
~~~~

#### Позиция 13 · Ячейка 11: Топ слов и биграмм по категориям

~~~~text

--- ACCOUNT (n=4557) ---
Unigrams: [('account', np.int64(2760)), ('want', np.int64(1044)), ('user', np.int64(944)), ('online', np.int64(917)), ('create', np.int64(815)), ('profile', np.int64(765)), ('email', np.int64(687)), ('password', np.int64(620))]
Bigrams:  [('user account', np.int64(804)), ('online account', np.int64(753)), ('ask agent', np.int64(350)), ('email address', np.int64(345)), ('single email', np.int64(344))]

--- CANCELLATION_FEE (n=360) ---
Unigrams: [('cancellation', np.int64(343)), ('check', np.int64(95)), ('fee', np.int64(94)), ('penalty', np.int64(93)), ('view', np.int64(89)), ('penalties', np.int64(88)), ('want', np.int64(83)), ('fees', np.int64(82))]
Bigrams:  [('check cancellation', np.int64(91)), ('cancellation fee', np.int64(90)), ('cancellation penalty', np.int64(90)), ('cancellation penalties', np.int64(85)), ('view cancellation', np.int64(78))]

--- CONTACT (n=3081) ---
Unigrams: [('service', np.int64(1367)), ('customer', np.int64(1317)), ('contact', np.int64(900)), ('client', np.int64(696)), ('information', np.int64(647)), ('support', np.int64(641)), ('want', np.int64(632)), ('human', np.int64(509))]
Bigrams:  [('client service', np.int64(681)), ('customer service', np.int64(666)), ('customer support', np.int64(626)), ('contact customer', np.int64(382)), ('need information', np.int64(260))]

--- DELIVERY (n=501) ---
Unigrams: [('delivery', np.int64(418)), ('options', np.int64(353)), ('ticket', np.int64(235)), ('check', np.int64(110)), ('want', np.int64(105)), ('agent', np.int64(93)), ('ask', np.int64(93)), ('view', np.int64(83))]
Bigrams:  [('delivery options', np.int64(180)), ('ticket delivery', np.int64(176)), ('ask agent', np.int64(91)), ('options ticket', np.int64(85)), ('options delivery', np.int64(80))]
~~~~

#### Позиция 14 · Ячейка 12: ОБЛАКО СЛОВ

[Исходный график в полном разрешении](docs/research/bitext-word-cloud.png)

#### Позиция 15 · Ячейка 13: Облако слов по классам

[Исходный график в полном разрешении](docs/research/bitext-category-word-clouds.png)

#### Позиция 16 · Ячейка 14: Доля текстов с ключевыми маркерами

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>payment</th>
      <th>error</th>
      <th>account</th>
      <th>invoice</th>
      <th>order</th>
      <th>refund</th>
      <th>reimbursement</th>
      <th>delivery</th>
      <th>address</th>
      <th>complaint</th>
    </tr>
    <tr>
      <th>category</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ACCOUNT</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.696</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.077</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>CANCELLATION_FEE</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>CONTACT</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.103</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>DELIVERY</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.838</td>
      <td>0.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>FEEDBACK</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.554</td>
    </tr>
    <tr>
      <th>INVOICES</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.489</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>NEWSLETTER</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>ORDER</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.442</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.061</td>
      <td>0.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>PAYMENT</th>
      <td>0.565</td>
      <td>0.272</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.139</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>REFUNDS</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.424</td>
      <td>0.416</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>SHIPPING</th>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.981</td>
      <td>0.000</td>
    </tr>
  </tbody>
</table>

#### Позиция 17 · Ячейка 15: Похожие классы (косинусное сходство)

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>category_a</th>
      <th>category_b</th>
      <th>cosine</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>41</th>
      <td>INVOICES</td>
      <td>ORDER</td>
      <td>0.283</td>
    </tr>
    <tr>
      <th>20</th>
      <td>CONTACT</td>
      <td>FEEDBACK</td>
      <td>0.236</td>
    </tr>
    <tr>
      <th>43</th>
      <td>INVOICES</td>
      <td>REFUNDS</td>
      <td>0.230</td>
    </tr>
    <tr>
      <th>40</th>
      <td>INVOICES</td>
      <td>NEWSLETTER</td>
      <td>0.175</td>
    </tr>
    <tr>
      <th>30</th>
      <td>DELIVERY</td>
      <td>ORDER</td>
      <td>0.173</td>
    </tr>
    <tr>
      <th>50</th>
      <td>ORDER</td>
      <td>REFUNDS</td>
      <td>0.160</td>
    </tr>
    <tr>
      <th>13</th>
      <td>CANCELLATION_FEE</td>
      <td>INVOICES</td>
      <td>0.151</td>
    </tr>
    <tr>
      <th>21</th>
      <td>CONTACT</td>
      <td>INVOICES</td>
      <td>0.148</td>
    </tr>
    <tr>
      <th>4</th>
      <td>ACCOUNT</td>
      <td>INVOICES</td>
      <td>0.143</td>
    </tr>
    <tr>
      <th>28</th>
      <td>DELIVERY</td>
      <td>INVOICES</td>
      <td>0.141</td>
    </tr>
  </tbody>
</table>

#### Позиция 18 · Ячейка 16: Тепловая карта сходства классов

[Исходный график в полном разрешении](docs/research/bitext-category-similarity.png)

#### Позиция 19 · Ячейка 17: Флаги по категориям

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>flag</th>
      <th>meaning</th>
      <th>n_rows_with_flag</th>
      <th>share</th>
      <th>cramers_v</th>
      <th>p_value</th>
      <th>p_fdr_bh</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3</th>
      <td>M</td>
      <td>Morphological variation (plurals, tenses)</td>
      <td>2836</td>
      <td>0.131699</td>
      <td>0.422072</td>
      <td>0.000000e+00</td>
      <td>0.000000e+00</td>
    </tr>
    <tr>
      <th>1</th>
      <td>S</td>
      <td>Syntactic structure</td>
      <td>1884</td>
      <td>0.087490</td>
      <td>0.391414</td>
      <td>0.000000e+00</td>
      <td>0.000000e+00</td>
    </tr>
    <tr>
      <th>5</th>
      <td>C</td>
      <td>Complex/Coordinated syntactic structure</td>
      <td>10911</td>
      <td>0.506687</td>
      <td>0.268414</td>
      <td>0.000000e+00</td>
      <td>0.000000e+00</td>
    </tr>
    <tr>
      <th>2</th>
      <td>L</td>
      <td>Lexical variation (synonyms)</td>
      <td>18752</td>
      <td>0.870809</td>
      <td>0.178572</td>
      <td>4.542414e-141</td>
      <td>1.249164e-140</td>
    </tr>
    <tr>
      <th>10</th>
      <td>D</td>
      <td>Indirect speech</td>
      <td>2596</td>
      <td>0.120554</td>
      <td>0.131077</td>
      <td>2.278700e-73</td>
      <td>5.013140e-73</td>
    </tr>
    <tr>
      <th>4</th>
      <td>I</td>
      <td>Interrogative structure</td>
      <td>12766</td>
      <td>0.592830</td>
      <td>0.110722</td>
      <td>6.170582e-51</td>
      <td>1.131273e-50</td>
    </tr>
    <tr>
      <th>9</th>
      <td>E</td>
      <td>Expanded abbreviations</td>
      <td>392</td>
      <td>0.018204</td>
      <td>0.106678</td>
      <td>5.927337e-47</td>
      <td>9.314387e-47</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Q</td>
      <td>Colloquial variation</td>
      <td>9552</td>
      <td>0.443578</td>
      <td>0.068472</td>
      <td>3.500819e-17</td>
      <td>4.813627e-17</td>
    </tr>
    <tr>
      <th>6</th>
      <td>P</td>
      <td>Politeness variation</td>
      <td>2888</td>
      <td>0.134113</td>
      <td>0.017669</td>
      <td>7.513585e-01</td>
      <td>8.670247e-01</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Z</td>
      <td>Noise (spelling, punctuation)</td>
      <td>3412</td>
      <td>0.158447</td>
      <td>0.017124</td>
      <td>7.882043e-01</td>
      <td>8.670247e-01</td>
    </tr>
    <tr>
      <th>8</th>
      <td>W</td>
      <td>Offensive language</td>
      <td>1047</td>
      <td>0.048621</td>
      <td>0.005687</td>
      <td>9.999681e-01</td>
      <td>9.999681e-01</td>
    </tr>
    <tr>
      <th>0</th>
      <td>B</td>
      <td>Basic syntactic structure</td>
      <td>21534</td>
      <td>1.000000</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>

~~~~text
Связи с категориями описывают структуру Bitext и НЕ подтверждают причинное влияние флага на качество.
~~~~

#### Выводы по этапам 2–3

В Bitext 21 534 фразы, 11 категорий и 27 интентов. Интент payment_issue встречается в 121 раз чаще cancel_order. Поэтому дальше показываем macro-F1, полноту и число примеров по каждому интенту. Облака слов, маркеры и флаги описывают шаблонный корпус. Матрица ошибок покажет, какие интенты путает модель.

</details>

<a name="stage-04"></a>

## 04 · Как очищали тексты и проверяли разбиение

Предобработка приводит регистр и пробелы к единому виду, раскрывает отрицания и убирает плейсхолдеры. Например, `I can't log in` превращается в `i can not log in`, а `Invoice for {{Order Number}}` — в `invoice for`. Семь коротких реплик, включая `refund policy`, сохранили. После полной очистки осталось **19 700** уникальных фраз.

```mermaid
flowchart LR
    Raw["21 534 исходные строки"] --> Clean["19 700 уникальных фраз"]
    Clean --> Groups["Группы близких формулировок"]
    Groups --> Train["Train · 11 749"]
    Groups --> Cal["Calibration · 2 418"]
    Groups --> Val["Validation · 2 411"]
    Groups --> Test["Test · 3 122"]
```

**Функция каждой выборки.** Train обучает модель, calibration настраивает вероятности, validation используется для сравнения и диагностики, test резервируется для отдельной оценки. Все 27 интентов представлены в каждой части.

**Проверка утечки.** Во всех шести парах выборок пересечения по нормализованному тексту, идентификатору строки и группе равны нулю. При этом **388 из 3 122** тестовых фраз имеют лексическое сходство с train не ниже 0,85 по использованной проверке. Это причина вынести оценку переноса на внешний корпус. [Разбиение и очистка](src/support_router/data.py) · [Протокол оценки](docs/evaluation_protocol.md)

<a name="outputs-04"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 4 (6)</summary>

#### Позиция 22 · Ячейка 18: Очистка данных

~~~~text
Дубликаты lower+strip: 1778
Пустые/пропущенные: 0
Конфликтов категорий: 0
~~~~

#### Позиция 23 · Ячейка 19: Функция preprocess()

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>raw</th>
      <th>normalized</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>I can't log in</td>
      <td>i can not log in</td>
    </tr>
    <tr>
      <th>1</th>
      <td>I can log in</td>
      <td>i can log in</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Invoice for {{Order Number}}</td>
      <td>invoice for</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Invoice for {Order Number}</td>
      <td>invoice for</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Invoice for &lt;Order Number&gt;</td>
      <td>invoice for</td>
    </tr>
    <tr>
      <th>5</th>
      <td>HELLO   there</td>
      <td>hello there</td>
    </tr>
  </tbody>
</table>

#### Позиция 24 · Ячейка 20: Очистка и подготовка к сплиту

~~~~text
raw_rows                                                               21534
clean_rows                                                             19700
deduplicated_rows                                                       1834
short_rows_retained                                                        7
flags_policy               union_of_unique_parsed_flags_for_identical_nor...
unrecognized_flag_codes                                                   []
short_policy                 retained_in_main_splits_and_reported_as_a_slice
Name: cleaning, dtype: object
~~~~

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>utterance</th>
      <th>category</th>
      <th>intent</th>
      <th>n_words</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1073</th>
      <td>can Iregister?</td>
      <td>ACCOUNT</td>
      <td>create_account</td>
      <td>2</td>
    </tr>
    <tr>
      <th>3852</th>
      <td>registration issue</td>
      <td>ACCOUNT</td>
      <td>registration_problems</td>
      <td>2</td>
    </tr>
    <tr>
      <th>3854</th>
      <td>registration issues</td>
      <td>ACCOUNT</td>
      <td>registration_problems</td>
      <td>2</td>
    </tr>
    <tr>
      <th>3857</th>
      <td>registration problem</td>
      <td>ACCOUNT</td>
      <td>registration_problems</td>
      <td>2</td>
    </tr>
    <tr>
      <th>6772</th>
      <td>contact someone</td>
      <td>CONTACT</td>
      <td>contact_human_agent</td>
      <td>2</td>
    </tr>
    <tr>
      <th>12188</th>
      <td>change  myorder</td>
      <td>ORDER</td>
      <td>change_order</td>
      <td>2</td>
    </tr>
    <tr>
      <th>18225</th>
      <td>refund policy</td>
      <td>REFUNDS</td>
      <td>check_refund_policy</td>
      <td>2</td>
    </tr>
  </tbody>
</table>

~~~~text
Коротких обращений сохранено: 7
~~~~

#### Позиция 25 · Ячейка 21: Разбиение по группам похожих фраз

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>строк</th>
      <th>интентов</th>
      <th>групп</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>train</th>
      <td>11749</td>
      <td>27</td>
      <td>2041</td>
    </tr>
    <tr>
      <th>calibration</th>
      <td>2418</td>
      <td>27</td>
      <td>511</td>
    </tr>
    <tr>
      <th>val</th>
      <td>2411</td>
      <td>27</td>
      <td>547</td>
    </tr>
    <tr>
      <th>test</th>
      <td>3122</td>
      <td>27</td>
      <td>547</td>
    </tr>
  </tbody>
</table>

#### Позиция 26 · Ячейка 22: Проверка на утечку (после дедупликации)

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>text</th>
      <th>row_id</th>
      <th>group</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>train__calibration</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>train__val</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>train__test</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>calibration__val</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>calibration__test</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>val__test</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n</th>
      <th>mean</th>
      <th>p95</th>
      <th>n_ge_085</th>
      <th>n_ge_090</th>
      <th>method</th>
      <th>warning</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>calibration</th>
      <td>2418</td>
      <td>0.774748</td>
      <td>0.858074</td>
      <td>175</td>
      <td>37</td>
      <td>train-only max(word_1_2, char_wb_3_5)</td>
      <td>Residual lexical similarity remains possible; ...</td>
    </tr>
    <tr>
      <th>val</th>
      <td>2411</td>
      <td>0.775303</td>
      <td>0.868262</td>
      <td>266</td>
      <td>37</td>
      <td>train-only max(word_1_2, char_wb_3_5)</td>
      <td>Residual lexical similarity remains possible; ...</td>
    </tr>
    <tr>
      <th>test</th>
      <td>3122</td>
      <td>0.777775</td>
      <td>0.875598</td>
      <td>388</td>
      <td>39</td>
      <td>train-only max(word_1_2, char_wb_3_5)</td>
      <td>Residual lexical similarity remains possible; ...</td>
    </tr>
  </tbody>
</table>

#### Позиция 27 · Ячейка 23: Сохранение сплитов

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>назначение</th>
      <th>SHA-256</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>train</th>
      <td>model fitting</td>
      <td>afca20259836113a0fe5d8dd23f88431db9d880e575e62...</td>
    </tr>
    <tr>
      <th>calibration</th>
      <td>probability calibration only</td>
      <td>cdc9f9f76696b3b7789383e5dacf457c601bc0c419dd77...</td>
    </tr>
    <tr>
      <th>val</th>
      <td>model selection and development diagnostics</td>
      <td>bbcc0a332778f671f61533bbb172b9fc5a341a48a013fc...</td>
    </tr>
    <tr>
      <th>test</th>
      <td>one-time final in-corpus evaluation</td>
      <td>542f5ce1c84f4de7eff94a273723297a809409ddcaf194...</td>
    </tr>
  </tbody>
</table>

~~~~text
Манифест сохранён вместе с частями данных в рабочей папке прогона.
~~~~

#### Выводы по этапу 4

После очистки осталось 19 700 уникальных фраз. Пересечения по тексту, идентификатору и группе отсутствуют. Лексическое сходство части фраз с обучающей выборкой остаётся высоким. Независимую проверку переноса рассматриваем на этапе 11.

</details>

<a name="stage-05"></a>

## 05 · Какого качества достигают базовые модели

| Модель | Accuracy на Bitext validation | Macro‑F1 |
| --- | ---: | ---: |
| Константный прогноз частого класса | 4,69% | 0,0033 |
| Словарный TF‑IDF + Logistic Regression | 97,80% | 0,9697 |

TF‑IDF повышает вес слов и сочетаний, которые характерны для конкретного текста. В приложенном выводе видны признаки по каждому интенту, например `password` у восстановления пароля. Отдельная проверка по флагу `Z` показала macro‑F1 **0,9822** на 1 952 фразах без флага и **0,9199** на 459 фразах с флагом. В обеих подвыборках присутствовали 26 интентов.

[![Изменение macro-F1 базовой модели при увеличении обучающей части](docs/research/baseline-learning-curve.png)](docs/research/baseline-learning-curve.png)

**Кривая обучения с групповым разбиением.** Горизонтальная ось показывает объём обучающих фраз, вертикальная — macro‑F1. Оранжевая линия на групповой проверке растёт с объёмом train. Это наблюдение относится к Bitext. Архивный LOIO отвечает на отдельный вопрос: насколько хорошо модель распознаёт *категорию*, если целый интент исключён из обучения. Результаты LOIO и состав группового разбиения приведены в выводах этапа. [Модели](src/support_router/models.py)

<a name="outputs-05"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 5 (9)</summary>

#### Позиция 30 · Ячейка 24: Загрузка сплитов из data/processed

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>validation support</th>
    </tr>
    <tr>
      <th>intent</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>contact_human_agent</th>
      <td>260</td>
    </tr>
    <tr>
      <th>track_order</th>
      <td>252</td>
    </tr>
    <tr>
      <th>get_refund</th>
      <td>219</td>
    </tr>
    <tr>
      <th>create_account</th>
      <td>171</td>
    </tr>
    <tr>
      <th>get_invoice</th>
      <td>155</td>
    </tr>
    <tr>
      <th>check_invoices</th>
      <td>150</td>
    </tr>
    <tr>
      <th>review</th>
      <td>141</td>
    </tr>
    <tr>
      <th>recover_password</th>
      <td>139</td>
    </tr>
    <tr>
      <th>contact_customer_service</th>
      <td>132</td>
    </tr>
    <tr>
      <th>complaint</th>
      <td>131</td>
    </tr>
    <tr>
      <th>delete_account</th>
      <td>122</td>
    </tr>
    <tr>
      <th>payment_issue</th>
      <td>113</td>
    </tr>
    <tr>
      <th>track_refund</th>
      <td>110</td>
    </tr>
    <tr>
      <th>check_refund_policy</th>
      <td>74</td>
    </tr>
    <tr>
      <th>change_order</th>
      <td>60</td>
    </tr>
    <tr>
      <th>switch_account</th>
      <td>45</td>
    </tr>
    <tr>
      <th>check_payment_methods</th>
      <td>32</td>
    </tr>
    <tr>
      <th>newsletter_subscription</th>
      <td>30</td>
    </tr>
    <tr>
      <th>edit_account</th>
      <td>23</td>
    </tr>
    <tr>
      <th>registration_problems</th>
      <td>16</td>
    </tr>
    <tr>
      <th>check_cancellation_fee</th>
      <td>10</td>
    </tr>
    <tr>
      <th>place_order</th>
      <td>7</td>
    </tr>
    <tr>
      <th>delivery_options</th>
      <td>7</td>
    </tr>
    <tr>
      <th>change_shipping_address</th>
      <td>6</td>
    </tr>
    <tr>
      <th>cancel_order</th>
      <td>3</td>
    </tr>
    <tr>
      <th>delivery_period</th>
      <td>2</td>
    </tr>
    <tr>
      <th>set_up_shipping_address</th>
      <td>1</td>
    </tr>
  </tbody>
</table>

#### Позиция 31 · Ячейка 25: DummyClassifier — нижняя граница

~~~~text
accuracy    0.046869
macro_f1    0.003316
Name: majority, dtype: float64
~~~~

#### Позиция 32 · Ячейка 26: Baseline — TF-IDF + LogisticRegression

~~~~text
accuracy    0.978017
macro_f1    0.969741
Name: word TF-IDF + LogisticRegression, dtype: float64
~~~~

#### Позиция 33 · Ячейка 27: Топ-признаки по классам

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>интент</th>
      <th>топ-5 признаков</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>cancel_order</td>
      <td>cancel, an order, cancel purchase, cancel an, ...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>change_order</td>
      <td>my order, purchase, my purchase, order, change my</td>
    </tr>
    <tr>
      <th>2</th>
      <td>change_shipping_address</td>
      <td>shipping, my shipping, address, shipping addre...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>check_cancellation_fee</td>
      <td>cancellation, the cancellation, fees, penaltie...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>check_invoices</td>
      <td>my, my bill, my invoice, my invoices, my bills</td>
    </tr>
    <tr>
      <th>5</th>
      <td>check_payment_methods</td>
      <td>payment, payment options, options, your paymen...</td>
    </tr>
    <tr>
      <th>6</th>
      <td>check_refund_policy</td>
      <td>policy, your, money, their, money back</td>
    </tr>
    <tr>
      <th>7</th>
      <td>complaint</td>
      <td>complaint, consumer, consumer complaint, lodge...</td>
    </tr>
    <tr>
      <th>8</th>
      <td>contact_customer_service</td>
      <td>customer, service, client, support, client ser...</td>
    </tr>
    <tr>
      <th>9</th>
      <td>contact_human_agent</td>
      <td>human, someone, person, helping, contact</td>
    </tr>
    <tr>
      <th>10</th>
      <td>create_account</td>
      <td>account, create, open, one, register</td>
    </tr>
    <tr>
      <th>11</th>
      <td>delete_account</td>
      <td>my, close, account, delete, close my</td>
    </tr>
    <tr>
      <th>12</th>
      <td>delivery_options</td>
      <td>options, delivery, delivery options, the, opti...</td>
    </tr>
    <tr>
      <th>13</th>
      <td>delivery_period</td>
      <td>arrive, to arrive, period, delivery period, ti...</td>
    </tr>
    <tr>
      <th>14</th>
      <td>edit_account</td>
      <td>my profile, profile, change, modify, on my</td>
    </tr>
    <tr>
      <th>15</th>
      <td>get_invoice</td>
      <td>bill, some, invoice, an invoice, download</td>
    </tr>
    <tr>
      <th>16</th>
      <td>get_refund</td>
      <td>reimbursement, refund, was, obtain, get</td>
    </tr>
    <tr>
      <th>17</th>
      <td>newsletter_subscription</td>
      <td>newsletter, the newsletter, receive, receive t...</td>
    </tr>
    <tr>
      <th>18</th>
      <td>payment_issue</td>
      <td>payment, paying, problem, report, notify</td>
    </tr>
    <tr>
      <th>19</th>
      <td>place_order</td>
      <td>make, help making, an order, order, make purchase</td>
    </tr>
    <tr>
      <th>20</th>
      <td>recover_password</td>
      <td>password, hacked, my password, my, it</td>
    </tr>
    <tr>
      <th>21</th>
      <td>registration_problems</td>
      <td>registration, registering, found, had, creating</td>
    </tr>
    <tr>
      <th>22</th>
      <td>review</td>
      <td>comment, opinion, review, an opinion, write</td>
    </tr>
    <tr>
      <th>23</th>
      <td>set_up_shipping_address</td>
      <td>up, set, shipping address, shipping, address</td>
    </tr>
    <tr>
      <th>24</th>
      <td>switch_account</td>
      <td>another, to another, switch, change to, change</td>
    </tr>
    <tr>
      <th>25</th>
      <td>track_order</td>
      <td>my, track my, check my, track, package</td>
    </tr>
    <tr>
      <th>26</th>
      <td>track_refund</td>
      <td>my reimbursement, my refund, reimbursement, tr...</td>
    </tr>
  </tbody>
</table>

#### Позиция 34 · Ячейка 28: Кривая обучения (bias/variance)

[Исходный график в полном разрешении](docs/research/baseline-learning-curve.png)

#### Позиция 35 · Ячейка 29: GroupSplit — разбиение по группам перефразировок

~~~~text
Группы train 2041
Группы validation 547
Общие группы 0
~~~~

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>validation groups</th>
    </tr>
    <tr>
      <th>intent</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>set_up_shipping_address</th>
      <td>1</td>
    </tr>
    <tr>
      <th>cancel_order</th>
      <td>2</td>
    </tr>
    <tr>
      <th>delivery_period</th>
      <td>2</td>
    </tr>
    <tr>
      <th>change_shipping_address</th>
      <td>4</td>
    </tr>
    <tr>
      <th>edit_account</th>
      <td>6</td>
    </tr>
    <tr>
      <th>delivery_options</th>
      <td>6</td>
    </tr>
    <tr>
      <th>place_order</th>
      <td>6</td>
    </tr>
    <tr>
      <th>check_cancellation_fee</th>
      <td>8</td>
    </tr>
    <tr>
      <th>switch_account</th>
      <td>8</td>
    </tr>
    <tr>
      <th>newsletter_subscription</th>
      <td>9</td>
    </tr>
    <tr>
      <th>check_payment_methods</th>
      <td>11</td>
    </tr>
    <tr>
      <th>complaint</th>
      <td>12</td>
    </tr>
    <tr>
      <th>track_refund</th>
      <td>13</td>
    </tr>
    <tr>
      <th>registration_problems</th>
      <td>14</td>
    </tr>
    <tr>
      <th>change_order</th>
      <td>17</td>
    </tr>
    <tr>
      <th>check_refund_policy</th>
      <td>19</td>
    </tr>
    <tr>
      <th>delete_account</th>
      <td>20</td>
    </tr>
    <tr>
      <th>recover_password</th>
      <td>22</td>
    </tr>
    <tr>
      <th>review</th>
      <td>23</td>
    </tr>
    <tr>
      <th>check_invoices</th>
      <td>26</td>
    </tr>
    <tr>
      <th>get_refund</th>
      <td>27</td>
    </tr>
    <tr>
      <th>contact_human_agent</th>
      <td>34</td>
    </tr>
    <tr>
      <th>contact_customer_service</th>
      <td>43</td>
    </tr>
    <tr>
      <th>get_invoice</th>
      <td>45</td>
    </tr>
    <tr>
      <th>create_account</th>
      <td>50</td>
    </tr>
    <tr>
      <th>track_order</th>
      <td>52</td>
    </tr>
    <tr>
      <th>payment_issue</th>
      <td>67</td>
    </tr>
  </tbody>
</table>

#### Позиция 36 · Ячейка 30: clean → noisy по флагам

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>подвыборка</th>
      <th>n</th>
      <th>интентов</th>
      <th>accuracy</th>
      <th>macro_f1 по представленным</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Без Z</td>
      <td>1952</td>
      <td>26</td>
      <td>0.9810</td>
      <td>0.9822</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Есть Z</td>
      <td>459</td>
      <td>26</td>
      <td>0.9651</td>
      <td>0.9199</td>
    </tr>
  </tbody>
</table>

#### Позиция 37 · Ячейка 31: LOIO в командной версии

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>dev10_mean_recall</th>
      <th>remaining15_mean_recall</th>
      <th>all25_mean_recall</th>
      <th>aggregate_macro_f1_eligible_categories</th>
      <th>n_intents</th>
      <th>class_starvation_folds</th>
      <th>selection_eligible</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>linsvc_wc_C1</td>
      <td>0.732052</td>
      <td>0.875638</td>
      <td>0.818204</td>
      <td>0.723171</td>
      <td>25</td>
      <td>4</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>semantic_lr_C1</td>
      <td>0.827596</td>
      <td>0.775843</td>
      <td>0.796545</td>
      <td>0.696154</td>
      <td>25</td>
      <td>4</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>semantic_aug_lr_C1</td>
      <td>0.827596</td>
      <td>0.775843</td>
      <td>0.796545</td>
      <td>0.696154</td>
      <td>25</td>
      <td>4</td>
      <td>False</td>
    </tr>
    <tr>
      <th>3</th>
      <td>semantic_svc_C1</td>
      <td>0.849662</td>
      <td>0.701954</td>
      <td>0.761037</td>
      <td>0.679433</td>
      <td>25</td>
      <td>4</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>linsvc_w_C0.5</td>
      <td>0.572510</td>
      <td>0.828353</td>
      <td>0.726016</td>
      <td>0.668506</td>
      <td>25</td>
      <td>4</td>
      <td>True</td>
    </tr>
    <tr>
      <th>5</th>
      <td>linsvc_w_C1</td>
      <td>0.569228</td>
      <td>0.821147</td>
      <td>0.720379</td>
      <td>0.660288</td>
      <td>25</td>
      <td>4</td>
      <td>True</td>
    </tr>
  </tbody>
</table>

~~~~text
Архив LOIO оценивает категории при исключении целого интента из обучения.
Для текущей модели оценка 27 интентов идёт по удержанным группам фраз.
~~~~

#### Позиция 38 · Ячейка 32: Итоговая таблица baseline

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>accuracy</th>
      <th>macro_f1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Majority</th>
      <td>0.046869</td>
      <td>0.003316</td>
    </tr>
    <tr>
      <th>TF-IDF + LogisticRegression</th>
      <td>0.978017</td>
      <td>0.969741</td>
    </tr>
  </tbody>
</table>

#### Выводы по этапу 5

Словарный baseline значительно выше константного на validation Bitext. В таблице по флагу Z указано, сколько интентов представлено в каждой подвыборке. Групповая кривая обучения помогает оценить чувствительность к объёму train внутри Bitext.

</details>

<a name="stage-06"></a>

## 06 · Как выбирали конфигурацию модели

Команда сопоставила словарные, символьные и семантические признаки на фиксированном validation. Архивные таблицы показывают, как сравнивали ранние модели. Текущую модель выбирали отдельно по среднему macro‑F1 на авторском dev и ABCD dev. Кандидаты могли участвовать в выборе при падении macro‑F1 на Bitext validation не более чем на 0,005 относительно прежней MiniLM.

| Вариант среди прошедших проверку на Bitext | Средний macro‑F1 на двух dev | Macro‑F1 на Bitext validation |
| --- | ---: | ---: |
| **MiniLM + BGE** | **0,94141** | 0,98506 |
| BGE | 0,92226 | 0,98282 |
| MiniLM | 0,90126 | 0,98952 |

MiniLM + BGE показала лучший средний результат на двух dev-выборках. Модель обучена на 12 839 репликах. Для оценок уверенности применена калибровка temperature scaling с данными Bitext и ABCD. В выводах ниже также приведено архивное сравнение способов калибровки символьной модели. [Выбор модели и воспроизведение](docs/retail_refinement.md)

<a name="outputs-06"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 6 (4)</summary>

#### Позиция 41 · Ячейка 33: Фабрики моделей (архивное сравнение)

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model_name</th>
      <th>architecture</th>
      <th>representation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>DummyClassifier (stratified)</td>
      <td>direct_intent</td>
      <td>prior-sampled labels</td>
    </tr>
    <tr>
      <th>1</th>
      <td>MajorityClassifier</td>
      <td>direct_intent</td>
      <td>constant majority label</td>
    </tr>
    <tr>
      <th>2</th>
      <td>lr_word (baseline)</td>
      <td>direct_intent</td>
      <td>TF-IDF word 1-2 grams + balanced LogisticRegre...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>linsvc_w_C0.5</td>
      <td>direct_intent</td>
      <td>TF-IDF word 1-2 grams + balanced LinearSVC, C=0.5</td>
    </tr>
    <tr>
      <th>4</th>
      <td>linsvc_w_C1</td>
      <td>direct_intent</td>
      <td>TF-IDF word 1-2 grams + balanced LinearSVC</td>
    </tr>
    <tr>
      <th>5</th>
      <td>linsvc_w_C3</td>
      <td>direct_intent</td>
      <td>TF-IDF word 1-2 grams + balanced LinearSVC, C=3</td>
    </tr>
    <tr>
      <th>6</th>
      <td>linsvc_char_C1</td>
      <td>direct_intent</td>
      <td>TF-IDF char_wb 3-5 grams + balanced LinearSVC</td>
    </tr>
    <tr>
      <th>7</th>
      <td>linsvc_wc_C1</td>
      <td>direct_intent</td>
      <td>TF-IDF word 1-2 + char_wb 3-5 grams + balanced...</td>
    </tr>
    <tr>
      <th>8</th>
      <td>sgd_w_a1e-4</td>
      <td>direct_intent</td>
      <td>TF-IDF word 1-2 grams + balanced SGD modified_...</td>
    </tr>
    <tr>
      <th>9</th>
      <td>MultinomialNB_word</td>
      <td>direct_intent</td>
      <td>TF-IDF word 1-2 grams + MultinomialNB</td>
    </tr>
    <tr>
      <th>10</th>
      <td>TF-IDF category-first conditional LR</td>
      <td>category_first_conditional</td>
      <td>word TF-IDF category head + per-category inten...</td>
    </tr>
    <tr>
      <th>11</th>
      <td>TF-IDF shared-feature two-head LR</td>
      <td>joint_hierarchical_two_head</td>
      <td>shared word TF-IDF; independent intent/categor...</td>
    </tr>
    <tr>
      <th>12</th>
      <td>semantic_lr_C1</td>
      <td>direct_intent</td>
      <td>MiniLM embeddings + balanced LogisticRegression</td>
    </tr>
    <tr>
      <th>13</th>
      <td>semantic_svc_C1</td>
      <td>direct_intent</td>
      <td>MiniLM embeddings + balanced LinearSVC</td>
    </tr>
  </tbody>
</table>

#### Позиция 42 · Ячейка 34: Сравнение моделей на фиксированном validation

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model_name</th>
      <th>intent_accuracy</th>
      <th>intent_macro_f1</th>
      <th>intent_weighted_f1</th>
      <th>category_macro_f1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>7</th>
      <td>linsvc_wc_C1</td>
      <td>0.997511</td>
      <td>0.988652</td>
      <td>0.997481</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>13</th>
      <td>semantic_svc_C1</td>
      <td>0.997511</td>
      <td>0.987731</td>
      <td>0.997478</td>
      <td>0.999570</td>
    </tr>
    <tr>
      <th>6</th>
      <td>linsvc_char_C1</td>
      <td>0.995438</td>
      <td>0.987362</td>
      <td>0.995389</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>5</th>
      <td>linsvc_w_C3</td>
      <td>0.994193</td>
      <td>0.985188</td>
      <td>0.994150</td>
      <td>0.998133</td>
    </tr>
    <tr>
      <th>4</th>
      <td>linsvc_w_C1</td>
      <td>0.994608</td>
      <td>0.984096</td>
      <td>0.994605</td>
      <td>0.998325</td>
    </tr>
    <tr>
      <th>3</th>
      <td>linsvc_w_C0.5</td>
      <td>0.994608</td>
      <td>0.982043</td>
      <td>0.994642</td>
      <td>0.998273</td>
    </tr>
    <tr>
      <th>8</th>
      <td>sgd_w_a1e-4</td>
      <td>0.990046</td>
      <td>0.978498</td>
      <td>0.989976</td>
      <td>0.993805</td>
    </tr>
    <tr>
      <th>11</th>
      <td>TF-IDF shared-feature two-head LR</td>
      <td>0.990875</td>
      <td>0.975976</td>
      <td>0.990902</td>
      <td>0.982851</td>
    </tr>
    <tr>
      <th>12</th>
      <td>semantic_lr_C1</td>
      <td>0.994608</td>
      <td>0.971758</td>
      <td>0.994796</td>
      <td>0.989005</td>
    </tr>
    <tr>
      <th>2</th>
      <td>lr_word (baseline)</td>
      <td>0.978017</td>
      <td>0.969741</td>
      <td>0.978482</td>
      <td>0.974963</td>
    </tr>
    <tr>
      <th>10</th>
      <td>TF-IDF category-first conditional LR</td>
      <td>0.989216</td>
      <td>0.953156</td>
      <td>0.989230</td>
      <td>0.978831</td>
    </tr>
    <tr>
      <th>9</th>
      <td>MultinomialNB_word</td>
      <td>0.935297</td>
      <td>0.889145</td>
      <td>0.938163</td>
      <td>0.909346</td>
    </tr>
    <tr>
      <th>0</th>
      <td>DummyClassifier (stratified)</td>
      <td>0.055579</td>
      <td>0.033641</td>
      <td>0.049863</td>
      <td>0.086622</td>
    </tr>
    <tr>
      <th>1</th>
      <td>MajorityClassifier</td>
      <td>0.046869</td>
      <td>0.003316</td>
      <td>0.004197</td>
      <td>0.010314</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>модель и train</th>
      <th>train, строк</th>
      <th>domain dev F1</th>
      <th>domain test F1</th>
      <th>domain test top-3</th>
      <th>Bitext validation F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>linsvc_char_C1/bitext</td>
      <td>11749</td>
      <td>0.4135</td>
      <td>0.2787</td>
      <td>0.3958</td>
      <td>0.9874</td>
    </tr>
    <tr>
      <th>1</th>
      <td>linsvc_char_C1/augmented</td>
      <td>11821</td>
      <td>0.6254</td>
      <td>0.5985</td>
      <td>0.8750</td>
      <td>0.9882</td>
    </tr>
    <tr>
      <th>2</th>
      <td>semantic_svc_C1/bitext</td>
      <td>11749</td>
      <td>0.6528</td>
      <td>0.5926</td>
      <td>0.7500</td>
      <td>0.9877</td>
    </tr>
    <tr>
      <th>3</th>
      <td>semantic_svc_C1/augmented</td>
      <td>11821</td>
      <td>0.7665</td>
      <td>0.8182</td>
      <td>0.9167</td>
      <td>0.9877</td>
    </tr>
  </tbody>
</table>

~~~~text
Доменный эксперимент использует авторские синтетические примеры по шести интентам.
Кандидат по двум dev-наборам: minilm_external
~~~~

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>модель</th>
      <th>train, строк</th>
      <th>ABCD test F1</th>
      <th>авторский test F1</th>
      <th>NeuroCheckout F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>char_bitext</td>
      <td>11749.0</td>
      <td>0.629</td>
      <td>0.279</td>
      <td>0.159</td>
    </tr>
    <tr>
      <th>1</th>
      <td>minilm_bitext</td>
      <td>11749.0</td>
      <td>0.873</td>
      <td>0.593</td>
      <td>0.274</td>
    </tr>
    <tr>
      <th>2</th>
      <td>minilm_authored</td>
      <td>11821.0</td>
      <td>0.914</td>
      <td>0.818</td>
      <td>0.335</td>
    </tr>
    <tr>
      <th>3</th>
      <td>char_external</td>
      <td>12731.0</td>
      <td>1.000</td>
      <td>0.701</td>
      <td>0.222</td>
    </tr>
    <tr>
      <th>4</th>
      <td>minilm_abcd</td>
      <td>12672.0</td>
      <td>1.000</td>
      <td>0.810</td>
      <td>0.421</td>
    </tr>
    <tr>
      <th>5</th>
      <td>minilm_external</td>
      <td>12731.0</td>
      <td>1.000</td>
      <td>0.810</td>
      <td>0.397</td>
    </tr>
    <tr>
      <th>6</th>
      <td>current_bitext_artifact</td>
      <td>NaN</td>
      <td>0.629</td>
      <td>0.279</td>
      <td>0.159</td>
    </tr>
  </tbody>
</table>

~~~~text
ABCD — разыгранные людьми сценарии. NeuroCheckout — отдельный синтетический источник.
~~~~

~~~~text
Актуальный артефакт: semantic_joint_retail_svc · SHA-256: c2b448ecbf2b8b46422b25e2b005ca88706e527610b11e4f3a1d19d9bf2febcd
~~~~

#### Позиция 43 · Ячейка 35: Выбор MiniLM + BGE по validation

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>encoder</th>
      <th>C</th>
      <th>вес новых примеров</th>
      <th>authored</th>
      <th>abcd</th>
      <th>bitext</th>
      <th>средний macro-F1 на двух dev</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>27</th>
      <td>joint</td>
      <td>1.00</td>
      <td>1</td>
      <td>0.90859</td>
      <td>0.97424</td>
      <td>0.98506</td>
      <td>0.94141</td>
    </tr>
    <tr>
      <th>15</th>
      <td>bge</td>
      <td>0.25</td>
      <td>1</td>
      <td>0.85245</td>
      <td>0.99206</td>
      <td>0.98282</td>
      <td>0.92226</td>
    </tr>
    <tr>
      <th>7</th>
      <td>minilm</td>
      <td>1.00</td>
      <td>16</td>
      <td>0.82828</td>
      <td>0.97424</td>
      <td>0.98952</td>
      <td>0.90126</td>
    </tr>
  </tbody>
</table>

~~~~text
authored    0.90859
abcd        0.97424
bitext      0.98506
Name: выбранный вариант · macro-F1, dtype: float64
~~~~

~~~~text
Проверяли MiniLM, BGE и их объединение на одних и тех же dev-выборках.
Выбранная конфигурация: semantic_joint_retail_svc · обучающих реплик: 12839
~~~~

#### Позиция 44 · Ячейка 36: Калибровка текущей модели и справка по символьному baseline

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>method</th>
      <th>intent_macro_f1</th>
      <th>intent_log_loss</th>
      <th>intent_multiclass_brier</th>
      <th>intent_ece_top_label</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>raw_margin_softmax</td>
      <td>0.987362</td>
      <td>1.213385</td>
      <td>0.505056</td>
      <td>0.686924</td>
    </tr>
    <tr>
      <th>1</th>
      <td>temperature</td>
      <td>0.987362</td>
      <td>0.022661</td>
      <td>0.008009</td>
      <td>0.003354</td>
    </tr>
    <tr>
      <th>2</th>
      <td>platt_sigmoid</td>
      <td>0.986060</td>
      <td>0.034810</td>
      <td>0.008830</td>
      <td>0.018250</td>
    </tr>
    <tr>
      <th>3</th>
      <td>isotonic</td>
      <td>0.992874</td>
      <td>0.128965</td>
      <td>0.008766</td>
      <td>0.006283</td>
    </tr>
  </tbody>
</table>

~~~~text
Таблица выше — сравнение четырёх методов для ранней символьной модели.
~~~~

~~~~text
калибровка текущей модели    temperature
применённая температура         0.191595
Bitext calibration                  2418
ABCD calibration                      51
dtype: object
~~~~

</details>

<a name="stage-07"></a>

## 07 · Когда модели можно доверять

### Точность и матрица ошибок

На **2 411** примерах Bitext validation MiniLM + BGE дала **99,67% Top‑1** и **0,9851 macro‑F1** по интентам. В кластерном bootstrap по 547 группам 95%-й интервал для macro‑F1 составил **0,89481–0,99670**.

[![Матрица ошибок MiniLM + BGE для 27 интентов на validation Bitext](docs/research/validation-confusion-matrix.png)](docs/research/validation-confusion-matrix.png)

**Матрица ошибок по 27 интентам.** Строка — истинный интент, столбец — предсказанный. Клетки вне диагонали указывают на ошибки текущей модели. Результат относится к Bitext validation, а перенос проверен на внешних наборах.

### Калибровка и ручная проверка

[![Уверенность и доля верных ответов после temperature scaling на validation Bitext](docs/research/validation-calibration.png)](docs/research/validation-calibration.png)

**Калибровка показывает, насколько балл модели соотносится с частотой правильных ответов.** Например, у хорошо откалиброванной модели из 100 обращений с уверенностью около 90% примерно 90 должны получить правильный ответ. На графике идеальному совпадению соответствует диагональ. В проверке MiniLM + BGE **2 387 из 2 411** обращений оказались в диапазоне 90–100%. В этой группе средняя уверенность **99,90%**, а доля верных ответов **99,92%**. Остальные точки основаны на 1–6 примерах. Калибровка меняет шкалу уверенности, сохраняя порядок интентов.

[![Доля ошибок среди принятых в зависимости от покрытия на Bitext validation и ecommerce](docs/research/validation-coverage.png)](docs/research/validation-coverage.png)

**Порог отвечал бы за решение об автоматической отправке.** Покрытие — доля всей выборки, прошедшая порог. Ошибка — доля неверных ответов среди прошедших. Шкалы по вертикали различаются, чтобы на Bitext были видны даже небольшие изменения. Порог **0,99** в симуляции на ecommerce пропустил бы **142 из 1 190** обращений (11,9%). Из прошедших **59** получили бы неверный маршрут (41,5%), включая **41** обращение вне таксономии. Это расчёт по одному баллу уверенности. В текущем Gradio маршрут подтверждает оператор.

В авторской проверке из 20 сообщений за пределами штатного потока три получили статус `OOD`, а 17 — `MANUAL_REVIEW`. Паспорт модели и диагностические метрики относятся к тому же файлу, что загружает Colab. [Калибровка и метрики](src/support_router/evaluation.py) · [Загрузка артефакта](src/support_router/artifacts.py)

<a name="outputs-07"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 7 (10)</summary>

#### Позиция 46 · Ячейка 37: Оценка экспортированной модели MiniLM + BGE

~~~~text
model_name                                    semantic_joint_retail_svc
model_id              intent-semantic_svc_C1-temperature-afca2025983...
calibration_method                                          temperature
evaluation_split                                      Bitext validation
intent_accuracy                                                0.996682
intent_macro_f1                                                0.985063
category_accuracy                                              0.999585
artifact_sha256       c2b448ecbf2b8b46422b25e2b005ca88706e527610b11e...
dtype: object
~~~~

#### Позиция 47 · Ячейка 38: Метрики и матрица ошибок на validation

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>precision</th>
      <th>recall</th>
      <th>f1-score</th>
      <th>support</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>cancel_order</th>
      <td>1.0000</td>
      <td>0.6667</td>
      <td>0.8000</td>
      <td>3.0</td>
    </tr>
    <tr>
      <th>place_order</th>
      <td>0.7778</td>
      <td>1.0000</td>
      <td>0.8750</td>
      <td>7.0</td>
    </tr>
    <tr>
      <th>edit_account</th>
      <td>1.0000</td>
      <td>0.9565</td>
      <td>0.9778</td>
      <td>23.0</td>
    </tr>
    <tr>
      <th>change_order</th>
      <td>1.0000</td>
      <td>0.9667</td>
      <td>0.9831</td>
      <td>60.0</td>
    </tr>
    <tr>
      <th>check_refund_policy</th>
      <td>1.0000</td>
      <td>0.9730</td>
      <td>0.9863</td>
      <td>74.0</td>
    </tr>
    <tr>
      <th>track_refund</th>
      <td>0.9910</td>
      <td>1.0000</td>
      <td>0.9955</td>
      <td>110.0</td>
    </tr>
    <tr>
      <th>payment_issue</th>
      <td>1.0000</td>
      <td>0.9912</td>
      <td>0.9956</td>
      <td>113.0</td>
    </tr>
    <tr>
      <th>complaint</th>
      <td>0.9924</td>
      <td>1.0000</td>
      <td>0.9962</td>
      <td>131.0</td>
    </tr>
    <tr>
      <th>review</th>
      <td>1.0000</td>
      <td>0.9929</td>
      <td>0.9964</td>
      <td>141.0</td>
    </tr>
    <tr>
      <th>create_account</th>
      <td>0.9942</td>
      <td>1.0000</td>
      <td>0.9971</td>
      <td>171.0</td>
    </tr>
    <tr>
      <th>get_refund</th>
      <td>0.9955</td>
      <td>1.0000</td>
      <td>0.9977</td>
      <td>219.0</td>
    </tr>
    <tr>
      <th>track_order</th>
      <td>0.9960</td>
      <td>1.0000</td>
      <td>0.9980</td>
      <td>252.0</td>
    </tr>
    <tr>
      <th>contact_human_agent</th>
      <td>0.9962</td>
      <td>1.0000</td>
      <td>0.9981</td>
      <td>260.0</td>
    </tr>
    <tr>
      <th>set_up_shipping_address</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>delivery_period</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>2.0</td>
    </tr>
    <tr>
      <th>change_shipping_address</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>6.0</td>
    </tr>
    <tr>
      <th>delivery_options</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>7.0</td>
    </tr>
    <tr>
      <th>check_cancellation_fee</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>10.0</td>
    </tr>
    <tr>
      <th>registration_problems</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>16.0</td>
    </tr>
    <tr>
      <th>newsletter_subscription</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>30.0</td>
    </tr>
    <tr>
      <th>check_payment_methods</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>32.0</td>
    </tr>
    <tr>
      <th>switch_account</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>45.0</td>
    </tr>
    <tr>
      <th>delete_account</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>122.0</td>
    </tr>
    <tr>
      <th>contact_customer_service</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>132.0</td>
    </tr>
    <tr>
      <th>recover_password</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>139.0</td>
    </tr>
    <tr>
      <th>check_invoices</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>150.0</td>
    </tr>
    <tr>
      <th>get_invoice</th>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>155.0</td>
    </tr>
  </tbody>
</table>

[Исходный график в полном разрешении](docs/research/validation-confusion-matrix.png)

#### Позиция 48 · Ячейка 39: Bootstrap CI95 для MiniLM + BGE

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model_name</th>
      <th>intent_macro_f1</th>
      <th>macro_f1_ci_low</th>
      <th>macro_f1_ci_high</th>
      <th>intent_accuracy</th>
      <th>accuracy_ci_low</th>
      <th>accuracy_ci_high</th>
      <th>delta_macro_f1_vs_reference</th>
      <th>paired_delta_ci_low</th>
      <th>paired_delta_ci_high</th>
      <th>reference_model</th>
      <th>bootstrap_replicates</th>
      <th>validation_groups</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>TF-IDF + Logistic Regression</td>
      <td>0.96974</td>
      <td>0.87112</td>
      <td>0.98211</td>
      <td>0.97802</td>
      <td>0.95995</td>
      <td>0.99144</td>
      <td>0.00000</td>
      <td>0.00000</td>
      <td>0.00000</td>
      <td>TF-IDF + Logistic Regression</td>
      <td>1000</td>
      <td>547</td>
    </tr>
    <tr>
      <th>1</th>
      <td>MiniLM + BGE</td>
      <td>0.98506</td>
      <td>0.89481</td>
      <td>0.99670</td>
      <td>0.99668</td>
      <td>0.99376</td>
      <td>0.99881</td>
      <td>0.01532</td>
      <td>0.00208</td>
      <td>0.04365</td>
      <td>TF-IDF + Logistic Regression</td>
      <td>1000</td>
      <td>547</td>
    </tr>
  </tbody>
</table>

~~~~text
Интервалы рассчитаны с повторной выборкой целых групп Bitext validation.
~~~~

#### Позиция 49 · Ячейка 40: Калибровка уверенности

[Исходный график в полном разрешении](docs/research/validation-calibration.png)

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>low</th>
      <th>high</th>
      <th>n</th>
      <th>confidence</th>
      <th>accuracy</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.2</td>
      <td>0.3</td>
      <td>1</td>
      <td>0.2943</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.3</td>
      <td>0.4</td>
      <td>1</td>
      <td>0.3063</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.4</td>
      <td>0.5</td>
      <td>3</td>
      <td>0.4436</td>
      <td>0.3333</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.5</td>
      <td>0.6</td>
      <td>5</td>
      <td>0.5555</td>
      <td>0.8000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.6</td>
      <td>0.7</td>
      <td>6</td>
      <td>0.6317</td>
      <td>0.5000</td>
    </tr>
    <tr>
      <th>5</th>
      <td>0.7</td>
      <td>0.8</td>
      <td>3</td>
      <td>0.7436</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>6</th>
      <td>0.8</td>
      <td>0.9</td>
      <td>5</td>
      <td>0.8445</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>7</th>
      <td>0.9</td>
      <td>1.0</td>
      <td>2387</td>
      <td>0.9990</td>
      <td>0.9992</td>
    </tr>
  </tbody>
</table>

#### Позиция 50 · Ячейка 41: Покрытие и ошибки текущей модели при разных порогах

[Исходный график в полном разрешении](docs/research/validation-coverage.png)

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>порог</th>
      <th>принято</th>
      <th>ошибок среди принятых</th>
      <th>принято вне таксономии</th>
      <th>принято неоднозначных</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.850</td>
      <td>434</td>
      <td>252</td>
      <td>196</td>
      <td>2</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.900</td>
      <td>365</td>
      <td>197</td>
      <td>152</td>
      <td>2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.950</td>
      <td>265</td>
      <td>128</td>
      <td>94</td>
      <td>2</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.990</td>
      <td>142</td>
      <td>59</td>
      <td>41</td>
      <td>2</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.999</td>
      <td>50</td>
      <td>17</td>
      <td>13</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

~~~~text
В демо пороги не включены. Результаты выше — симуляция по баллу единственного интента.
~~~~

#### Позиция 51 · Ячейка 42: Синтетический OOD-набор

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>авторских примеров</th>
    </tr>
    <tr>
      <th>topic</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>app_failure</th>
      <td>4</td>
    </tr>
    <tr>
      <th>gibberish</th>
      <td>3</td>
    </tr>
    <tr>
      <th>off_topic</th>
      <td>5</td>
    </tr>
    <tr>
      <th>other_language</th>
      <td>4</td>
    </tr>
    <tr>
      <th>out_of_scope</th>
      <td>4</td>
    </tr>
  </tbody>
</table>

#### Позиция 52 · Ячейка 43: OOD и передача на ручную проверку

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>статус</th>
      <th>MANUAL_REVIEW</th>
      <th>OOD</th>
    </tr>
    <tr>
      <th>группа</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>app_failure</th>
      <td>4</td>
      <td>0</td>
    </tr>
    <tr>
      <th>gibberish</th>
      <td>3</td>
      <td>0</td>
    </tr>
    <tr>
      <th>off_topic</th>
      <td>5</td>
      <td>0</td>
    </tr>
    <tr>
      <th>other_language</th>
      <td>1</td>
      <td>3</td>
    </tr>
    <tr>
      <th>out_of_scope</th>
      <td>4</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

#### Позиция 53 · Ячейка 44: Демо-фразы (заранее зафиксированы)

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>текст</th>
      <th>интенты</th>
      <th>статус</th>
      <th>ручная проверка</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Where is my refund?</td>
      <td>track_refund</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>I want to cancel my order</td>
      <td>cancel_order</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Reset my password and check my refund</td>
      <td>recover_password, track_refund</td>
      <td>MULTI_INTENT_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Где мой заказ?</td>
      <td>contact_human_agent</td>
      <td>OOD</td>
      <td>True</td>
    </tr>
  </tbody>
</table>

#### Позиция 54 · Ячейка 45: Сохранение и повторная загрузка модели

~~~~text
Модель успешно прочитана из файла intent-semantic_svc_C1-temperature-afca20259836-domain-8be5f94af666-cal-d85aee6cfda6-joint-retail-7d340d676829-C1-w1-1
SHA-256 c2b448ecbf2b8b46422b25e2b005ca88706e527610b11e4f3a1d19d9bf2febcd
~~~~

#### Позиция 55 · Ячейка 46: Сборка results.json

~~~~text
n                          2411.000000
intent_log_loss               0.010174
intent_multiclass_brier       0.005245
intent_ece_top_label          0.002399
dtype: float64
~~~~

~~~~text
results.json связывает внутренние и внешние метрики с одним артефактом.
~~~~

#### Выводы по этапу 7

Уверенность MiniLM + BGE хорошо согласуется с точностью на большинстве примеров Bitext validation. На внешней ecommerce-выборке порог пропускает и неверные ответы, и сообщения вне таксономии. В демо оператор подтверждает решение. Покрытие считаем от всех обращений, а долю ошибок считаем только среди обращений, прошедших порог.

</details>

<a name="stage-08"></a>

## 08 · Что возвращает обработчик

Ноутбук проверяет экспортированную модель MiniLM + BGE на обычных и нестандартных сообщениях. Обработчик возвращает кандидатов в интенты, родительскую категорию, статус и признак `review_required`.

| Вход из зафиксированных примеров | Что показал прогон |
| --- | --- |
| `I want to cancel my order` | `cancel_order`, требуется ручная проверка. |
| `Reset my password and check my refund` | `recover_password` и `track_refund`, статус `MULTI_INTENT_REVIEW`. |
| `Где мой заказ?` | Статус `OOD`, поскольку запрос выходит за рамки англоязычной проверки. |

Модель может вернуть кандидат даже при статусе `OOD`. Интеграция должна учитывать статус и `review_required` при принятии решения. На вопрос `Where is my refund?` ноутбук и демо возвращают один и тот же первый интент `track_refund`. [Классификация и контроль статусов](src/support_router/classification.py)

<a name="outputs-08"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 8 (2)</summary>

#### Позиция 58 · Инициализация окружения и загрузка модели

~~~~text
intent-semantic_svc_C1-temperature-afca20259836-domain-8be5f94af666-cal-d85aee6cfda6-joint-retail-7d340d676829-C1-w1-1
Таксономия bitext-sample-2020-v1
~~~~

#### Позиция 59 · Маршрутизация обращений и логика низкой уверенности

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>текст</th>
      <th>интенты</th>
      <th>статус</th>
      <th>ручная проверка</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>I want to cancel my order</td>
      <td>cancel_order</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>I can't log in</td>
      <td>registration_problems</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Where is my refund?</td>
      <td>track_refund</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>My card was charged twice for the same purchase</td>
      <td>payment_issue</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>I moved last week, so my shipping address need...</td>
      <td>change_shipping_address</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>5</th>
      <td>How do I unsubscribe from your newsletter?</td>
      <td>newsletter_subscription</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>6</th>
      <td>I'm going to sue you</td>
      <td>complaint</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Где мой заказ?</td>
      <td>contact_human_agent</td>
      <td>OOD</td>
      <td>True</td>
    </tr>
  </tbody>
</table>

</details>

<a name="stage-09"></a>

## 09 · Как оператор работает с подсказками

В сохранённом прогоне интерфейс Gradio был собран из загруженного артефакта. В текущей версии на первом экране видно решение входного фильтра, список интентов и форму подтверждения. Оператор может выбрать один или несколько интентов, отметить выход за рамки таксономии или запросить уточнение. При отдельном запуске с `--feedback` приложение записывает подтверждения в локальный JSONL.

```mermaid
flowchart LR
    Input["Сообщение и контекст"] --> Filter["Входной фильтр"]
    Filter -->|"Передать оператору"| Router["Модель · интенты и категории"]
    Filter -->|"Уточнить"| Prompt["Вопрос клиенту"]
    Filter -->|"Предложить карантин"| Hold["Действие для проверки"]
    Router --> UI["Gradio · подсказки и статус"]
    UI --> Agent["Подтверждение оператора"]
```

**Путь обращения через демо.** В ветке обычной обработки оператор видит результат классификации. Уточнение и предложение карантина появляются как отдельные действия фильтра. [Интерфейс](app.py) · [Скриншот в начале README](#demo-preview) · [Режимы фильтра](docs/intake_filter.md)

<a name="outputs-09"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 9 (1)</summary>

#### Позиция 60 · Веб-интерфейс Gradio с Top-3, логированием и примерами

~~~~text
Интерфейс собран. Для запуска в текущей сессии выполните demo.launch(inline=True) в отдельной ячейке.
~~~~

#### Выводы по этапам 8–9

Демо показывает предположение модели и причину ручной проверки. Несколько найденных интентов отображаются вместе. Проверка интеграции ниже использует артефакт с диска.

</details>

<a name="stage-10"></a>

## 10 · Как проверяли интеграцию

API загрузил модель с диска, вернул `ready` и дал одинаковые результаты для одиночного и пакетного запросов. Фраза `Where can I see my refund status?` получила `track_refund` и `REFUNDS`. Отдельный запуск CLI завершился со статусами `MANUAL_REVIEW`, `MANUAL_REVIEW`, `OOD`. Полный ответ ниже включает оценки кандидатов и категории.

| Слой | Где смотреть |
| --- | --- |
| Данные, разбиение, обучение | [`data.py`](src/support_router/data.py) · [`train.py`](src/support_router/train.py) |
| Интенты, категории и политика проверки | [`classification.py`](src/support_router/classification.py) · [`taxonomy.py`](src/support_router/taxonomy.py) |
| Входной фильтр, контекст и SQLite-карантин | [`intake.py`](src/support_router/intake.py) · [`intake_filter.py`](src/support_router/intake_filter.py) · [`quarantine.py`](src/support_router/quarantine.py) |
| Gradio, CSV и подтверждения | [`app.py`](app.py) · [`feedback.py`](src/support_router/feedback.py) |
| FastAPI, готовность и мониторинг | [`api.py`](src/support_router/api.py) · [Prometheus](monitoring/) |
| Протоколы, проверки и результаты | [`scripts/`](scripts/) · [`tests/`](tests/) · [`reports/`](reports/) |

<a name="outputs-10"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 10 (2)</summary>

#### Позиция 64 · Ячейка 47: Из чего состоит проект

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>путь</th>
      <th>назначение</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>src/support_router</td>
      <td>Данные, модель, таксономия, классификация и API</td>
    </tr>
    <tr>
      <th>1</th>
      <td>app.py</td>
      <td>Gradio и обработка CSV</td>
    </tr>
    <tr>
      <th>2</th>
      <td>scripts</td>
      <td>Сравнение моделей и воспроизводимость оценки</td>
    </tr>
    <tr>
      <th>3</th>
      <td>reports</td>
      <td>Метрики, манифесты и предсказания</td>
    </tr>
  </tbody>
</table>

#### Позиция 65 · Ячейка 48: Проверка приложений в отдельных процессах

~~~~text
{"event": "model_loaded", "model_id": "intent-semantic_svc_C1-temperature-afca20259836-domain-8be5f94af666-cal-d85aee6cfda6-joint-retail-7d340d676829-C1-w1-1", "taxonomy_version": "bitext-sample-2020-v1"}
~~~~

~~~~text
/ready {'status': 'ready', 'model_id': 'intent-semantic_svc_C1-temperature-afca20259836-domain-8be5f94af666-cal-d85aee6cfda6-joint-retail-7d340d676829-C1-w1-1', 'taxonomy_version': 'bitext-sample-2020-v1'}
~~~~

~~~~text
{'intent': {'label': 'track_refund',
  'confidence': 0.9999811339825366,
  'top_k': [{'label': 'track_refund', 'confidence': 0.9999811339825366},
   {'label': 'check_refund_policy', 'confidence': 1.2108819002902969e-05},
   {'label': 'check_invoices', 'confidence': 1.5364849705305416e-06},
   {'label': 'check_cancellation_fee', 'confidence': 1.322226857987167e-06},
   {'label': 'contact_customer_service',
    'confidence': 7.251449599680982e-07}]},
 'category': {'label': 'REFUNDS',
  'confidence': 0.999993838531291,
  'source': 'taxonomy_probability_sum'},
 'category_probabilities': {'ACCOUNT': 9.035097543272108e-07,
  'CANCELLATION_FEE': 1.322226857987167e-06,
  'CONTACT': 7.381931187387038e-07,
  'DELIVERY': 1.3428413643680793e-08,
  'FEEDBACK': 3.7881976422406376e-07,
  'INVOICES': 1.5366090643119157e-06,
  'NEWSLETTER': 4.057161620775649e-07,
  'ORDER': 6.961524032469988e-07,
  'PAYMENT': 5.4075423235815334e-08,
  'REFUNDS': 0.999993838531291,
  'SHIPPING': 1.1273774722359488e-07}}
~~~~

~~~~text
Проверка из нового процесса: ['MANUAL_REVIEW', 'MANUAL_REVIEW', 'OOD']
~~~~

</details>

<a name="stage-11"></a>

## 11 · Что показали независимые проверки

В прогоне прошло **75 автотестов**. На внешней ecommerce-выборке из 1 190 сообщений заново проверили тот же артефакт MiniLM + BGE. Top‑1 и Top‑3 рассчитаны на **465 обращениях с известным интентом**. Остальные 723 сообщения вне таксономии и 2 неоднозначных использованы при проверке порогов на этапе 7. В ecommerce представлены 15 из 27 интентов, разметку выполнил один разметчик. Все тестовые выборки отделены от обучения. Ecommerce уже использовался для сравнения версий, поэтому для оценки на новых обращениях нужен отдельный тест.

[![Top-1 и Top-3 текущей модели на ecommerce и пяти других наборах](docs/research/ecommerce-external-evaluation.png)](docs/research/ecommerce-external-evaluation.png)

**Качество текущей модели по выборкам.** Top‑1 показывает, насколько часто верен первый интент, Top‑3 — насколько часто он есть в тройке. На ecommerce первая рекомендация верна в **267 из 465 случаев (57,4%)**, в тройке — в **376 из 465 (80,9%)**. На Bitext test первый ответ верен в 3 110 из 3 122. Эти наборы проверяют разные формулировки и состав интентов. Ecommerce пересчитан в ноутбуке, остальные значения взяты из отчёта, сверенного по SHA‑256 текущей модели. [Протокол ecommerce](docs/ecommerce_external_benchmark_protocol.md) · [Отчёт о текущей модели](reports/retail_refinement.json)

Больше всего ошибок первого ответа дают `track_order` и `payment_issue` — **138 из 198**. Чаще всего модель путала отслеживание посылки с изменением адреса (**25**) или вариантами доставки (**20**), а запрос на возврат денег со статусом возврата (**20**). В таблицах ниже приведены примеры этих ошибок и число верных ответов по каждому интенту.

На двух авторских наборах из 12 сообщений с несколькими просьбами модель полностью угадала набор интентов в **6** и **9** случаях соответственно. В отдельной проверке совпали **16 из 16** наборов флагов риска. [Проверки нескольких просьб](docs/domain_intent_experiment.md)

<a name="outputs-11"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 11 (6)</summary>

#### Позиция 68 · Ячейка 49: Автотесты

~~~~text
........................................................................ [ 96%]
...                                                                      [100%]
75 passed in 3.44s
~~~~

#### Позиция 69 · Ячейка 50: Состав внешней ecommerce-выборки

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>обращений</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>известный интент</th>
      <td>465</td>
    </tr>
    <tr>
      <th>вне таксономии</th>
      <td>723</td>
    </tr>
    <tr>
      <th>неоднозначные</th>
      <td>2</td>
    </tr>
  </tbody>
</table>

~~~~text
Представлено 15 интентов из 27. Разметку выполнил один разметчик.
~~~~

#### Позиция 70 · Ячейка 51: Текущая модель на внешних и внутренних тестах

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>известных</th>
      <th>верных первых</th>
      <th>в тройке</th>
      <th>Top-1</th>
      <th>Top-3</th>
      <th>macro-F1</th>
    </tr>
    <tr>
      <th>набор</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Ecommerce</th>
      <td>465</td>
      <td>267</td>
      <td>376</td>
      <td>0.5742</td>
      <td>0.8086</td>
      <td>0.4020</td>
    </tr>
    <tr>
      <th>ABCD</th>
      <td>99</td>
      <td>99</td>
      <td>99</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>Авторский тест</th>
      <td>48</td>
      <td>40</td>
      <td>46</td>
      <td>0.8333</td>
      <td>0.9583</td>
      <td>0.8592</td>
    </tr>
    <tr>
      <th>NeuroCheckout</th>
      <td>28</td>
      <td>14</td>
      <td>24</td>
      <td>0.5000</td>
      <td>0.8571</td>
      <td>0.4265</td>
    </tr>
    <tr>
      <th>CLINC150</th>
      <td>89</td>
      <td>86</td>
      <td>89</td>
      <td>0.9663</td>
      <td>1.0000</td>
      <td>0.9768</td>
    </tr>
    <tr>
      <th>Bitext test</th>
      <td>3122</td>
      <td>3110</td>
      <td>3120</td>
      <td>0.9962</td>
      <td>0.9994</td>
      <td>0.9907</td>
    </tr>
  </tbody>
</table>

[Исходный график в полном разрешении](docs/research/ecommerce-external-evaluation.png)

~~~~text
Ecommerce пересчитан на этом прогоне. Остальные значения — из отчёта с тем же SHA-256 артефакта.
~~~~

#### Позиция 71 · Ячейка 52: Ручная проверка нестандартных формулировок

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>текст</th>
      <th>интенты</th>
      <th>статус</th>
      <th>ручная проверка</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td></td>
      <td></td>
      <td>INVALID_INPUT</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>???</td>
      <td>contact_human_agent</td>
      <td>OOD</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1234</td>
      <td>edit_account</td>
      <td>OOD</td>
      <td>True</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Где мой заказ?</td>
      <td>contact_human_agent</td>
      <td>OOD</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Where is my refund?</td>
      <td>track_refund</td>
      <td>MANUAL_REVIEW</td>
      <td>True</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Reset my password and check my refund</td>
      <td>recover_password, track_refund</td>
      <td>MULTI_INTENT_REVIEW</td>
      <td>True</td>
    </tr>
  </tbody>
</table>

#### Позиция 72 · Ячейка 53: Ошибки текущей модели на ecommerce

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n</th>
      <th>exact</th>
      <th>errors</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>track_order</th>
      <td>192</td>
      <td>106</td>
      <td>86</td>
    </tr>
    <tr>
      <th>payment_issue</th>
      <td>145</td>
      <td>93</td>
      <td>52</td>
    </tr>
    <tr>
      <th>get_refund</th>
      <td>29</td>
      <td>8</td>
      <td>21</td>
    </tr>
    <tr>
      <th>track_refund</th>
      <td>19</td>
      <td>16</td>
      <td>3</td>
    </tr>
    <tr>
      <th>change_shipping_address</th>
      <td>18</td>
      <td>14</td>
      <td>4</td>
    </tr>
    <tr>
      <th>cancel_order</th>
      <td>12</td>
      <td>2</td>
      <td>10</td>
    </tr>
    <tr>
      <th>edit_account</th>
      <td>12</td>
      <td>5</td>
      <td>7</td>
    </tr>
    <tr>
      <th>delivery_period</th>
      <td>11</td>
      <td>7</td>
      <td>4</td>
    </tr>
    <tr>
      <th>recover_password</th>
      <td>9</td>
      <td>9</td>
      <td>0</td>
    </tr>
    <tr>
      <th>set_up_shipping_address</th>
      <td>8</td>
      <td>2</td>
      <td>6</td>
    </tr>
    <tr>
      <th>check_refund_policy</th>
      <td>4</td>
      <td>1</td>
      <td>3</td>
    </tr>
    <tr>
      <th>registration_problems</th>
      <td>3</td>
      <td>2</td>
      <td>1</td>
    </tr>
    <tr>
      <th>delete_account</th>
      <td>1</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>change_order</th>
      <td>1</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>check_payment_methods</th>
      <td>1</td>
      <td>1</td>
      <td>0</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>ошибок</th>
    </tr>
    <tr>
      <th>эталон</th>
      <th>предсказание</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>track_order</th>
      <th>change_shipping_address</th>
      <td>25</td>
    </tr>
    <tr>
      <th>get_refund</th>
      <th>track_refund</th>
      <td>20</td>
    </tr>
    <tr>
      <th>track_order</th>
      <th>delivery_options</th>
      <td>20</td>
    </tr>
    <tr>
      <th>payment_issue</th>
      <th>check_cancellation_fee</th>
      <td>17</td>
    </tr>
    <tr>
      <th>track_order</th>
      <th>delivery_period</th>
      <td>15</td>
    </tr>
    <tr>
      <th>payment_issue</th>
      <th>check_payment_methods</th>
      <td>12</td>
    </tr>
    <tr>
      <th>track_order</th>
      <th>registration_problems</th>
      <td>11</td>
    </tr>
    <tr>
      <th>edit_account</th>
      <th>registration_problems</th>
      <td>6</td>
    </tr>
    <tr>
      <th>payment_issue</th>
      <th>change_shipping_address</th>
      <td>5</td>
    </tr>
    <tr>
      <th>set_up_shipping_address</th>
      <th>registration_problems</th>
      <td>5</td>
    </tr>
  </tbody>
</table>

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>text</th>
      <th>эталон</th>
      <th>предсказание</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>It shipped to the wrong apartment. — this is v...</td>
      <td>track_order</td>
      <td>change_shipping_address</td>
    </tr>
    <tr>
      <th>1</th>
      <td>The return was delivered, but no refund yet. a...</td>
      <td>track_refund</td>
      <td>get_refund</td>
    </tr>
    <tr>
      <th>2</th>
      <td>You refunded the wrong amount. even after mult...</td>
      <td>get_refund</td>
      <td>track_refund</td>
    </tr>
    <tr>
      <th>3</th>
      <td>I can’t change my shipping method after orderi...</td>
      <td>change_order</td>
      <td>change_shipping_address</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Why was one of my items refunded without askin...</td>
      <td>check_refund_policy</td>
      <td>get_refund</td>
    </tr>
  </tbody>
</table>

#### Позиция 73 · Ячейка 54: Выводы этапа 11

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>авторские примеры</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>n</th>
      <td>12.00</td>
    </tr>
    <tr>
      <th>exact</th>
      <td>6.00</td>
    </tr>
    <tr>
      <th>exact_match</th>
      <td>0.50</td>
    </tr>
    <tr>
      <th>intent_micro_precision</th>
      <td>1.00</td>
    </tr>
    <tr>
      <th>intent_micro_recall</th>
      <td>0.75</td>
    </tr>
  </tbody>
</table>

~~~~text
Совпадение полного набора risk flags на авторских примерах 16 из 16
~~~~

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>второй набор авторских сценариев</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>n</th>
      <td>12.000000</td>
    </tr>
    <tr>
      <th>exact</th>
      <td>9.000000</td>
    </tr>
    <tr>
      <th>exact_match</th>
      <td>0.750000</td>
    </tr>
    <tr>
      <th>intent_micro_precision</th>
      <td>0.842105</td>
    </tr>
    <tr>
      <th>intent_micro_recall</th>
      <td>0.800000</td>
    </tr>
  </tbody>
</table>

~~~~text
Для текущей модели ложных разбиений на 48 одиночных авторских примерах: 0
~~~~

</details>

<a name="stage-12"></a>

## 12 · Итоги исследования и воспроизводимость

| Проверка MiniLM + BGE | Известных обращений | Top‑1 | Top‑3 | Macro‑F1 |
| --- | ---: | ---: | ---: | ---: |
| Bitext validation | 2 411 | 99,67% | 100% | 0,9851 |
| Bitext test | 3 122 | 99,62% | 99,94% | 0,9907 |
| Ecommerce | 465 | 57,4% | 80,9% | 0,4020 |
| ABCD | 99 | 100% | 100% | 1,0000 |
| Авторский тест | 48 | 83,3% | 95,8% | 0,8592 |
| NeuroCheckout | 28 | 50,0% | 85,7% | 0,4265 |
| CLINC150 · три интента | 89 | 96,6% | 100% | 0,9768 |

Прогон сохраняет метрики вместе с SHA‑256 модели и разбиения. В стабильных сценариях Bitext текущая модель почти всегда выбирает правильный интент. На внешнем ecommerce-тесте точность первого варианта ниже, зато тройка добавляет оператору **109** верных подсказок. Качество на независимо размеченном потоке поддержки ещё предстоит измерить. [Результаты и воспроизведение](docs/retail_refinement.md)

<a name="outputs-12"></a>

<details>

<summary>Сохранённый вывод ячеек · этап 12 (4)</summary>

#### Позиция 75 · Ячейка 55: Сводка оценок текущего артефакта

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>известных</th>
      <th>Top-1</th>
      <th>Top-3</th>
      <th>macro-F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Bitext validation</th>
      <td>2411</td>
      <td>0.9967</td>
      <td>1.0000</td>
      <td>0.9851</td>
    </tr>
    <tr>
      <th>Ecommerce</th>
      <td>465</td>
      <td>0.5742</td>
      <td>0.8086</td>
      <td>0.4020</td>
    </tr>
    <tr>
      <th>ABCD</th>
      <td>99</td>
      <td>1.0000</td>
      <td>1.0000</td>
      <td>1.0000</td>
    </tr>
    <tr>
      <th>Авторский тест</th>
      <td>48</td>
      <td>0.8333</td>
      <td>0.9583</td>
      <td>0.8592</td>
    </tr>
    <tr>
      <th>NeuroCheckout</th>
      <td>28</td>
      <td>0.5000</td>
      <td>0.8571</td>
      <td>0.4265</td>
    </tr>
    <tr>
      <th>CLINC150</th>
      <td>89</td>
      <td>0.9663</td>
      <td>1.0000</td>
      <td>0.9768</td>
    </tr>
    <tr>
      <th>Bitext test</th>
      <td>3122</td>
      <td>0.9962</td>
      <td>0.9994</td>
      <td>0.9907</td>
    </tr>
  </tbody>
</table>

#### Позиция 76 · Ячейка 56: Архив модели, паспорта и отчёта

~~~~text
Архив с моделью, паспортом и results.json: intent_notebook_results.zip
Для запуска артефакта нужны энкодеры из models/encoder.
~~~~

#### Позиция 77 · Ячейка 57: Где проверить цифры доклада

- README.md — эти же этапы, сохранённые выводы и графики.
- docs/retail_refinement.md — результаты MiniLM + BGE на отдельных выборках.
- reports/retail_refinement.json — отчёт с хешем артефакта и метриками по интентам.

#### Позиция 78 · Ячейка 58: Итог проекта

Текущая модель **MiniLM + BGE** дала на Bitext validation **99.67% Top-1**
и **0.9851 macro-F1**.

На внешней ecommerce-выборке первый ответ совпал с разметкой в **267 из 465**
случаев (**57.4%**), а правильный интент вошёл в тройку в **376 из 465**.
Используйте эти значения вместе с указанием выборки и роли оператора.

На сопоставленном подмножестве ABCD точный первый ответ получен в **99/99**,
на NeuroCheckout — в **14/28**.
CLINC150 проверяет только три известных интента. Результаты внешних тестов показывают, что пользу
ранжированных подсказок можно измерить отдельно от готовности автоматической маршрутизации.
В демо итоговый маршрут подтверждает оператор.

</details>

<a name="current-demo"></a>

## Что вошло в текущую версию демо

В Colab используется **MiniLM + BGE и LinearSVC с калибровкой**. Ниже обе версии сравниваются на одинаковых выборках. Top‑1 означает верный первый вариант, Top‑3 — наличие правильного интента среди трёх первых подсказок.

| Выборка с известным интентом | Top‑1 MiniLM → MiniLM + BGE | Top‑3 MiniLM → MiniLM + BGE |
| --- | ---: | ---: |
| Ecommerce | 265 → **267 / 465** | 365 → **376 / 465** |
| CLINC150, три интента | 70 → **86 / 89** | 79 → **89 / 89** |
| NeuroCheckout | 14 → **14 / 28** | 22 → **24 / 28** |
| Bitext test | 3 110 → **3 110 / 3 122** | 3 116 → **3 120 / 3 122** |

В ecommerce-тесте ещё **109** обращений получили верный вариант на втором или третьем месте. Поэтому ранжированный список полезен оператору даже там, где первое предсказание требует исправления. [Таблица по всем внешним наборам](docs/retail_refinement.md) · [Машиночитаемые результаты](reports/retail_refinement.json)

У входного фильтра свои решения и метрики. В Gradio можно проверить три разных случая:

| Пример | Действие, которое показывает демо |
| --- | --- |
| **Spam offer** | Предлагает карантин для сообщения с рекламным предложением. |
| **Report a spam message** | Передаёт оператору жалобу клиента на полученный спам. |
| **Reply to an agent** | Передаёт короткий ответ, потому что предыдущая реплика оператора запрашивает номер заказа. |

В тесте на авторских сценариях правило карантина сработало на **4 из 12** спам-сообщений и на **0 из 15** легитимных обращений. В режиме API `shadow` результат фильтра доступен в `proposed_action`, фактическое действие для очереди остаётся `FORWARD`. [Полные метрики фильтра и режимы API](docs/intake_filter.md)

<a name="quickstart"></a>

## Запуск и работа с проектом

**Colab.** Откройте демо, запустите ячейку ▶, затем выберите **Open the full interface in a new tab**. Если публичный туннель недоступен, ячейка предложит личную ссылку и форму в выводе. [Ноутбук демо](https://colab.research.google.com/github/SofiCholoian888/support-ticket-router/blob/90d1b207e95da06c936c9c2bb51cdbefd24b5ca6/notebooks/Demo_Gradio_Colab.ipynb)

**Локально.** Для модели демо нужны Python 3.11+ и Linux x86‑64 с AVX2.

```bash
git clone --branch codex/router-review-fixes https://github.com/SofiCholoian888/support-ticket-router.git
cd support-ticket-router
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api,demo,semantic,dev]'
python app.py --models models/colab
```

Gradio доступен на `http://127.0.0.1:7860`. Для локального API задайте значения в `.env` и загрузите их перед запуском.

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

```bash
curl -fsS http://127.0.0.1:8000/v1/classify \
  -H 'Content-Type: application/json' \
  -d '{"text":"Where is my refund?"}'
python app.py --models models/colab --batch reports/app_batch_input.csv --out /tmp/routed.csv
```

Для этого запроса текущая модель предложила `track_refund` в категории `REFUNDS`, со статусом `MANUAL_REVIEW`. Пакетная команда обработала **19 строк**. [Контракт API](docs/api.md)

**Docker Compose.** Для сборки API с символьным LinearSVC сначала подготовьте артефакт из train.

```bash
python -m support_router.train
docker compose up --build -d
curl --fail http://localhost:8000/ready
```

API доступен на порту 8000, Prometheus — на 9090. [Compose](docker-compose.yml) · [Эксплуатация и проверка готовности](docs/runbook.md)

### Источники данных

| Источник | Для чего использован | Лицензия | Версия |
| --- | --- | --- | --- |
| [Bitext Customer Support Sample](data/raw/README.txt) | Обучение, калибровка, validation и test | [CDLA‑Sharing 1.0](data/raw/LICENSE.txt) | Снимок 2020 |
| [ABCD 1.1](docs/external_support.md) | Разыгранные диалоги для адаптации и оценки | [MIT](data/external_support/LICENSE-ABCD.txt) | Зафиксированный снимок |
| [While AI E‑Commerce Intent](docs/external_support.md) | Синтетические реплики для обучения | CC BY 4.0 | Зафиксированный снимок |
| [NeuroCheckout](docs/external_support.md) | Проверка переноса на синтетических сценариях | CC BY 4.0 | Зафиксированный тест |
| [CLINC150](data/eval/clinc_retail_transfer.tsv) | Внешний тест трёх известных интентов | [CC BY 3.0](data/eval/LICENSE-CLINC.txt) | Зафиксированный тест |
| [Ecommerce challenge](docs/ecommerce_external_benchmark_protocol.md) | Внешняя проверка с разметкой проекта | MIT у исходного датасета | Зафиксированный тест |
| [UCI SMS, YouTube Spam и BANKING77](docs/intake_filter.md) | Обучение и оценка входного фильтра | CC BY 4.0 | Зафиксированные выборки |
| [Авторские сценарии](data/domain_intent/) | Доменная адаптация и диагностические тесты | Отдельная лицензия в репозитории не указана | Версия в репозитории |

### Участие и лицензия

Авторы пока не указали общую лицензию на код проекта. Лицензии энкодеров опубликованы рядом с артефактами. Для ошибок и предложений есть GitHub Issues. Изменения модели удобно проверять сравнением с базовой версией на одинаковых разбиениях. [MiniLM · Apache‑2.0](models/encoder/LICENSE) · [BGE · MIT](models/encoder/bge/LICENSE) · [GitHub Issues](https://github.com/SofiCholoian888/support-ticket-router/issues)

Для проверки изменений после установки зависимостей выполните `python -m pytest -q` и `ruff check app.py src scripts tests`.

<a name="output-index"></a>

## Указатель выводов ноутбука

Номера соответствуют позиции в файле `.ipynb`, включая текстовые ячейки. По заголовку можно найти ячейку в Colab. Ссылка ведёт к раскрываемому выводу соответствующего этапа.

<details>
<summary>Открыть указатель всех 61 ячеек</summary>

| Позиция | Ячейка | Вывод | Где открыть |
| ---: | --- | --- | --- |
| 1 | Ячейка 1: Подготовка окружения | текст | [Этап 1](#outputs-01) |
| 3 | Ячейка 2: Загрузка датасета | текст, таблица | [Этап 2](#outputs-02) |
| 4 | Ячейка 3: Примеры интентов по категориям | таблица, текст | [Этап 2](#outputs-02) |
| 5 | Ячейка 4: Примеры флагов | текст, таблица | [Этап 2](#outputs-02) |
| 6 | Ячейка 5: Проверка плейсхолдеров | текст, таблица | [Этап 2](#outputs-02) |
| 7 | Ячейка 6: Дубликаты и пустые тексты | текст | [Этап 2](#outputs-02) |
| 8 | Ячейка 7: Длины текстов | таблица, график | [Этап 2](#outputs-02) |
| 9 | Ячейка 8: Частоты отдельных флагов | таблица, текст | [Этап 2](#outputs-02) |
| 11 | Ячейка 9: Распределение категорий и интентов | график, текст | [Этап 3](#outputs-03) |
| 12 | Ячейка 10: Дубликаты — подробно | текст | [Этап 3](#outputs-03) |
| 13 | Ячейка 11: Топ слов и биграмм по категориям | текст | [Этап 3](#outputs-03) |
| 14 | Ячейка 12: ОБЛАКО СЛОВ | график | [Этап 3](#outputs-03) |
| 15 | Ячейка 13: Облако слов по классам | график | [Этап 3](#outputs-03) |
| 16 | Ячейка 14: Доля текстов с ключевыми маркерами | таблица | [Этап 3](#outputs-03) |
| 17 | Ячейка 15: Похожие классы (косинусное сходство) | таблица | [Этап 3](#outputs-03) |
| 18 | Ячейка 16: Тепловая карта сходства классов | график | [Этап 3](#outputs-03) |
| 19 | Ячейка 17: Флаги по категориям | таблица, текст | [Этап 3](#outputs-03) |
| 22 | Ячейка 18: Очистка данных | текст | [Этап 4](#outputs-04) |
| 23 | Ячейка 19: Функция preprocess() | таблица | [Этап 4](#outputs-04) |
| 24 | Ячейка 20: Очистка и подготовка к сплиту | текст, таблица | [Этап 4](#outputs-04) |
| 25 | Ячейка 21: Разбиение по группам похожих фраз | таблица | [Этап 4](#outputs-04) |
| 26 | Ячейка 22: Проверка на утечку (после дедупликации) | таблица | [Этап 4](#outputs-04) |
| 27 | Ячейка 23: Сохранение сплитов | таблица, текст | [Этап 4](#outputs-04) |
| 30 | Ячейка 24: Загрузка сплитов из data/processed | таблица | [Этап 5](#outputs-05) |
| 31 | Ячейка 25: DummyClassifier — нижняя граница | текст | [Этап 5](#outputs-05) |
| 32 | Ячейка 26: Baseline — TF-IDF + LogisticRegression | текст | [Этап 5](#outputs-05) |
| 33 | Ячейка 27: Топ-признаки по классам | таблица | [Этап 5](#outputs-05) |
| 34 | Ячейка 28: Кривая обучения (bias/variance) | график | [Этап 5](#outputs-05) |
| 35 | Ячейка 29: GroupSplit — разбиение по группам перефразировок | текст, таблица | [Этап 5](#outputs-05) |
| 36 | Ячейка 30: clean → noisy по флагам | таблица | [Этап 5](#outputs-05) |
| 37 | Ячейка 31: LOIO в командной версии | таблица, текст | [Этап 5](#outputs-05) |
| 38 | Ячейка 32: Итоговая таблица baseline | таблица | [Этап 5](#outputs-05) |
| 41 | Ячейка 33: Фабрики моделей (архивное сравнение) | таблица | [Этап 6](#outputs-06) |
| 42 | Ячейка 34: Сравнение моделей на фиксированном validation | таблица, текст | [Этап 6](#outputs-06) |
| 43 | Ячейка 35: Выбор MiniLM + BGE по validation | таблица, текст | [Этап 6](#outputs-06) |
| 44 | Ячейка 36: Калибровка текущей модели и справка по символьному baseline | таблица, текст | [Этап 6](#outputs-06) |
| 46 | Ячейка 37: Оценка экспортированной модели MiniLM + BGE | текст | [Этап 7](#outputs-07) |
| 47 | Ячейка 38: Метрики и матрица ошибок на validation | таблица, график | [Этап 7](#outputs-07) |
| 48 | Ячейка 39: Bootstrap CI95 для MiniLM + BGE | таблица, текст | [Этап 7](#outputs-07) |
| 49 | Ячейка 40: Калибровка уверенности | график, таблица | [Этап 7](#outputs-07) |
| 50 | Ячейка 41: Покрытие и ошибки текущей модели при разных порогах | график, таблица, текст | [Этап 7](#outputs-07) |
| 51 | Ячейка 42: Синтетический OOD-набор | таблица | [Этап 7](#outputs-07) |
| 52 | Ячейка 43: OOD и передача на ручную проверку | таблица | [Этап 7](#outputs-07) |
| 53 | Ячейка 44: Демо-фразы (заранее зафиксированы) | таблица | [Этап 7](#outputs-07) |
| 54 | Ячейка 45: Сохранение и повторная загрузка модели | текст | [Этап 7](#outputs-07) |
| 55 | Ячейка 46: Сборка results.json | текст | [Этап 7](#outputs-07) |
| 58 | Инициализация окружения и загрузка модели | текст | [Этап 8](#outputs-08) |
| 59 | Маршрутизация обращений и логика низкой уверенности | таблица | [Этап 8](#outputs-08) |
| 60 | Веб-интерфейс Gradio с Top-3, логированием и примерами | текст | [Этап 9](#outputs-09) |
| 64 | Ячейка 47: Из чего состоит проект | таблица | [Этап 10](#outputs-10) |
| 65 | Ячейка 48: Проверка приложений в отдельных процессах | текст | [Этап 10](#outputs-10) |
| 68 | Ячейка 49: Автотесты | текст | [Этап 11](#outputs-11) |
| 69 | Ячейка 50: Состав внешней ecommerce-выборки | таблица, текст | [Этап 11](#outputs-11) |
| 70 | Ячейка 51: Текущая модель на внешних и внутренних тестах | таблица, график, текст | [Этап 11](#outputs-11) |
| 71 | Ячейка 52: Ручная проверка нестандартных формулировок | таблица | [Этап 11](#outputs-11) |
| 72 | Ячейка 53: Ошибки текущей модели на ecommerce | таблица | [Этап 11](#outputs-11) |
| 73 | Ячейка 54: Выводы этапа 11 | таблица, текст | [Этап 11](#outputs-11) |
| 75 | Ячейка 55: Сводка оценок текущего артефакта | таблица | [Этап 12](#outputs-12) |
| 76 | Ячейка 56: Архив модели, паспорта и отчёта | текст | [Этап 12](#outputs-12) |
| 77 | Ячейка 57: Где проверить цифры доклада | вывод | [Этап 12](#outputs-12) |
| 78 | Ячейка 58: Итог проекта | вывод | [Этап 12](#outputs-12) |

</details>

## Команда

| Участник | Роль в проекте |
| --- | --- |
| Екатерина Севастьянова | анализ данных, интеграция, обучение моделей |
| Софи Чолоян | анализ данных и обучение моделей, Код-ревьюер |
| Дмитрий Шайнуров | обучение и тестирование моделей, анализ результатов и метрик |
| Артур Халимов | анализ данных, тестирование, интеграция, маршрутизация обращений |
| Марк Левичкин | анализ данных, интеграция, маршрутизация обращений, подготовка документации |
