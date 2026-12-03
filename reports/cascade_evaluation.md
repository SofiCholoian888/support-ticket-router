# Cascade и semantic candidates

Базовая модель: `linsvc_char_C1`, калибровка `temperature`. Bitext SHA-256: `19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b`. Train/calibration/validation: 11749/2418/2411 строк. Хеши split: train `afca20259836113a0fe5d8dd23f88431db9d880e575e622dc836ba6af1b547c8`, calibration `cdc9f9f76696b3b7789383e5dacf457c601bc0c419dd774dd1b3d0a430397d8a`, validation `bbcc0a332778f671f61533bbb172b9fc5a341a48a013fc107e59addd14103a86`. Скрипт читает train, calibration и validation; `test.csv` не открывается.

В CI сравнивались отдельные direct, category-first, joint lexical и pinned MiniLM-кандидаты. В актуальном intent-пути нет составного каскада, который последовательно переключает модели.

| Кандидат | Validation intent macro-F1 | Model size, байт |
|---|---:|---:|
| `linsvc_char_C1` | 0.987362 | 1268256 |
| `linsvc_wc_C1` | 0.988652 | 1860048 |
| `semantic_svc_C1` | 0.987731 | 23601010 |
| `TF-IDF category-first conditional LR` | 0.953156 | 498549 |
| `TF-IDF shared-feature two-head LR` | 0.975976 | 799727 |

Победившее правило остаётся простым direct char TF-IDF + LinearSVC: combined word/char модель улучшает macro-F1 лишь внутри заранее заданного tie band; semantic SVC близок по macro-F1, но использует существенно больший encoder и измеренно медленнее на CI runner. Category-first и two-head baseline уступают по macro-F1. Результаты относятся только к шаблонному Bitext validation.

**Каскад не выбран.** Нет независимо размеченной закрытой выборки, на которой можно доказать улучшение каскада по error/cost trade-off; авторские OOD и multi-intent cases post-selection. Нельзя добавлять второй этап только ради сложности.
