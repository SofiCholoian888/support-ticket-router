# Risk detection: ручные smoke-примеры

Базовая модель: `linsvc_char_C1`, калибровка `temperature`. Bitext SHA-256: `19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b`. Train/calibration/validation: 11749/2418/2411 строк. Хеши split: train `afca20259836113a0fe5d8dd23f88431db9d880e575e622dc836ba6af1b547c8`, calibration `cdc9f9f76696b3b7789383e5dacf457c601bc0c419dd774dd1b3d0a430397d8a`, validation `bbcc0a332778f671f61533bbb172b9fc5a341a48a013fc107e59addd14103a86`. Скрипт читает train, calibration и validation; `test.csv` не открывается.

Результат на 16 вручную составленных probe-примерах: точное совпадение ожидаемого набора risk flags у 16/16.

| Flag | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `ABUSE_LANGUAGE` | 2 | 0 | 0 | 1.000 | 1.000 |
| `POSSIBLE_FRAUD` | 3 | 0 | 0 | 1.000 | 1.000 |
| `POSSIBLE_LEGAL_CLAIM` | 2 | 0 | 0 | 1.000 | 1.000 |
| `POSSIBLE_THREAT` | 3 | 0 | 0 | 1.000 | 1.000 |

Набор включает 10 заранее известных положительных формулировок и 6 отрицательных/контекстных примеров. Они написаны одним автором для проверки конкретных правил. Результат 1.000 на таком smoke-наборе не является оценкой production precision/recall и не доказывает полноту обнаружения угроз, мошенничества, юридических рисков или оскорблений. Risk flags — отдельный сигнал review, не метка Bitext и не самостоятельное решение о блокировке.
