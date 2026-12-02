# Multi-intent диагностика

Базовая модель: `linsvc_char_C1`; Bitext SHA-256: `19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b`. Train/calibration/validation: 11749/2418/2411 строк. Хеши split: train `afca20259836113a0fe5d8dd23f88431db9d880e575e622dc836ba6af1b547c8`, calibration `cdc9f9f76696b3b7789383e5dacf457c601bc0c419dd774dd1b3d0a430397d8a`, validation `bbcc0a332778f671f61533bbb172b9fc5a341a48a013fc107e59addd14103a86`. Скрипт читает train, calibration и validation; `test.csv` не открывается.

Источник — 12 авторских примеров с двумя ожидаемыми интентами. Они помечены в коде как `post_selection_single_author_pending_independent_review`; это регрессионный набор для эвристического разбиения, а не независимая оценка.

Exact-set match: **5/12 = 41.7%**. Micro precision: 0.789; micro recall: 0.625. Статусы: {'MANUAL_REVIEW': 5, 'MULTI_INTENT_REVIEW': 7}; review_required=12/12.

| # | Expected intents | Predicted intents | Exact set | Status |
|---:|---|---|:---:|---|
| 1 | get_invoice, recover_password | recover_password | no | `MANUAL_REVIEW` |
| 2 | cancel_order, check_payment_methods | cancel_order, check_payment_methods | yes | `MULTI_INTENT_REVIEW` |
| 3 | newsletter_subscription, payment_issue | newsletter_subscription, payment_issue | yes | `MULTI_INTENT_REVIEW` |
| 4 | change_shipping_address, track_order | change_order, check_invoices | no | `MULTI_INTENT_REVIEW` |
| 5 | get_invoice, get_refund | check_invoices | no | `MANUAL_REVIEW` |
| 6 | delete_account, recover_password | delete_account, recover_password | yes | `MULTI_INTENT_REVIEW` |
| 7 | get_invoice, payment_issue | get_invoice, track_order | no | `MULTI_INTENT_REVIEW` |
| 8 | delivery_options, track_order | delivery_options, track_order | yes | `MULTI_INTENT_REVIEW` |
| 9 | change_shipping_address, recover_password | change_shipping_address, recover_password | yes | `MULTI_INTENT_REVIEW` |
| 10 | check_refund_policy, get_invoice | check_refund_policy | no | `MANUAL_REVIEW` |
| 11 | complaint, contact_human_agent | complaint | no | `MANUAL_REVIEW` |
| 12 | get_refund, payment_issue | payment_issue | no | `MANUAL_REVIEW` |

## Ограничения

Все примеры требуют ручной проверки. Текущая реализация — эвристическое разбиение по союзам/разделителям с независимой классификацией частей. На этом небольшом наборе exact-set качество недостаточно для автоматической отправки результата; полный независимый benchmark на 27 интентах отсутствует.
