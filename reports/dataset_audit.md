# Bitext dataset audit

## Source identity

- Dataset: `bitext_customer_support_sample_en`, version `2020`.
- Source CSV: `19a3031d649ce432202acd807630b1b52884507185f32832d58714f3fac7d82b` (SHA-256; verified against the taxonomy registry).
- Rows: 21,534; categories: 11; intents: 27.
- The CSV is the English Bitext Sample corpus. Its generation-variation flags and repeated lexical templates indicate synthetic, template-driven data; scores on it do not establish quality on real customer messages.

## Cleaning and text profile

- Distinct raw utterances: 21,513; exact duplicate rows: 21.
- After the production text normalization: 19,700 distinct texts; 1,834 duplicate rows removed. Conflicting normalized labels: 0 groups.
- Expected cleaned count: 19,700. Short texts are retained and reported separately by the split builder.
- Character length (raw text): min 10, median 51, p95 83, max 128.
- Word length (raw whitespace tokens): min 2, median 10, p95 18, max 28.
- Rows containing a recognized placeholder shape: 0. No placeholder was found by the documented `\{\{[^{}]*\}\}|\{[^{}]*\}|<[a-z][a-z ]*>` scan.

## Label balance

The largest intent is `payment_issue` (4,366); the smallest is `cancel_order` (36), a 121.3:1 ratio. This makes macro-F1 and per-class recall necessary alongside accuracy.

| Category | Examples |
|---|---:|
| `ACCOUNT` | 4,557 |
| `CANCELLATION_FEE` | 360 |
| `CONTACT` | 3,081 |
| `DELIVERY` | 501 |
| `FEEDBACK` | 1,326 |
| `INVOICES` | 2,443 |
| `NEWSLETTER` | 236 |
| `ORDER` | 2,256 |
| `PAYMENT` | 4,636 |
| `REFUNDS` | 1,932 |
| `SHIPPING` | 206 |

| Intent | Parent category | Examples |
|---|---|---:|
| `create_account` | `ACCOUNT` | 2,122 |
| `delete_account` | `ACCOUNT` | 913 |
| `edit_account` | `ACCOUNT` | 133 |
| `recover_password` | `ACCOUNT` | 986 |
| `registration_problems` | `ACCOUNT` | 130 |
| `switch_account` | `ACCOUNT` | 273 |
| `check_cancellation_fee` | `CANCELLATION_FEE` | 360 |
| `contact_customer_service` | `CONTACT` | 2,055 |
| `contact_human_agent` | `CONTACT` | 1,026 |
| `delivery_options` | `DELIVERY` | 360 |
| `delivery_period` | `DELIVERY` | 141 |
| `complaint` | `FEEDBACK` | 746 |
| `review` | `FEEDBACK` | 580 |
| `check_invoices` | `INVOICES` | 1,013 |
| `get_invoice` | `INVOICES` | 1,430 |
| `newsletter_subscription` | `NEWSLETTER` | 236 |
| `cancel_order` | `ORDER` | 36 |
| `change_order` | `ORDER` | 926 |
| `place_order` | `ORDER` | 70 |
| `track_order` | `ORDER` | 1,224 |
| `check_payment_methods` | `PAYMENT` | 270 |
| `payment_issue` | `PAYMENT` | 4,366 |
| `check_refund_policy` | `REFUNDS` | 479 |
| `get_refund` | `REFUNDS` | 1,150 |
| `track_refund` | `REFUNDS` | 303 |
| `change_shipping_address` | `SHIPPING` | 110 |
| `set_up_shipping_address` | `SHIPPING` | 96 |

## Generation flags

Flags are source annotations, not model labels. Counts below count a flag once per row; the production cleaner unions distinct flags across normalized duplicates.

| Flag | Rows |
|---|---:|
| `B` | 21,534 |
| `C` | 10,911 |
| `D` | 2,596 |
| `E` | 392 |
| `I` | 12,766 |
| `L` | 18,752 |
| `M` | 2,836 |
| `P` | 2,888 |
| `Q` | 9,552 |
| `S` | 1,884 |
| `W` | 1,047 |
| `Z` | 3,412 |

## Limits

The source has no real support conversations, author identifiers, or explicit template IDs. This audit cannot establish natural-language generalization. Template overlap is therefore approximated with the frozen word and character TF-IDF grouping in the split audit; an independently authored or permissioned real-world test set is still required.
