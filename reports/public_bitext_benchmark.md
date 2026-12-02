# Public Bitext results and comparability

## Dataset versions

This project uses the Bitext 2020 sample CSV registered in `data/metadata/bitext_taxonomy.json`: 21,534 source rows, 27 intents and 11 categories. Its source hash is fixed in the registry. The newer Bitext LLM customer-support dataset is a different release and must not be merged into this corpus or used to silently rename its labels.

The newer release is published as 26,872 question/answer pairs and uses an `instruction/category/intent/response` schema. Its labels include `check_invoice`, `INVOICE`, `REFUND`, `SHIPPING_ADDRESS`, and `SUBSCRIPTION`; this project retains the 2020 CSV labels such as `check_invoices`, `INVOICES`, `REFUNDS`, `SHIPPING`, and parent `NEWSLETTER`. The Hugging Face card says 27 intents in 10 categories, while Bitext's GitHub README lists 11 category headings. These version and metadata differences make the newer release unsuitable as a drop-in replacement. See the [newer Hugging Face dataset card](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) and [Bitext's dataset repository](https://github.com/bitext/customer-support-llm-chatbot-training-dataset).

Both releases are synthetic. Results on either corpus describe performance on that generated data; they do not establish production performance on real customer messages.

## Bitext's Rasa embedding study

Bitext's *Benchmarking Rasa using LLMs* reports a separate external customer-support evaluation set of 715 examples. It trains Rasa DIET intent models using 5, 10, 50, 100, or 300 examples per intent and reports high-confidence accuracy. The compared feature/model configurations include base DIET, spaCy embeddings, TOD-BERT, LaBSE, and DialoGPT, with further training on the in-domain examples.

| Embedding configuration | 5 per intent | 10 | 50 | 100 | 300 |
|---|---:|---:|---:|---:|---:|
| Basic DIET | 68.25% | 73.14% | 79.30% | 79.44% | 80.28% |
| spaCy | 65.87% | 74.82% | 80.28% | 80.00% | 80.70% |
| TOD-BERT | 64.75% | 72.16% | 82.37% | 83.07% | 84.61% |
| LaBSE | 71.75% | 75.10% | 85.31% | 84.19% | 86.29% |
| DialoGPT | 67.41% | 70.76% | 81.39% | 82.09% | 81.95% |

Source: Bitext, [*Benchmarking Rasa using LLMs*](https://www.bitext.com/wp-content/uploads/2023/07/Benchmarking-Rasa-using-LLMs-Bitext.pdf), pp. 2–5. The paper identifies the external set size and training-size sweep, but it does not publish a per-class report, macro-F1, confidence threshold, or enough split detail to reproduce that evaluation. Treat these accuracy figures as a public reference, not a directly comparable score for this project.

## Public DistilBERT card

The [Janvi17 DistilBERT model card](https://huggingface.co/Janvi17/customer-support-ticket-classifier) self-reports 100% accuracy and macro-F1 on 2,464 held-out examples. Its own training details specify the newer 26,872-row dataset, 24,635 rows after deduplication, and a stratified 80/10/10 split. The model predicts 11 broad categories, not this project's 27 fine-grained intents, and uses category spellings from the newer release. The card also reports a TF-IDF + Logistic Regression baseline at 99.7% on its split.

This result is not evidence that the 2020 intent classifier reaches 100%: it uses another dataset release, another target granularity, and another split protocol. The card labels its evaluation self-reported and describes failures on negation and unrelated or empty inputs. No independent reproduction is available here.

## What can be compared

| Result | Target | Data/evaluation | Use in this project |
|---|---|---|---|
| Bitext 2023 DIET embedding study | 27 intents | 715-example external set; training size varies | Context for the value of embeddings and data size; protocol is not detailed enough for a direct numeric comparison. |
| Public DistilBERT card | 11 broad categories | Newer Bitext release; stratified random split after deduplication | Context only; different release, labels, and target level. |
| This repository's new comparison | 27 original 2020 intents; category derived from intent | Fixed lexical-group validation split; see `intent_model_comparison.csv` | Candidate selection within this project. Natural and no-keywords intent scores remain unavailable until independently labeled. |

The project should choose models from the same fixed validation partition and report the final locked in-corpus test only once after model selection. Independent human-authored intent evaluation remains a separate requirement; synthetic public benchmark figures cannot substitute for it.
