"""Local demo for Text → original Bitext Intent → parent Category."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import support_router as router  # noqa: E402
from support_router.config import MAX_TEXT_CHARS  # noqa: E402


EXAMPLES = [
    "I want to cancel my order",
    "I can't log in",
    "Where is my refund?",
    "My card was charged twice for the same purchase",
    "I moved last week, so my shipping address needs changing",
    "How do I unsubscribe from your newsletter?",
    "I'm going to sue you",
    "Где мой заказ?",
]


def load_classifier(models_dir=None):
    return router.load_bundle(models_dir or router.models_dir(), trust_local_artifact=True)


def classify_csv(src, dst, model):
    import pandas as pd

    frame = pd.read_csv(src, dtype=str, keep_default_na=False)
    column = next((name for name in ("text", "utterance") if name in frame.columns), None)
    if column is None:
        raise ValueError("CSV must contain a text or utterance column")
    results = router.classify_batch(frame[column].tolist(), model)
    rows = []
    for index, result in enumerate(results):
        prediction = result.get("classification") or {}
        intent = prediction.get("intent") or {}
        category = prediction.get("category") or {}
        model_info = result["model"]
        intents = prediction.get("intents", [])
        rows.append({
            "row": index,
            "intent": intent.get("label"),
            "intent_confidence": intent.get("confidence"),
            "category": category.get("label"),
            "category_confidence": category.get("confidence"),
            "status": result["status"],
            "review_required": result["review_required"],
            "risk_flags": ";".join(result["risk_flags"]),
            "reason_codes": ";".join(result["reason_codes"]),
            "model_id": model_info["model_id"],
            "taxonomy_version": model_info["taxonomy_version"],
            "intents": json.dumps(intents, ensure_ascii=False),
        })
    pd.DataFrame(rows).to_csv(dst, index=False)
    return len(rows)


def build_ui(model, metadata):
    import gradio as gr

    card = {
        "model_id": model.model_id,
        "model_name": model.model_name,
        "taxonomy_version": metadata.get("taxonomy_version"),
        "dataset_id": metadata.get("dataset_id"),
        "target_column": "intent",
    }

    def run(text):
        return router.classify_text_multi(text, model)

    with gr.Blocks(title="Support Ticket Intent Classifier", analytics_enabled=False) as demo:
        gr.Markdown("# Support Ticket Intent Classifier")
        gr.Markdown(
            "Исследовательская классификация: текст → один из 27 исходных интентов Bitext → "
            "родительская категория. Автоматическая передача обращений не выполняется. "
            "Пока пороги не подтверждены, результат требует проверки оператором."
        )
        gr.JSON(value=card, label="Модель и таксономия")
        text = gr.Textbox(lines=4, max_length=MAX_TEXT_CHARS, label="Текст обращения",
                          placeholder="Напишите обращение на английском")
        gr.Examples(examples=[[item] for item in EXAMPLES], inputs=text)
        submit = gr.Button("Классифицировать", variant="primary")
        output = gr.JSON(label="Результат")
        submit.click(run, inputs=text, outputs=output, api_name="classify")
        text.submit(run, inputs=text, outputs=output, api_visibility="private")
    return demo


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classify support text with the original Bitext taxonomy")
    parser.add_argument("--models", default=str(router.models_dir()))
    parser.add_argument("--batch", help="CSV input with a text or utterance column")
    parser.add_argument("--out", help="CSV output for --batch")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--check", action="store_true", help="load the model and classify fixed smoke examples")
    args = parser.parse_args(argv)
    model, metadata = load_classifier(args.models)
    if args.check:
        examples = ["I want to cancel my order", "Where is my refund?", "Где мой заказ?"]
        print(json.dumps(router.classify_batch(examples, model), ensure_ascii=False, indent=2))
        return
    if args.batch:
        if not args.out:
            parser.error("--out is required with --batch")
        count = classify_csv(args.batch, args.out, model)
        print(f"Classified {count} rows into {args.out}")
        return
    if args.out:
        parser.error("--out can only be used with --batch")
    build_ui(model, metadata).launch(server_name=args.host, server_port=args.port, show_error=False)


if __name__ == "__main__":
    main()
