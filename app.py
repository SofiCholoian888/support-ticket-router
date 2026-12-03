"""Gradio demo for Text → original Bitext Intent → parent Category.

Use --share to create a temporary gradio.live link.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import support_router as router  # noqa: E402
from support_router.config import MAX_TEXT_CHARS  # noqa: E402
from support_router.feedback import (  # noqa: E402
    MULTIPLE,
    NEEDS_CLARIFICATION,
    OUT_OF_SCOPE,
    ROUTED,
    append_feedback,
    make_triage_feedback_event,
)
from support_router.intake_filter import CLARIFICATION_PROMPT, CLARIFY, FORWARD, load_intake_filter  # noqa: E402
from support_router.taxonomy import INTENTS  # noqa: E402
from support_router.text import text_id  # noqa: E402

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


def build_ui(model, metadata, feedback_path=None):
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
        if feedback_path is None:
            submit.click(run, inputs=text, outputs=output, api_name="classify")
            text.submit(run, inputs=text, outputs=output, api_visibility="private")
        else:
            review_state = gr.State()
            suggestions = gr.Markdown()
            gr.Markdown("### Проверка оператором")
            reviewer = gr.Textbox(label="Идентификатор оператора")
            decision = gr.Radio(
                choices=[("Один маршрут", ROUTED), ("Несколько просьб", MULTIPLE),
                         ("Вне таксономии", OUT_OF_SCOPE), ("Нужно уточнение", NEEDS_CLARIFICATION)],
                label="Решение оператора",
            )
            labels = gr.Dropdown(choices=list(INTENTS), multiselect=True, label="Подтверждённые интенты")
            safe_text = gr.Textbox(label="Обезличенный текст для обучения (необязательно)", max_length=MAX_TEXT_CHARS)
            save = gr.Button("Записать решение")
            message = gr.Markdown()

            def classify_for_review(text):
                result = router.classify_text_multi(text, model, top_k=3)
                classification = result.get("classification") or {}
                ranked = (classification.get("intent") or {}).get("top_k", [])
                shown = [option["label"] for option in ranked] or [
                    item["intent"] for item in classification.get("intents", [])
                ]
                preview = "**Подсказки модели** " + ", ".join(shown) if shown else "Модель не предложила маршрут."
                return result, (result, time.monotonic(), text_id(text)), preview, None, [], "", ""

            def save_review(state, outcome, intents, reviewer_id, deidentified, current_text):
                if state is None:
                    return state, "Сначала классифицируйте обращение."
                result, started, classified_text = state
                if text_id(current_text) != classified_text:
                    return None, "Текст изменился. Классифицируйте обращение заново."
                try:
                    event = make_triage_feedback_event(
                        result, outcome, intents or [], reviewer_id=reviewer_id,
                        deidentified_text=deidentified.strip() if deidentified and deidentified.strip() else None,
                        review_seconds=time.monotonic() - started,
                    )
                    append_feedback(feedback_path, event)
                except (ValueError, OSError) as exc:
                    return state, str(exc)
                return None, "Решение записано."

            review_outputs = [output, review_state, suggestions, decision, labels, safe_text, message]
            submit.click(classify_for_review, inputs=text, outputs=review_outputs, api_name="classify")
            text.submit(classify_for_review, inputs=text, outputs=review_outputs, api_visibility="private")
            text.input(lambda: (None, {}, "", None, [], "", ""), outputs=[review_state, output, suggestions,
                       decision, labels, safe_text, message], api_visibility="private")
            save.click(save_review, inputs=[review_state, decision, labels, reviewer, safe_text, text],
                       outputs=[review_state, message], api_visibility="private", concurrency_limit=1)
        with gr.Accordion("Входной фильтр", open=False):
            gr.Markdown("Проверка до выбора интента. Форма показывает решение фильтра в режиме симуляции.")
            intake_text = gr.Textbox(lines=3, max_length=MAX_TEXT_CHARS, label="Новое сообщение",
                                     placeholder="Напишите сообщение на английском")
            gr.Examples(examples=[["Where is my refund?"], ["???"], [
                "Congratulations! You've won a cash prize. Claim now at https://example.com/win"
            ]], inputs=intake_text)
            previous_agent_message = gr.Textbox(label="Предыдущая реплика оператора", max_length=MAX_TEXT_CHARS)
            open_ticket = gr.Checkbox(label="Обращение уже открыто")
            clarified = gr.Checkbox(label="Уточнение уже запрошено")
            intake_submit = gr.Button("Проверить сообщение")
            intake_output = gr.JSON(label="Результат входной проверки")

            def preview_intake(text, existing, attempted, previous=None):
                filter_ = load_intake_filter()
                result = filter_.decide(
                    text, open_ticket=existing, clarification_attempted=attempted, previous_agent_message=previous,
                )
                return {
                    "action": result.action,
                    "reason": result.reason,
                    "score": result.score,
                    "clarification_prompt": CLARIFICATION_PROMPT if result.action == CLARIFY else None,
                    "routing": run(text) if result.action == FORWARD else None,
                }

            intake_submit.click(preview_intake, inputs=[intake_text, open_ticket, clarified, previous_agent_message],
                                outputs=intake_output, api_name="preview_intake")
    return demo


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classify support text with the original Bitext taxonomy")
    parser.add_argument("--models", default=str(router.models_dir()))
    parser.add_argument("--batch", help="CSV input with a text or utterance column")
    parser.add_argument("--out", help="CSV output for --batch")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--feedback", type=Path, help="enable local triage mode and save review events to this JSONL file")
    parser.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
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
    import gradio as gr

    demo = build_ui(model, metadata, args.feedback)
    demo.launch(
        server_name=args.host, server_port=args.port, share=args.share, theme=gr.themes.Soft(), show_error=False,
        prevent_thread_lock=args.share,
    )
    if args.share:
        if not demo.share_url:
            demo.close()
            parser.exit(1, "Gradio did not create a public share link. See the connection error above.\n")
        demo.block_thread()


if __name__ == "__main__":
    main()
