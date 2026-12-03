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
from support_router.intake_filter import CLARIFICATION_PROMPT, CLARIFY, FORWARD, QUARANTINE, load_intake_filter  # noqa: E402
from support_router.taxonomy import INTENTS, category_for_intent  # noqa: E402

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


INTENT_NAMES = {
    "create_account": "Создать аккаунт", "delete_account": "Удалить аккаунт", "edit_account": "Изменить профиль",
    "recover_password": "Восстановить пароль", "registration_problems": "Проблема с регистрацией",
    "switch_account": "Сменить аккаунт", "check_cancellation_fee": "Узнать комиссию за отмену",
    "contact_customer_service": "Связаться с поддержкой", "contact_human_agent": "Позвать оператора",
    "delivery_options": "Узнать способы доставки", "delivery_period": "Узнать сроки доставки",
    "complaint": "Подать жалобу", "review": "Оставить отзыв", "check_invoices": "Проверить счета",
    "get_invoice": "Получить счёт", "newsletter_subscription": "Управлять подпиской на рассылку",
    "cancel_order": "Отменить заказ", "change_order": "Изменить заказ", "place_order": "Оформить заказ",
    "track_order": "Отследить заказ", "check_payment_methods": "Узнать способы оплаты",
    "payment_issue": "Решить проблему с оплатой", "check_refund_policy": "Узнать условия возврата денег",
    "get_refund": "Запросить возврат денег", "track_refund": "Проверить статус возврата денег",
    "change_shipping_address": "Изменить адрес доставки", "set_up_shipping_address": "Указать адрес доставки",
}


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

    intake_filter = load_intake_filter()
    actions = {
        FORWARD: "Передать оператору",
        CLARIFY: "Запросить уточнение",
        QUARANTINE: "Предложен карантин",
    }
    reasons = {
        "empty_input": "Введите сообщение клиента.",
        "needs_context": "По сообщению пока нельзя определить, с чем нужна помощь.",
        "existing_ticket": "Сообщение продолжает открытое обращение.",
        "reply_to_agent": "Короткое сообщение отвечает на предыдущий вопрос оператора.",
        "clarification_already_sent": "Уточнение уже запрашивали. Следующую реплику проверяет оператор.",
        "link_only": "Отдельную ссылку проверяет оператор.",
        "reported_promotion": "Клиент сообщает о полученной рассылке.",
        "below_spam_threshold": "Балл спама ниже порога карантина.",
        "high_spam_score": "Балл спама достиг порога карантина.",
    }

    def run(text: str) -> dict:
        return router.classify_text_multi(text, model)

    def preview_intake(text: str, existing: bool, attempted: bool, previous: str = "") -> dict:
        result = intake_filter.decide(
            text, open_ticket=existing, clarification_attempted=attempted, previous_agent_message=previous,
        )
        return {
            "action": result.action, "reason": result.reason, "score": result.score,
            "clarification_prompt": CLARIFICATION_PROMPT if result.action == CLARIFY else None,
            "routing": run(text) if result.action == FORWARD else None,
        }

    def assess(text, existing, attempted, previous):
        result = preview_intake(text, existing, attempted, previous)
        routing = result["routing"] or {}
        classification = routing.get("classification") or {}
        action = result["action"]
        summary = [f"### {actions[action]}", reasons[result["reason"]]]
        if result["score"] is not None:
            summary.append(f"Балл спама **{result['score']:.3f}** · порог **{intake_filter.threshold:.3f}**")
        if action == CLARIFY:
            summary.append(f"**Вопрос клиенту**\n\n> {CLARIFICATION_PROMPT}")
        rows = []
        continuation = result["reason"] == "reply_to_agent"
        if continuation:
            summary.append("Продолжите диалог по уже выбранному маршруту.")
        elif classification.get("intents"):
            summary.append("**В сообщении несколько просьб.** Проверьте каждый предложенный маршрут.")
            rows = [[INTENT_NAMES[item["intent"]], item["category"], round(item["confidence"], 3)]
                    for item in classification["intents"]]
        elif classification.get("intent"):
            ranked = classification["intent"]["top_k"][:3]
            rows = [[INTENT_NAMES[item["label"]], category_for_intent(item["label"]), round(item["confidence"], 3)]
                    for item in ranked]
            summary.append("**Три подсказки для оператора**")
        if routing.get("status") in {"OOD", "AMBIGUOUS", "INVALID_INPUT", "MODEL_ERROR"}:
            summary.append("Для этой реплики требуется ручной разбор.")
        if routing.get("risk_flags"):
            summary.append("Сигналы для проверки: " + ", ".join(routing["risk_flags"]))
        inputs = (text, existing, attempted, previous)
        state = (inputs, routing, time.monotonic()) if routing and not continuation else None
        return ("\n\n".join(summary), gr.Dataframe(value=rows, visible=bool(rows)), result, state,
                gr.Group(visible=bool(state)), None, [], "", "")

    def save_review(state, outcome, labels, reviewer_id, deidentified, text, existing, attempted, previous):
        if not state or state[0] != (text, existing, attempted, previous):
            return None, "Сначала проверьте текущее сообщение и контекст."
        _, routing, started = state
        try:
            event = make_triage_feedback_event(
                routing, outcome, labels or [], reviewer_id=reviewer_id,
                deidentified_text=(deidentified or "").strip() or None,
                review_seconds=time.monotonic() - started,
            )
            if feedback_path is not None:
                append_feedback(feedback_path, event)
        except (ValueError, OSError) as exc:
            return state, str(exc)
        selected = ", ".join(event["reviewed_intents"]) or dict((code, title) for title, code in outcomes)[outcome]
        prefix = "Решение записано" if feedback_path is not None else "Демонстрационное решение принято"
        return None, f"{prefix}: **{selected}**."

    outcomes = [("Один маршрут", ROUTED), ("Несколько просьб", MULTIPLE),
                ("Вне таксономии", OUT_OF_SCOPE), ("Нужно уточнение", NEEDS_CLARIFICATION)]
    with gr.Blocks(title="Маршрутизация обращений", analytics_enabled=False) as demo:
        gr.Markdown("# Маршрутизация обращений\nПроверка английских сообщений для поддержки интернет-магазина. "
                    "Демо показывает рекомендации фильтра и модели. Оператор подтверждает маршрут.")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                text = gr.Textbox(lines=4, max_length=MAX_TEXT_CHARS, label="Сообщение клиента",
                                  value="Where is my refund?")
                with gr.Accordion("Контекст диалога", open=False):
                    previous = gr.Textbox(label="Предыдущая реплика оператора", max_length=MAX_TEXT_CHARS)
                    existing = gr.Checkbox(label="Обращение уже открыто")
                    attempted = gr.Checkbox(label="Уточнение уже запрашивали")
                inputs = [text, existing, attempted, previous]
                submit = gr.Button("Проверить обращение", variant="primary")
                examples = [
                    ["Where is my refund?", False, False, ""],
                    ["Reset my password and check my refund", False, False, ""],
                    ["Congratulations! You've won a cash prize. Claim now at https://example.com/win", False, False, ""],
                    ["I received a scam text asking me to claim a prize at https://example.com", False, False, ""],
                    ["123456", False, False, ""],
                    ["123456", False, False, "Could you give me your order number?"],
                ]
                gr.Examples(examples=examples, inputs=inputs, label="Примеры для проверки",
                            example_labels=["Возврат", "Две просьбы", "Рассылка", "Жалоба на рассылку",
                                            "Номер без контекста", "Ответ оператору"])
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("## Результат проверки")
                summary = gr.Markdown("Введите сообщение или выберите пример и нажмите **Проверить обращение**.")
                ranking = gr.Dataframe(headers=["Интент", "Категория", "Балл модели"],
                                       datatype=["str", "str", "number"], interactive=False, visible=False)
                review_state = gr.State()
                with gr.Group(visible=False) as review:
                    gr.Markdown("### Решение оператора")
                    decision = gr.Radio(choices=outcomes, label="Исход проверки")
                    labels = gr.Dropdown(choices=[(INTENT_NAMES[label], label) for label in INTENTS], multiselect=True, label="Подтверждённые интенты")
                    reviewer = gr.Textbox(label="Идентификатор оператора", value="" if feedback_path else "demo",
                                          visible=feedback_path is not None)
                    safe_text = gr.Textbox(label="Обезличенный текст для обучения (необязательно)",
                                           max_length=MAX_TEXT_CHARS, visible=feedback_path is not None)
                    save = gr.Button("Подтвердить решение")
                    message = gr.Markdown()
        with gr.Accordion("Технические данные", open=False):
            gr.JSON(value={"model_id": model.model_id, "filter_id": intake_filter.model_id,
                           "taxonomy_version": metadata.get("taxonomy_version")}, label="Версии")
            details = gr.JSON(label="Ответ обработчика")
        outputs = [summary, ranking, details, review_state, review, decision, labels, safe_text, message]
        submit.click(assess, inputs, outputs, api_name="assess")
        text.submit(assess, inputs, outputs, api_visibility="private")
        gr.on(triggers=[component.change for component in inputs], fn=lambda: (
            "Нажмите **Проверить обращение**, чтобы получить результат.", gr.Dataframe(visible=False),
            None, None, gr.Group(visible=False), None, [], "", "",
        ), outputs=outputs, queue=False, api_visibility="private")
        save.click(save_review, [review_state, decision, labels, reviewer, safe_text, *inputs],
                   [review_state, message], api_visibility="private", concurrency_limit=1)
        gr.api(run, api_name="classify")
        gr.api(preview_intake, api_name="preview_intake")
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
            print("GRADIO_SHARE_UNAVAILABLE", flush=True)
        demo.block_thread()


if __name__ == "__main__":
    main()
