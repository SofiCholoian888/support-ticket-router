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
from support_router.quality_dashboard import build_quality_dashboard  # noqa: E402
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
        FORWARD: "Forward to an agent",
        CLARIFY: "Ask for clarification",
        QUARANTINE: "Recommend quarantine",
    }
    reasons = {
        "empty_input": "Enter a customer message.",
        "needs_context": "The message needs more context before it can be routed.",
        "existing_ticket": "The customer is following up on an open ticket.",
        "reply_to_agent": "This short reply answers the agent’s previous question.",
        "clarification_already_sent": "The customer has already received a clarification request. An agent should review the reply.",
        "link_only": "An agent should review the standalone link.",
        "reported_promotion": "The customer is reporting an unwanted promotion.",
        "below_spam_threshold": "The spam score is below the quarantine threshold.",
        "high_spam_score": "The spam score reached the quarantine threshold.",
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
            summary.append(f"Spam score **{result['score']:.3f}** · threshold **{intake_filter.threshold:.3f}**")
        if action == CLARIFY:
            summary.append(f"**Question for the customer**\n\n> {CLARIFICATION_PROMPT}")
        rows = []
        continuation = result["reason"] == "reply_to_agent"
        if continuation:
            summary.append("Continue the conversation on its existing route.")
        elif routing.get("status") in {"OOD", "INVALID_INPUT", "MODEL_ERROR"}:
            summary.append("No reliable intent suggestion is available. An agent should review this message.")
        elif classification.get("intents"):
            summary.append("**Multiple requests detected.** Review each proposed route.")
            rows = [[item["intent"], item["category"], round(item["confidence"], 3)]
                    for item in classification["intents"]]
        elif classification.get("intent"):
            ranked = classification["intent"]["top_k"][:3]
            rows = [[item["label"], category_for_intent(item["label"]), round(item["confidence"], 3)]
                    for item in ranked]
            summary.append("**Top three suggested intents**")
        if rows:
            table = ["| Intent | Category | Model score |", "| --- | --- | ---: |"]
            table.extend(f"| {intent} | {category} | {score:.3f} |" for intent, category, score in rows)
            summary.append("\n".join(table))
        if routing.get("status") == "AMBIGUOUS":
            summary.append("This message needs manual review.")
        if routing.get("risk_flags"):
            summary.append("Review flags: " + ", ".join(routing["risk_flags"]))
        inputs = (text, existing, attempted, previous)
        state = (inputs, routing, time.monotonic()) if routing and not continuation else None
        return ("\n\n".join(summary), result, state,
                gr.Group(visible=bool(state)), None, [], "", "")

    def save_review(state, outcome, labels, reviewer_id, deidentified, text, existing, attempted, previous):
        if not state or state[0] != (text, existing, attempted, previous):
            return None, "Assess the current message and its context before confirming."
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
        prefix = "Decision saved" if feedback_path is not None else "Demo decision confirmed"
        return None, f"{prefix}: **{selected}**."

    outcomes = [("Single intent", ROUTED), ("Multiple intents", MULTIPLE),
                ("Outside the taxonomy", OUT_OF_SCOPE), ("Needs clarification", NEEDS_CLARIFICATION)]
    with gr.Blocks(title="Support ticket router", analytics_enabled=False) as demo:
        gr.Markdown("# Support ticket router\nAssess an English-language message from an online shopper. "
                    "Review the suggested intents and confirm the route.")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                text = gr.Textbox(lines=4, max_length=MAX_TEXT_CHARS, label="Customer message",
                                  value="Where is my refund?")
                with gr.Accordion("Conversation context", open=False):
                    previous = gr.Textbox(label="Previous agent message", max_length=MAX_TEXT_CHARS)
                    existing = gr.Checkbox(label="Ticket already open")
                    attempted = gr.Checkbox(label="Clarification already requested")
                inputs = [text, existing, attempted, previous]
                submit = gr.Button("Assess ticket", variant="primary")
                examples = [
                    ["Where is my refund?", False, False, ""],
                    ["Reset my password and check my refund", False, False, ""],
                    ["Congratulations! You've won a cash prize. Claim now at https://example.com/win", False, False, ""],
                    ["I received a scam text asking me to claim a prize at https://example.com", False, False, ""],
                    ["123456", False, False, ""],
                    ["123456", False, False, "Could you give me your order number?"],
                ]
                gr.Examples(examples=examples, inputs=inputs, label="Try an example",
                            example_labels=["Refund status", "Two requests", "Spam offer", "Report a spam message",
                                            "Number without context", "Reply to an agent"])
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("## Assessment")
                summary = gr.Markdown("Enter a message or choose an example, then select **Assess ticket**.")
                review_state = gr.State()
                with gr.Group(visible=False) as review:
                    gr.Markdown("### Agent decision")
                    decision = gr.Radio(choices=outcomes, label="Review outcome")
                    labels = gr.Dropdown(choices=list(INTENTS), multiselect=True, label="Confirmed intents")
                    reviewer = gr.Textbox(label="Agent ID", value="" if feedback_path else "demo",
                                          visible=feedback_path is not None)
                    safe_text = gr.Textbox(label="De-identified training example (optional)",
                                           max_length=MAX_TEXT_CHARS, visible=feedback_path is not None)
                    save = gr.Button("Confirm decision")
                    message = gr.Markdown()
        with gr.Accordion("Technical details", open=False):
            gr.JSON(value={"model_id": model.model_id, "filter_id": intake_filter.model_id,
                           "taxonomy_version": metadata.get("taxonomy_version")}, label="Versions")
            details = gr.JSON(label="Router response")
        outputs = [summary, details, review_state, review, decision, labels, safe_text, message]
        submit.click(assess, inputs, outputs, api_name="assess")
        text.submit(assess, inputs, outputs, api_visibility="private")
        gr.on(triggers=[component.change for component in inputs], fn=lambda: (
            "Select **Assess ticket** to view the assessment.",
            None, None, gr.Group(visible=False), None, [], "", "",
        ), outputs=outputs, queue=False, api_visibility="private")
        save.click(save_review, [review_state, decision, labels, reviewer, safe_text, *inputs],
                   [review_state, message], api_visibility="private", concurrency_limit=1)
        gr.api(run, api_name="classify")
        gr.api(preview_intake, api_name="preview_intake")
    with demo.route("Quality dashboard", "/dashboard"):
        build_quality_dashboard(gr, ROOT / "reports")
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
        prevent_thread_lock=args.share, css="footer { display: none !important; }",
    )
    if args.share:
        if not demo.share_url:
            print("GRADIO_SHARE_UNAVAILABLE", flush=True)
        demo.block_thread()


if __name__ == "__main__":
    main()
