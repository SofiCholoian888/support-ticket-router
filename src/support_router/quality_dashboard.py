"""Interactive comparisons of the evaluation reports shipped with the demo."""

import json
from html import escape
from pathlib import Path

ROUTING_DATASETS = {
    "ecommerce": ("Ecommerce", "Known-intent cases from the external ecommerce benchmark."),
    "clinc": ("CLINC150", "Only payment_issue, place_order and track_order are represented."),
    "abcd": ("ABCD", "Only the six intents mapped to Bitext are scored."),
    "authored": ("Authored scenarios", "Custom retail support scenarios."),
    "neurocheckout": ("NeuroCheckout", "Known-intent cases from synthetic retail conversations."),
    "bitext": ("Bitext test", "Held-out examples from the Bitext corpus."),
}
INTAKE_DATASETS = {
    "sms": "SMS Spam Collection",
    "youtube": "YouTube Spam Collection",
    "support_scenarios": "Authored support scenarios",
    "abcd": "ABCD",
    "banking77": "BANKING77",
}
ROUTING_METRICS = {
    "exact": ("Top-1 accuracy", "Cases where the first suggested intent matches the label."),
    "top3": ("Top-3 accuracy", "Cases where any of the first three suggested intents matches the label."),
    "macro_f1": ("Macro-F1", "Mean F1 across the represented intents, giving every intent the same weight."),
}
INTAKE_GROUPS = {
    "SPAM": "Spam messages",
    "SUPPORT": "Legitimate messages",
    "INSUFFICIENT_CONTEXT": "Messages needing context",
}
INTAKE_ACTIONS = {"FORWARD": "Forward", "CLARIFY": "Ask for clarification", "QUARANTINE": "Recommend quarantine"}


def routing_comparison(report, dataset, metric):
    """Return the rate, numerator if applicable, and sample size for both models."""
    rows = report["test"][dataset]
    return [
        (
            label,
            100 * (result[metric] if metric == "macro_f1" else result[metric] / result["n"]),
            None if metric == "macro_f1" else result[metric],
            result["n"],
        )
        for label, result in (("MiniLM", rows["previous"]), ("MiniLM + BGE", rows["candidate"]))
    ]


def intake_comparison(report, dataset, group, action):
    """Compare actions within the selected ground-truth group."""
    current = report["candidates"][report["serving_candidate"]]["datasets"][dataset]["actions"]
    result = []
    for label, version in (("Previous filter", report["legacy_decisions"][dataset]), ("Current filter", current)):
        counts = version[group]
        total = sum(counts.values())
        result.append((label, 100 * counts[action] / total if total else None, counts[action], total))
    return result


def _summary(rows):
    def describe(label, rate, correct, total):
        if rate is None:
            return f"**{label}** · No messages in this group"
        count = f"{correct:,} of {total:,}" if correct is not None else f"{total:,} scored cases"
        return f"**{label}** · {rate:.1f}% ({count})"

    descriptions = [describe(*row) for row in rows]
    old_rate, new_rate = (row[1] for row in rows)
    if old_rate is not None and new_rate is not None:
        delta = new_rate - old_rate
        descriptions.append(f"**Change** · {delta:+.1f} percentage points")
    return "  \n".join(descriptions)


def _comparison_chart(rows):
    bars = []
    for (label, rate, _, _), color in zip(rows, ("#64748b", "#087b68"), strict=True):
        if rate is None:
            continue
        label = escape(label)
        bars.append(
            f'<div style="margin-bottom:.8rem"><div style="margin-bottom:.25rem">{label}</div>'
            f'<div role="img" aria-label="{label}: {rate:.1f} percent" '
            f'style="background:var(--border-color-primary,#e5e7eb);border-radius:6px">'
            f'<div style="width:{rate:.3f}%;height:18px;border-radius:6px;background:{color}"></div></div></div>'
        )
    if not bars:
        return ""
    ticks = "".join(f"<span>{tick}%</span>" for tick in range(0, 101, 25))
    return (
        '<div style="padding:.6rem 0">' + "".join(bars)
        + f'<div style="display:flex;justify-content:space-between">{ticks}</div></div>'
    )


def _intent_breakdown(report, dataset):
    previous, current = (report["test"][dataset][key]["per_intent"] for key in ("previous", "candidate"))
    ranked = sorted(current, key=lambda name: (-current[name]["n"], name))
    return [
        [name, current[name]["n"], previous[name]["exact"], current[name]["exact"]]
        for name in ranked
    ]


def build_quality_dashboard(gr, reports: Path):
    """Add dashboard controls inside the app's dashboard route."""
    routing_file = reports / "retail_refinement.json"
    intake_file = reports / "intake_filter_comparison.json"
    gr.Markdown("# Quality dashboard\nCompare the saved benchmark results for the intent model and intake filter.")
    if not routing_file.is_file() or not intake_file.is_file():
        gr.Markdown("Benchmark reports are unavailable. Run the demo from a full repository checkout.")
        return
    routing = json.loads(routing_file.read_text(encoding="utf-8"))
    intake = json.loads(intake_file.read_text(encoding="utf-8"))

    with gr.Tabs():
        with gr.Tab("Intent routing"):
            with gr.Row():
                dataset = gr.Dropdown(
                    [(v[0], k) for k, v in ROUTING_DATASETS.items()], value="ecommerce", label="Routing dataset",
                    allow_custom_value=False, filterable=False,
                )
                metric = gr.Radio([(v[0], k) for k, v in ROUTING_METRICS.items()], value="exact", label="Routing metric")
            initial = routing_comparison(routing, "ecommerce", "exact")
            routing_summary = gr.Markdown(_summary(initial))
            routing_plot = gr.HTML(_comparison_chart(initial))
            routing_context = gr.Markdown(ROUTING_DATASETS["ecommerce"][1] + " " + ROUTING_METRICS["exact"][1])
            with gr.Accordion("Top-1 breakdown by intent", open=False):
                breakdown = gr.Dataframe(
                    value=_intent_breakdown(routing, "ecommerce"),
                    headers=["Intent", "Scored cases", "MiniLM correct", "MiniLM + BGE correct"],
                    datatype=["str", "number", "number", "number"], interactive=False,
                )

        with gr.Tab("Intake filter"):
            with gr.Row():
                source = gr.Dropdown(
                    [(v, k) for k, v in INTAKE_DATASETS.items()], value="sms", label="Intake dataset",
                    allow_custom_value=False, filterable=False,
                )
                group = gr.Dropdown(
                    [(v, k) for k, v in INTAKE_GROUPS.items()], value="SPAM", label="Message group",
                    allow_custom_value=False, filterable=False,
                )
                action = gr.Radio([(v, k) for k, v in INTAKE_ACTIONS.items()], value="QUARANTINE", label="Filter action")
            initial = intake_comparison(intake, "sms", "SPAM", "QUARANTINE")
            intake_summary = gr.Markdown(_summary(initial))
            intake_plot = gr.HTML(_comparison_chart(initial))
            gr.Markdown("Filter action rates use the selected message group as the denominator.")

    def update_routing(dataset_key, metric_key):
        rows = routing_comparison(routing, dataset_key, metric_key)
        description = ROUTING_DATASETS[dataset_key][1] + " " + ROUTING_METRICS[metric_key][1]
        return _summary(rows), _comparison_chart(rows), description, _intent_breakdown(routing, dataset_key)

    def update_intake(dataset_key, group_key, action_key):
        rows = intake_comparison(intake, dataset_key, group_key, action_key)
        return _summary(rows), _comparison_chart(rows)

    gr.on(
        [dataset.input, metric.input], update_routing, [dataset, metric],
        [routing_summary, routing_plot, routing_context, breakdown], api_visibility="private",
    )
    gr.on(
        [source.input, group.input, action.input], update_intake, [source, group, action],
        [intake_summary, intake_plot], api_visibility="private",
    )
    gr.Markdown("[Intent evaluation](https://github.com/SofiCholoian888/support-ticket-router/blob/codex/router-review-fixes/docs/retail_refinement.md) · "
                "[Intake evaluation](https://github.com/SofiCholoian888/support-ticket-router/blob/codex/router-review-fixes/docs/intake_filter.md)")
