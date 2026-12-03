"""Validation-only diagnostics for author-written OOD, multi-intent, and risk probes."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .evaluate_calibration import load_splits
else:
    from evaluate_calibration import load_splits

from support_router.classification import classify_text, classify_text_multi
from support_router.independent_cases import (
    id_frame,
    multi_frame,
    ood_frame,
    risk_frame,
)
from support_router.models import fit_calibrated_bundle
from support_router.paths import project_root
from support_router.robustness_metrics import intent_set_metrics
from support_router.taxonomy import DATASET_HASH
from support_router.train import DEFAULT_MODEL

CALIBRATION = "temperature"


def _counts(rows, field):
    return dict(sorted(Counter(row[field] for row in rows).items()))


def _review_result(text, model):
    result = classify_text(text, model)
    prediction = result.get("classification") or {}
    intent = prediction.get("intent") or {}
    return {
        "status": result["status"],
        "review_required": result["review_required"],
        "intent": intent.get("label", ""),
        "confidence": intent.get("confidence"),
        "similarity": result.get("similarity"),
        "category": (prediction.get("category") or {}).get("label", ""),
        "risk_flags": list(result.get("risk_flags", [])),
        "reason_codes": list(result.get("reason_codes", [])),
    }


def evaluate(frames, hashes, comparison_path: Path):
    model = fit_calibrated_bundle(DEFAULT_MODEL, frames["train"], frames["calibration"], method=CALIBRATION)

    id_rows = []
    for row in id_frame().itertuples():
        result = _review_result(row.text, model)
        id_rows.append({
            **result,
            "difficulty": row.difficulty,
            "expected_category": row.category,
            "category_correct": result["category"] == row.category,
        })
    id_summary = {}
    for difficulty in sorted({row["difficulty"] for row in id_rows}):
        subset = [row for row in id_rows if row["difficulty"] == difficulty]
        id_summary[difficulty] = {
            "n": len(subset),
            "derived_category_accuracy": float(np.mean([r["category_correct"] for r in subset])),
            "status_counts": _counts(subset, "status"),
            "mean_confidence": float(np.mean([r["confidence"] for r in subset])),
            "mean_similarity": float(np.mean([r["similarity"] for r in subset])),
            "review_required": sum(row["review_required"] for row in subset),
        }

    ood_rows = []
    for row in ood_frame().itertuples():
        result = _review_result(row.text, model)
        ood_rows.append({**result, "topic": row.topic})
    ood_summary = {
        "n": len(ood_rows),
        "status_counts": _counts(ood_rows, "status"),
        "review_required": sum(row["review_required"] for row in ood_rows),
        "by_topic": {},
    }
    for topic in sorted({row["topic"] for row in ood_rows}):
        subset = [row for row in ood_rows if row["topic"] == topic]
        ood_summary["by_topic"][topic] = {
            "n": len(subset),
            "status_counts": _counts(subset, "status"),
            "mean_confidence": float(np.mean([r["confidence"] for r in subset])),
            "mean_similarity": float(np.mean([r["similarity"] for r in subset])),
            "ood_status": sum(row["status"] == "OOD" for row in subset),
            "review_required": sum(row["review_required"] for row in subset),
        }

    multi_rows = []
    expected_sets, predicted_sets = [], []
    for row in multi_frame().itertuples():
        result = classify_text_multi(row.text, model)
        classification = result.get("classification") or {}
        predicted = {item["intent"] for item in classification.get("intents", [])}
        if not predicted and classification.get("intent", {}).get("label"):
            predicted = {classification["intent"]["label"]}
        expected = set(row.expected_intents.split())
        expected_sets.append(expected)
        predicted_sets.append(predicted)
        multi_rows.append({
            "expected": sorted(expected),
            "predicted": sorted(predicted),
            "exact": expected == predicted,
            "status": result["status"],
            "review_required": result["review_required"],
        })
    multi_summary = intent_set_metrics(expected_sets, predicted_sets)
    multi_summary["status_counts"] = _counts(multi_rows, "status")
    multi_summary["review_required"] = sum(row["review_required"] for row in multi_rows)
    multi_summary["cases"] = multi_rows

    risk_rows = []
    for row in risk_frame().itertuples():
        result = _review_result(row.text, model)
        expected = {flag for flag in row.expected_flags.split() if flag}
        predicted = set(result["risk_flags"])
        risk_rows.append({
            "expected": expected,
            "predicted": predicted,
            "exact": expected == predicted,
        })
    risk_summary = {"n": len(risk_rows), "exact_case_flags": sum(r["exact"] for r in risk_rows), "by_flag": {}}
    all_flags = sorted({flag for row in risk_rows for flag in row["expected"] | row["predicted"]})
    for flag in all_flags:
        true_positive = sum(flag in row["expected"] and flag in row["predicted"] for row in risk_rows)
        false_positive = sum(flag not in row["expected"] and flag in row["predicted"] for row in risk_rows)
        false_negative = sum(flag in row["expected"] and flag not in row["predicted"] for row in risk_rows)
        risk_summary["by_flag"][flag] = {
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
            "precision": true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0,
            "recall": true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0,
        }

    comparison = pd.read_csv(comparison_path, keep_default_na=False) if comparison_path.is_file() else pd.DataFrame()
    return {
        "model": DEFAULT_MODEL,
        "calibration": CALIBRATION,
        "dataset_hash": DATASET_HASH,
        "train_rows": len(frames["train"]),
        "calibration_rows": len(frames["calibration"]),
        "validation_rows": len(frames["val"]),
        "train_sha256": hashes["train"],
        "calibration_sha256": hashes["calibration"],
        "validation_sha256": hashes["val"],
        "id": id_summary,
        "ood": ood_summary,
        "multi": multi_summary,
        "risk": risk_summary,
        "comparison": comparison,
        "auto_classified_id": sum(row["status"] == "CLASSIFIED" for row in id_rows),
        "auto_classified_ood": sum(row["status"] == "CLASSIFIED" for row in ood_rows),
    }


def _identity(result):
    return (
        f"Базовая модель: `{result['model']}`, калибровка `{result['calibration']}`. Bitext SHA-256: `{result['dataset_hash']}`. "
        f"Train/calibration/validation: {result['train_rows']}/{result['calibration_rows']}/"
        f"{result['validation_rows']} строк. Хеши split: train `{result['train_sha256']}`, "
        f"calibration `{result['calibration_sha256']}`, validation `{result['validation_sha256']}`. "
        "Скрипт читает train, calibration и validation; `test.csv` не открывается."
    )


def render_ood(result):
    summary = result["ood"]
    lines = [
        "# OOD и неизвестные обращения: intent-модель",
        "",
        _identity(result),
        "",
        "## Происхождение и протокол",
        "",
        ("Это 20 авторских примеров из `src/support_router/independent_cases.py`, разбитых на пять тем. "
        "Набор создан одним автором после просмотра проекта и является post-selection диагностиками, "
        "а не независимым или запечатанным тестом. Истинного intent для этих примеров нет."),
        "",
        ("Модель откалибрована на calibration split. Политика порогов не имеет статуса VALIDATED, "
        "поэтому корректный безопасный результат для валидного текста по умолчанию — ручная проверка."),
        "",
        "## Статусы",
        "",
        "| Тема | n | OOD | MANUAL_REVIEW | Требуют review | Средняя top-label confidence | Средняя train similarity |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for topic, row in summary["by_topic"].items():
        lines.append(
            f"| {topic} | {row['n']} | {row['ood_status']} | "
            f"{row['status_counts'].get('MANUAL_REVIEW', 0)} | {row['review_required']} | "
            f"{row['mean_confidence']:.3f} | {row['mean_similarity']:.3f} |"
        )
    lines.extend([
        "",
        f"Всего: **{summary['n']}**; статусы: "
        + ", ".join(f"`{name}` {count}" for name, count in summary["status_counts"].items())
        + f"; review_required={summary['review_required']}/{summary['n']}. "
        f"Автоматически классифицировано: {result['auto_classified_ood']}/{summary['n']}.",
        "",
        "## Контрольные ID-примеры",
        "",
        ("Встроенный category-only набор также авторский и post-selection. Intent-разметки у него нет; "
        "ниже приведено только качество производной категории, не intent accuracy."),
        "",
        "| Срез | n | Derived category accuracy | MANUAL_REVIEW | Средняя confidence | Средняя train similarity |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for difficulty, row in result["id"].items():
        lines.append(
            f"| {difficulty} | {row['n']} | {row['derived_category_accuracy']:.3f} | "
            f"{row['status_counts'].get('MANUAL_REVIEW', 0)} | {row['mean_confidence']:.3f} | "
            f"{row['mean_similarity']:.3f} |"
        )
    lines.extend([
        "",
        "## Интерпретация и ограничения",
        "",
        ("Для английских off-topic, out-of-scope и app-failure примеров система не доказала отдельное "
        "семантическое распознавание OOD: они получают MANUAL_REVIEW из-за отсутствия валидированных "
        "порогов. Три из четырёх примеров другого языка получили статус OOD через входные сигналы; "
        "остальные также требуют review. Это не оценка чувствительности на реальном потоке."),
        "",
        ("Нельзя подбирать порог по этим 20 примерам. Для OOD-кривой и false-accept rate нужны новые "
        "независимо размеченные данные и заранее замороженная политика."),
        "",
    ])
    return "\n".join(lines)


def render_multi(result):
    summary = result["multi"]
    lines = [
        "# Multi-intent диагностика",
        "",
        _identity(result),
        "",
        ("Источник — 12 авторских примеров с двумя ожидаемыми интентами. Они помечены в коде как "
        "`post_selection_single_author_pending_independent_review`; это регрессионный набор для "
        "эвристического разбиения, а не независимая оценка."),
        "",
        (f"Exact-set match: **{summary['exact']}/{summary['n']} = {summary['exact_match']:.1%}**. "
        f"Micro precision: {summary['intent_micro_precision']:.3f}; "
        f"micro recall: {summary['intent_micro_recall']:.3f}. "
        f"Статусы: {summary['status_counts']}; review_required={summary['review_required']}/{summary['n']}."),
        "",
        "| # | Expected intents | Predicted intents | Exact set | Status |",
        "|---:|---|---|:---:|---|",
    ]
    for index, row in enumerate(summary["cases"], start=1):
        lines.append(
            f"| {index} | {', '.join(row['expected'])} | {', '.join(row['predicted']) or '—'} | "
            f"{'yes' if row['exact'] else 'no'} | `{row['status']}` |"
        )
    lines.extend([
        "",
        "## Ограничения",
        "",
        ("Все примеры требуют ручной проверки. Текущая реализация — эвристическое разбиение по "
        "союзам/разделителям с независимой классификацией частей. На этом небольшом наборе exact-set "
        "качество недостаточно для автоматической отправки результата; полный независимый benchmark "
        "на 27 интентах отсутствует."),
        "",
    ])
    return "\n".join(lines)


def render_risk(result):
    summary = result["risk"]
    lines = [
        "# Risk detection: ручные smoke-примеры",
        "",
        _identity(result),
        "",
        (f"Результат на {summary['n']} вручную составленных probe-примерах: точное совпадение ожидаемого "
        f"набора risk flags у {summary['exact_case_flags']}/{summary['n']}."),
        "",
        "| Flag | TP | FP | FN | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for flag, row in summary["by_flag"].items():
        lines.append(
            f"| `{flag}` | {row['tp']} | {row['fp']} | {row['fn']} | "
            f"{row['precision']:.3f} | {row['recall']:.3f} |"
        )
    lines.extend([
        "",
        ("Набор включает 10 заранее известных положительных формулировок и 6 отрицательных/контекстных "
        "примеров. Они написаны одним автором для проверки конкретных правил. Результат 1.000 на таком "
        "smoke-наборе не является оценкой production precision/recall и не доказывает полноту обнаружения "
        "угроз, мошенничества, юридических рисков или оскорблений. Risk flags — отдельный сигнал review, "
        "не метка Bitext и не самостоятельное решение о блокировке."),
        "",
    ])
    return "\n".join(lines)


def render_cost_sensitive(result):
    id_total = sum(row["n"] for row in result["id"].values())
    ood_total = result["ood"]["n"]
    reviewed = sum(row["review_required"] for row in result["id"].values()) + result["ood"]["review_required"]
    auto = result["auto_classified_id"] + result["auto_classified_ood"]
    return "\n".join([
        "# Cost-sensitive classification: статус",
        "",
        _identity(result),
        "",
        "## Текущее поведение",
        "",
        (f"Для {id_total} author-written ID-контролей и {ood_total} авторских OOD-примеров "
        f"текущая модель не имеет policy со статусом VALIDATED: {reviewed}/{id_total + ood_total} "
        f"ответов требуют ручной проверки, автоматических CLASSIFIED — {auto}. "
        "Это предохранительное поведение; оно не является оптимизированной cost-sensitive политикой."),
        "",
        ("В коде сейчас нет операционной матрицы стоимости для ошибочного интента, уточнения и передачи "
        "человеку. Без согласованных затрат/потерь и независимой проверки порогов выбирать действие "
        "по confidence было бы произвольным."),
        "",
        "## Формализация для следующего этапа",
        "",
        ("Для набора действий `classify(j)`, `clarify`, `human_review` ожидаемый риск должен считаться как "
        "`R(a|x)=sum_i P(i|x) C(i,a) + C_action(a)`. Матрицу затрат и допустимую долю ошибок должны "
        "утвердить владельцы процесса; пороги необходимо выбрать на отдельном development-наборе и "
        "заморозить до независимого locked test."),
        "",
        "## Статус",
        "",
        ("**Не реализовано и не валидировано.** Автоматическую политику и пороги не включать; текущий "
        "MANUAL_REVIEW по умолчанию остаётся обязательным."),
        "",
    ])


def render_cascade(result):
    comparison = result["comparison"]
    names = [
        "linsvc_char_C1",
        "linsvc_wc_C1",
        "semantic_svc_C1",
        "TF-IDF category-first conditional LR",
        "TF-IDF shared-feature two-head LR",
    ]
    rows = []
    for name in names:
        matches = comparison[comparison["model_name"] == name] if not comparison.empty else pd.DataFrame()
        if not matches.empty:
            row = matches.iloc[0]
            rows.append(
                f"| `{name}` | {row['intent_macro_f1']:.6f} | "
                f"{row['model_size']} |"
            )
    lines = [
        "# Cascade и semantic candidates",
        "",
        _identity(result),
        "",
        ("В CI сравнивались отдельные direct, category-first, joint lexical и pinned MiniLM-кандидаты. "
        "В актуальном intent-пути нет составного каскада, который последовательно переключает модели."),
        "",
        "| Кандидат | Validation intent macro-F1 | Model size, байт |",
        "|---|---:|---:|",
        *rows,
        "",
        ("Победившее правило остаётся простым direct char TF-IDF + LinearSVC: combined word/char модель "
        "улучшает macro-F1 лишь внутри заранее заданного tie band; semantic SVC близок по macro-F1, "
        "но использует существенно больший encoder и измеренно медленнее на CI runner. Category-first "
        "и two-head baseline уступают по macro-F1. Результаты относятся только к шаблонному Bitext validation."),
        "",
        ("**Каскад не выбран.** Нет независимо размеченной закрытой выборки, на которой можно доказать "
        "улучшение каскада по error/cost trade-off; авторские OOD и multi-intent cases post-selection. "
        "Нельзя добавлять второй этап только ради сложности."),
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=root / "data/processed/intent_v1")
    parser.add_argument("--output-dir", type=Path, default=root / "reports")
    parser.add_argument("--comparison", type=Path, default=root / "reports/intent_model_comparison.csv")
    args = parser.parse_args(argv)
    frames, hashes = load_splits(args.processed)
    result = evaluate(frames, hashes, args.comparison)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "intent_ood_analysis.md": render_ood(result),
        "multi_intent_analysis.md": render_multi(result),
        "risk_detection.md": render_risk(result),
        "cost_sensitive_classification.md": render_cost_sensitive(result),
        "cascade_evaluation.md": render_cascade(result),
    }
    for name, contents in files.items():
        path = args.output_dir / name
        path.write_text(contents, encoding="utf-8")
        print(f"WROTE {path}")
    print(
        f"SUMMARY ood_review={result['ood']['review_required']}/{result['ood']['n']} "
        f"multi_exact={result['multi']['exact']}/{result['multi']['n']} "
        f"risk_exact={result['risk']['exact_case_flags']}/{result['risk']['n']} "
        "blind test was not read"
    )


if __name__ == "__main__":
    main()

