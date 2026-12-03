"""Extract ticket text and conservative Bitext mappings from pinned public data."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from support_router.text import preprocess
from support_router.utils import sha256_file

ABCD_SHA = "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"
WHILE_SHA = "f9db334f019b73763ea861ca45790797712fb9da9185fff18bf1934632f23068"
RULES = {
    "refund_initiate": ("get_refund", r"\brefund\b", r"\b(?:want|need|request|would like|how (?:to|do i)|can i|please)\b"),
    "refund_status": ("track_refund", r"\brefund\b", r"\b(?:status|state|where|when|check|yet|still|waiting|follow up|update)\b"),
    "refund_update": ("track_refund", r"\brefund\b", r"\b(?:status|state|where|when|check|yet|still|waiting|follow up|update)\b"),
    "missing": ("track_order", r"\b(?:shipment|shipping|package|order|parcel)\b", r"\b(?:track|where|status|late|received|recieved|arrived|delivered|taking so long)\b"),
    "credit_card": ("payment_issue", r"\b(?:card|payment|pay)\b", r"\b(?:fail\w*|reject\w*|declin\w*|invalid|(?:not|n't) working|(?:not|n't) work|trouble|error|problem)\b"),
    "mistimed_billing_never_bought": ("payment_issue", r"\b(?:charged|debit|billed)\b", r"\b(?:never|not|n't|unauthori[sz]ed)\b"),
    "mistimed_billing_already_returned": ("track_refund", r"\b(?:return\w*|refund)\b", r"\b(?:still|yet|refund|reversed|charge\w*|credit)\b"),
    "recover_password": ("recover_password", r"\bpassword\b", r"\b(?:forgot\w*|reset|recover|remember|lost)\b"),
    "manage_change_name": ("edit_account", r"\bname\b", r"\b(?:change|wrong|incorrect|edit|update|fix|correct|spelled)\b"),
    "manage_change_phone": ("edit_account", r"\b(?:phone|number)\b", r"\b(?:change|wrong|incorrect|edit|update|fix|correct|off by)\b"),
    "promo_code_invalid": ("OOD", r"\b(?:promo|promotional|discount|coupon)\b", r"\b(?:code|invalid)\b"),
    "promo_code_out_of_date": ("OOD", r"\b(?:promo|promotional|discount|coupon)\b", r"\b(?:code|expired)\b"),
    "out_of_stock_general": ("OOD", r"\b(?:out of stock|unavailable|restock\w*)\b", r"."),
    "out_of_stock_one_item": ("OOD", r"\b(?:out of stock|unavailable|restock\w*)\b", r"."),
    "recover_username": ("OOD", r"\busername\b", r"\b(?:forgot\w*|remember|lost)\b"),
    "reset_2fa": ("OOD", r"\b(?:2fa|2.factor|two.factor|authenticator)\b", r"."),
    "search_results": ("OOD", r"\b(?:search\w*|lookup|look up)\b", r"\b(?:results?|nothing|zero|blank|broken|show\w*|work\w*)\b"),
}
AMBIGUOUS = re.compile(
    r"(?:(?:hi|hello|hey|good (?:morning|afternoon|evening))[!,. ]+)?"
    r"(?:i (?:have|had) (?:a |some )?(?:question|questions|issue|issues|problem|problems)"
    r"(?: (?:about|with|on) (?:my |an? |the )?(?:account|order|purchase|payment|refund))?"
    r"|(?:can|could) you help(?: me)?|i need (?:some )?help)[?!. ]*"
)
WHILE_TURNS = {
    "payment_issue": [(121, 0), (582, 0), (661, 0), (1023, 0), (1316, 0), (1728, 2),
                      (1781, 0), (3346, 0), (3348, 0), (3377, 0), (3859, 0), (6699, 0)],
    "get_refund": [(439, 0), (441, 0), (939, 0), (1220, 0), (1387, 0), (2698, 2),
                   (4135, 10), (4356, 6), (5372, 0), (6375, 0), (19037, 0)],
    "track_refund": [(1901, 0), (4242, 2), (6221, 0), (8680, 0), (9797, 0), (11713, 0), (12308, 0)],
    "check_payment_methods": [(4827, 10), (5094, 10), (10926, 6), (11334, 10), (11678, 4),
                              (11692, 10), (11977, 6), (13721, 6), (14826, 6), (15976, 4)],
    "track_order": [(3851, 0), (8395, 4), (9650, 0), (9850, 0), (10121, 0), (10481, 0),
                    (10826, 0), (11197, 0), (12176, 0), (12441, 4)],
    "delivery_period": [(825, 8), (9950, 12), (10190, 2), (10677, 4), (10876, 6),
                        (11664, 4), (12028, 10), (12453, 8), (13288, 2)],
}
COLUMNS = ["case_id", "intent", "text", "source", "group_id", "original_label"]


def opening(dialog):
    text = next(turn["text"] for turn in dialog["delexed"] if turn["speaker"] == "customer")
    personal, order = (dialog["scenario"][name] for name in ("personal", "order"))
    specific_values = [personal.get(key) for key in ("customer_name", "email", "phone", "username")]
    name = personal.get("customer_name", "")
    if name:
        specific_values.extend(name.split())
    specific_values.extend(order.get(key) for key in ("full_address", "street_address", "order_id", "zip_code"))
    for value in sorted((v for v in specific_values if v and len(v) > 2), key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(value)}(?!\w)", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b\d[\d(). -]{6,}\d\b", " ", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def abcd_rows(dialogs, split, occupied):
    counts = Counter()
    for dialog in dialogs:
        subflow = dialog["scenario"]["subflow"]
        if subflow not in RULES:
            continue
        text = opening(dialog)
        norm = preprocess(text)
        intent, *evidence = RULES[subflow]
        if AMBIGUOUS.fullmatch(norm):
            if split == "train" or counts["AMBIGUOUS"] >= 40:
                continue
            intent = "AMBIGUOUS"
        elif not all(re.search(pattern, norm) for pattern in evidence):
            continue
        elif intent == "track_refund" and re.search(r"\b(?:add|cancel)\b", norm):
            continue
        elif intent == "get_refund" and re.search(r"\b(?:status|when|cancel)\b", norm):
            continue
        if intent != "AMBIGUOUS" and len(norm.split()) < 4:
            continue
        if norm in occupied:
            continue
        occupied.add(norm)
        counts[intent] += 1
        identifier = f"abcd-{dialog['convo_id']}"
        yield identifier, intent, text, "abcd", identifier, subflow


def while_rows(path, occupied):
    chosen = {row: (turn, intent) for intent, refs in WHILE_TURNS.items() for row, turn in refs}
    for line, raw in enumerate(path.open(encoding="utf-8")):
        if line not in chosen:
            continue
        turn_no, intent = chosen[line]
        item = json.loads(raw)
        turn = next(turn for turn in item["messages"] if turn["seq"] == turn_no)
        if turn["role"] != "user":
            raise ValueError(f"Expected user turn on line {line}")
        text = " ".join(turn["content"].split())
        norm = preprocess(text)
        if norm in occupied:
            raise ValueError(f"Duplicate selected While AI text on line {line}")
        occupied.add(norm)
        group_id = f"while-{item['conv_id']}"
        yield f"{group_id}-{turn_no}", intent, text, "while-ai", group_id, item["target"]["core_type"]


def prepare(abcd, payments, processed, domain, output):
    for path, digest in ((abcd, ABCD_SHA), (payments, WHILE_SHA)):
        if sha256_file(path) != digest:
            raise ValueError(f"Unexpected source SHA-256 for {path.name}")
    if not all((processed / f"{role}.csv").is_file() for role in ("train", "calibration", "val", "test")):
        raise ValueError("Build the four Bitext CSV splits before extracting external data")
    occupied = {
        preprocess(text)
        for directory, pattern, sep in ((processed, "*.csv", ","), (domain, "*.tsv", "\t"))
        for path in directory.glob(pattern)
        for text in pd.read_csv(path, sep=sep, usecols=["text"], keep_default_na=False).text
    }
    with gzip.open(abcd, "rt", encoding="utf-8") as stream:
        dialogs = json.load(stream)
    output.mkdir(parents=True, exist_ok=True)
    # Reserve held-out surface forms before admitting any training rows.
    for role in ("test", "dev", "train"):
        rows = list(abcd_rows(dialogs[role], role, occupied))
        if role == "train":
            rows = [row for row in rows if row[1] != "OOD"] + list(while_rows(payments, occupied))
        frame = pd.DataFrame(rows, columns=COLUMNS)
        if not frame.case_id.is_unique or not frame.group_id.is_unique:
            raise ValueError(f"Duplicate case or dialogue in {role}")
        if role == "dev":
            calibration_rows = []
            for label, group in frame.groupby("intent"):
                if label in {"OOD", "AMBIGUOUS"}:
                    continue
                ordered = sorted(group.index, key=lambda i: hashlib.sha256(frame.at[i, "case_id"].encode()).digest())
                calibration_rows.extend(ordered[:len(ordered) // 2])
            frame.loc[calibration_rows].sort_index().to_csv(
                output / "calibration.tsv", sep="\t", index=False, lineterminator="\n",
            )
            frame = frame.drop(calibration_rows)
        frame.to_csv(output / f"{role}.tsv", sep="\t", index=False, lineterminator="\n")
        print(role, len(frame), frame.intent.value_counts().to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--abcd", type=Path, required=True)
    parser.add_argument("--while-ai", type=Path, required=True)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/intent_v1"))
    parser.add_argument("--domain", type=Path, default=Path("data/domain_intent"))
    parser.add_argument("--output", type=Path, default=Path("data/external_support"))
    args = parser.parse_args()
    prepare(args.abcd, args.while_ai, args.processed, args.domain, args.output)


if __name__ == "__main__":
    main()
