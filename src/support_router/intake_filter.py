"""Conservative English intake before intent classification."""
from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib

FORWARD = "FORWARD"
CLARIFY = "CLARIFY"
QUARANTINE = "QUARANTINE"
CLARIFICATION_PROMPT = "Please describe what you need help with, for example an order, payment, or account."
MODEL_DIR = Path(__file__).with_name("intake_model")

_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
_NUMBER = re.compile(r"\d+")
_GREETING = re.compile(r"(?:hi|hello|hey|help|please help|hello there|good morning|good afternoon)[\s!.?]*")
_KEYBOARD = re.compile(r"(?:asdf(?:ghj?k?l?)?|qwer(?:tyu?i?o?p?)?|zxcv(?:bnm?)?|hjkl)[\s!?.]*")
_SUPPORT = re.compile(
    r"\b(?:my|our|your|the|this|a)\W+(?:(?:new|last|same|missing|next|current)\W+)?"
    r"(?:order|subscription|account|parcel|package|invoice|receipt|refund|payment|promo code|password|card|delivery)\b"
    r"|\b(?:not|never|didn.t|wasn.t|can.t|cannot|won.t|haven.t|doesn.t|don.t)\b"
    r"|\b(?:stop|report|scam|fraud|unauthori[sz]ed|charged|unsubscribe|complaint|broken|declined|failed|issue)\b"
)
_OFFER = re.compile(
    r"\b(?:claim|win|won|winner|congratulations|earn|jackpot|lottery|prize|cash reward|free entry|"
    r"guaranteed returns?|giveaway|subscribers?|subscribe|check out|watch my|visit my|follow me|discount)\b"
)
_ACTION = re.compile(r"\b(?:click|visit|call|reply|text|join|register|subscribe|follow|enter)\b")
_SELF_PROMOTION = re.compile(
    r"\b(?:(?:subscribe|sub) to (?:my|our) channel|sub for sub|check out (?:my|our) (?:channel|video|music)|"
    r"follow (?:me|us) (?:on|for)|visit (?:my|our) (?:website|channel|profile|page))\b"
)
_REWARD = re.compile(r"[$£€]\s*\d|\b(?:cash|prize|reward|jackpot|giveaway|guaranteed)\b")


def normalize_spam_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _URL.sub(" __url__ ", text)
    text = _EMAIL.sub(" __email__ ", text)
    return " ".join(_NUMBER.sub(" __number__ ", text).split())


@dataclass(frozen=True)
class IntakeDecision:
    action: str
    reason: str
    score: float | None = None


@dataclass(frozen=True)
class IntakeFilter:
    model: object
    threshold: float
    model_id: str

    def decide(self, text: str, *, open_ticket: bool = False,
               clarification_attempted: bool = False) -> IntakeDecision:
        normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        if not normalized:
            return IntakeDecision(CLARIFY, "empty_input")
        if open_ticket:
            return IntakeDecision(FORWARD, "existing_ticket")
        if (
            not any(char.isalnum() for char in normalized)
            or _GREETING.fullmatch(normalized)
            or _KEYBOARD.fullmatch(normalized)
            or re.fullmatch(r"([a-z])\1{3,}[!?.]*", normalized)
        ):
            if clarification_attempted:
                return IntakeDecision(FORWARD, "clarification_already_sent")
            return IntakeDecision(CLARIFY, "needs_context")

        if _SUPPORT.search(normalized):
            return IntakeDecision(FORWARD, "support_context")
        promotional = _OFFER.search(normalized) and (
            _URL.search(normalized) or _ACTION.search(normalized) and _REWARD.search(normalized)
        )
        if not (promotional or _SELF_PROMOTION.search(normalized)):
            return IntakeDecision(FORWARD, "no_strong_spam_signals")

        score = float(self.model.predict_proba([normalize_spam_text(normalized)])[0, 1])
        if score >= self.threshold:
            return IntakeDecision(QUARANTINE, "high_confidence_promotion", score)
        return IntakeDecision(FORWARD, "below_spam_threshold", score)


@lru_cache
def load_intake_filter() -> IntakeFilter:
    metadata = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))
    payload = (MODEL_DIR / "filter.joblib").read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata["sha256"]:
        raise ValueError("Intake filter artifact checksum mismatch")
    model = joblib.load(io.BytesIO(payload))
    if list(model.classes_) != [0, 1]:
        raise ValueError("Intake filter label mismatch")
    return IntakeFilter(model, metadata["threshold"], metadata["model_id"])
