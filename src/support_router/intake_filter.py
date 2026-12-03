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
_SHORT_REPLY = re.compile(r"\d{5,}|(?:yes(?: please)?|no|ok(?:ay)?|thanks|thank you|alright)[!?.]*")
_LOW_CONTEXT_TEXT = re.compile(r"([a-z])\1{3,}[!?.]*|hmm+[!?.]*")
_REPORTING_PROMOTION = re.compile(
    r"\b(?:i|we) (?:just )?(?:received|got|was sent|were sent)\b.{0,80}"
    r"\b(?:scam|phishing|suspicious|spam)\b.{0,35}\b(?:text|email|message|sms|link)\b"
    r"|\bstop sending me (?:these |those |the )?(?:ads|advertisements|promotions|marketing (?:emails|texts))\b"
)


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


@lru_cache
def load_intake_filter() -> IntakeFilter:
    metadata = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))
    payload = (MODEL_DIR / "filter.joblib").read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata["sha256"]:
        raise ValueError("Intake filter artifact checksum mismatch")
    model = joblib.load(io.BytesIO(payload))
    if list(model.classes_) != [0, 1]:
        raise ValueError("Intake filter label mismatch")
    if metadata["policy"] != "scored" or not 0 <= metadata["threshold"] <= 1:
        raise ValueError("Unsupported intake policy or threshold")
    return IntakeFilter(model, metadata["threshold"], metadata["model_id"])


def intake_features(text: str, previous_agent_message: str | None = None) -> str:
    message = normalize_spam_text(text)
    previous = normalize_spam_text(previous_agent_message or "")
    return f"{message} __agent_turn__ {previous}" if previous else message


def context_decision(text: str, *, previous_agent_message: str | None = None, open_ticket: bool = False,
                     clarification_attempted: bool = False) -> IntakeDecision | None:
    message = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    if not message:
        return IntakeDecision(CLARIFY, "empty_input")
    if open_ticket:
        return IntakeDecision(FORWARD, "existing_ticket")
    if _URL.fullmatch(message):
        return IntakeDecision(FORWARD, "link_only")
    if _REPORTING_PROMOTION.search(message):
        return IntakeDecision(FORWARD, "reported_promotion")
    short_reply = _SHORT_REPLY.fullmatch(message)
    if (
        short_reply
        or not any(char.isalnum() for char in message)
        or _GREETING.fullmatch(message)
        or _KEYBOARD.fullmatch(message)
        or _LOW_CONTEXT_TEXT.fullmatch(message)
    ):
        previous = (previous_agent_message or "").strip().casefold()
        if short_reply and (
            "?" in previous or previous.startswith(("please ", "could you ", "can you ", "would you "))
        ):
            return IntakeDecision(FORWARD, "reply_to_agent")
        if clarification_attempted:
            return IntakeDecision(FORWARD, "clarification_already_sent")
        return IntakeDecision(CLARIFY, "needs_context")
    return None


@dataclass(frozen=True)
class IntakeFilter:
    model: object
    threshold: float
    model_id: str

    def decide(self, text: str, *, previous_agent_message: str | None = None, open_ticket: bool = False,
               clarification_attempted: bool = False) -> IntakeDecision:
        context = context_decision(text, previous_agent_message=previous_agent_message, open_ticket=open_ticket,
                                   clarification_attempted=clarification_attempted)
        if context and context.reason == "empty_input":
            return context
        score = float(self.model.predict_proba([intake_features(text, previous_agent_message)])[0, 1])
        if context:
            return IntakeDecision(context.action, context.reason, score)
        if score >= self.threshold:
            return IntakeDecision(QUARANTINE, "high_spam_score", score)
        return IntakeDecision(FORWARD, "below_spam_threshold", score)
