"""Intake workflow shared by the API and the demo."""
from __future__ import annotations

import os

from .intake_filter import CLARIFICATION_PROMPT, CLARIFY, FORWARD, QUARANTINE, IntakeDecision, load_intake_filter
from .quarantine import DB_ENV, Quarantine


class IntakeConflict(ValueError):
    """A client reused a request identifier for different content."""


class IntakeGate:
    def __init__(self, filter_, mode="shadow", quarantine=None):
        if mode not in {"shadow", "enforce"}:
            raise ValueError("SUPPORT_ROUTER_INTAKE_MODE must be shadow or enforce")
        if mode == "enforce" and quarantine is None:
            raise ValueError(f"Enforce mode requires {DB_ENV}")
        self.filter = filter_
        self.mode = mode
        self.quarantine = quarantine

    @classmethod
    def from_environment(cls):
        mode = os.environ.get("SUPPORT_ROUTER_INTAKE_MODE", "shadow")
        path = os.environ.get(DB_ENV)
        store = Quarantine(path) if mode == "enforce" and path else None
        return cls(load_intake_filter(), mode, store)

    def assess(self, text, *, request_id=None, open_ticket=False, clarification_attempted=False,
               previous_agent_message=None):
        entry = self.quarantine.find_request(request_id) if self.quarantine is not None else None
        if entry is None:
            decision = self.filter.decide(
                text, open_ticket=open_ticket, clarification_attempted=clarification_attempted,
                previous_agent_message=previous_agent_message,
            )
            if self.mode == "enforce" and decision.action == QUARANTINE:
                entry = self.quarantine.hold(text=text, request_id=request_id, decision=decision,
                                             model_id=self.filter.model_id)

        if entry is not None:
            if entry["text"] != text:
                raise IntakeConflict("Request ID is already assigned to a different message")
            decision = IntakeDecision(QUARANTINE, entry["reason"], entry["score"])

        action = FORWARD if self.mode == "shadow" else decision.action
        released = entry is not None and entry["released_at"] is not None
        if released:
            action = FORWARD
        return {
            "mode": self.mode,
            "action": action,
            "proposed_action": decision.action,
            "forward_to_operator": action == FORWARD,
            "reason": "released_from_quarantine" if released else decision.reason,
            "score": decision.score,
            "filter_id": entry["model_id"] if entry is not None else self.filter.model_id,
            "quarantine_id": entry["id"] if entry is not None else None,
            "clarification_prompt": CLARIFICATION_PROMPT if action == CLARIFY else None,
        }
