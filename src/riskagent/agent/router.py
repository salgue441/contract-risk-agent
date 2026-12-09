"""Deterministic intent classification (fast, free and unit-testable)."""

from __future__ import annotations

import re

from riskagent.agent.models import Intent
from riskagent.textutil import fold

_ACTION = re.compile(
    r"^(?:por favor\s+|porfa\s+)?"
    r"(?:aprueba|apruebe|aprobar|firma|firme|autoriza|autorice|modifica|modifique|cambia|"
    r"elimina|envia|manda)\b"
)
_FOLLOWUP = re.compile(r"^(?:y|e|tambien|ahora|entonces)\b")
_VENDOR = re.compile(r"\bproveedor\w*\b.*\b(?:restric\w*|estatus|padron|bloquead\w*|activo)\b")
_REVIEW = re.compile(r"\b(?:contratos?|nda|acuerdos?|convenios?|riesgos?|firmar|c-\d+)\b")


class RuleIntentRouter:
    def classify(self, question: str) -> Intent:
        text = fold(question).strip().lstrip("¿¡ ").strip()
        if "?" not in question and _ACTION.match(text):
            return Intent.ACTION
        if _VENDOR.search(text):
            return Intent.VENDOR
        if _FOLLOWUP.match(text):
            return Intent.FOLLOWUP
        if _REVIEW.search(text):
            return Intent.REVIEW
        return Intent.POLICY_QA
