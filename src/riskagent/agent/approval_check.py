"""Deterministic numeric check for POL-06/6.1 (annual value above the approval threshold)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from riskagent.agent.models import ApprovalNote
from riskagent.domain.models import Chunk

_ANNUAL = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s*MXN\s+anuales")
_THRESHOLD = re.compile(r"superior a \$\s?([\d,]+(?:\.\d+)?)\s*MXN")


def _amount(raw: str) -> float:
    return float(raw.replace(",", ""))


def check_approval_threshold(clauses: Sequence[Chunk], policy: Chunk) -> ApprovalNote | None:
    """Return a note when the largest annual amount strictly exceeds the policy threshold."""
    threshold_match = _THRESHOLD.search(policy.text)
    if threshold_match is None:
        return None
    threshold = _amount(threshold_match.group(1))

    best: tuple[float, Chunk, str] | None = None
    for clause in clauses:
        for match in _ANNUAL.finditer(clause.text):
            amount = _amount(match.group(1))
            if best is None or amount > best[0]:
                best = (amount, clause, match.group(0))
    if best is None or best[0] <= threshold:
        return None

    amount, clause, quote = best
    return ApprovalNote(
        contract_id=clause.doc_id,
        clause=clause.clause,
        annual_amount=amount,
        threshold=threshold,
        policy_ref=policy.ref,
        policy_version=policy.version,
        contract_quote=quote,
        policy_quote=policy.text,
        message=(
            f"Requiere aprobación del Director de Finanzas antes de la firma: el valor anual "
            f"${amount:,.0f} MXN supera ${threshold:,.0f} MXN ({policy.ref} v{policy.version})."
        ),
    )
