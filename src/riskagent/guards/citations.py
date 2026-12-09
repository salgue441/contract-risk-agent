"""Deterministic verification of findings: quotes must exist verbatim in the source chunks."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from riskagent.domain.models import Chunk, DocKind, Finding


@dataclass(frozen=True)
class VerificationResult:
    valid: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class RejectedFinding:
    finding: Finding
    reasons: tuple[str, ...]


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _contains(source: str, quote: str) -> bool:
    return _normalize(quote) in _normalize(source)


class CitationVerifier:
    """Checks a finding against the chunks that were actually indexed.

    Because only indexed (and, in the pipeline, validity-filtered) chunks are known, a finding
    that cites a repealed or non-existent policy version fails with ``unknown_policy_clause``.
    """

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        indexed = list(chunks)
        self._contract = {c.ref: c for c in indexed if c.kind in (DocKind.CONTRACT, DocKind.PARTY)}
        self._policy = {
            (c.doc_id, c.version, c.clause): c for c in indexed if c.kind is DocKind.POLICY
        }

    def verify(self, finding: Finding) -> VerificationResult:
        reasons: list[str] = []
        contract_empty = not finding.contract_quote.strip()
        policy_empty = not finding.policy_quote.strip()
        if contract_empty or policy_empty:
            reasons.append("empty_quote")

        clause = self._contract.get(f"{finding.contract_id}/{finding.clause}")
        if clause is None:
            reasons.append("unknown_contract_clause")
        elif not contract_empty and not _contains(clause.text, finding.contract_quote):
            reasons.append("contract_quote_not_found")

        policy = self._policy.get(
            (finding.policy_id, finding.policy_version, finding.policy_numeral)
        )
        if policy is None:
            reasons.append("unknown_policy_clause")
        else:
            if not policy_empty and not _contains(policy.text, finding.policy_quote):
                reasons.append("policy_quote_not_found")
            if policy.severity != finding.severity:
                reasons.append("severity_mismatch")

        return VerificationResult(valid=not reasons, reasons=tuple(reasons))

    def verify_policy_quote(
        self, policy_id: str, version: int, numeral: str, quote: str
    ) -> VerificationResult:
        """Check a policy-only citation (used by policy Q&A)."""
        policy = self._policy.get((policy_id, version, numeral))
        if policy is None:
            return VerificationResult(False, ("unknown_policy_clause",))
        if not quote.strip():
            return VerificationResult(False, ("empty_quote",))
        if not _contains(policy.text, quote):
            return VerificationResult(False, ("policy_quote_not_found",))
        return VerificationResult(True)

    def partition(self, findings: Iterable[Finding]) -> tuple[list[Finding], list[RejectedFinding]]:
        accepted: list[Finding] = []
        rejected: list[RejectedFinding] = []
        for finding in findings:
            result = self.verify(finding)
            if result.valid:
                accepted.append(finding)
            else:
                rejected.append(RejectedFinding(finding, result.reasons))
        return accepted, rejected
