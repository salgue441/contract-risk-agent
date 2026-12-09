"""Per-request working data.

LangGraph state carries only small, serializable control values (intent, contract ids, retry
counters, memory). Heavy objects (chunks, findings, the trace) live here, are created per
request and travel through ``config["configurable"]["run"]``, so checkpoints stay small and
never contain document text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from riskagent.agent.models import AgentAnswer, ApprovalNote
from riskagent.domain.models import Chunk, Finding
from riskagent.guards.citations import RejectedFinding
from riskagent.obs.tracer import TraceBuilder
from riskagent.retrieval.fusion import RetrievalHit


@dataclass
class RunContext:
    trace: TraceBuilder
    today: date
    clauses: dict[str, list[Chunk]] = field(default_factory=dict)
    parties: dict[str, Chunk] = field(default_factory=dict)
    policy_hits: dict[str, list[RetrievalHit]] = field(default_factory=dict)
    # contract id -> clause chunk id -> policies retrieved for that clause (clause-mode review)
    clause_hits: dict[str, dict[str, list[RetrievalHit]]] = field(default_factory=dict)
    # clause chunk id -> error code, for clauses whose model call failed (incomplete review)
    failed_clauses: dict[str, str] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    valid_policies: list[Chunk] | None = None
    drafts: dict[str, list[Finding]] = field(default_factory=dict)
    accepted: dict[str, list[Finding]] = field(default_factory=dict)
    rejected: dict[str, list[RejectedFinding]] = field(default_factory=dict)
    vendor_findings: list[Finding] = field(default_factory=list)
    vendor_lines: list[str] = field(default_factory=list)
    notes: list[ApprovalNote] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unknown_contracts: list[str] = field(default_factory=list)
    pending: dict[str, str] = field(default_factory=dict)  # contract id -> request id
    action_refused: bool = False
    qa_text: str | None = None
    qa_chunk: Chunk | None = None
    error: str | None = None
    answer: AgentAnswer | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)
