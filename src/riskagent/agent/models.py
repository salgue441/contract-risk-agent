"""Agent-level models: intents, structured LLM outputs and the final answer."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from riskagent.domain.models import Finding


class Intent(StrEnum):
    REVIEW = "review"
    POLICY_QA = "policy_qa"
    VENDOR = "vendor"
    ACTION = "action"
    FOLLOWUP = "followup"


class JudgeOutput(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


class ConfirmVerdict(BaseModel):
    """Second look at one proposed finding. ``comparacion`` comes first so the model compares the
    two texts before it decides; it is not used downstream."""

    comparacion: str  # required, so constrained decoding makes the model write it first
    incumple: bool


class PolicyAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str | None = None
    policy_id: str | None = None
    policy_version: int | None = None
    policy_numeral: str | None = None
    policy_quote: str | None = None


class ApprovalNote(BaseModel):
    """A deterministic note that a contract needs approval under POL-06/6.1."""

    contract_id: str
    clause: str
    annual_amount: float
    threshold: float
    policy_ref: str
    policy_version: int | None
    contract_quote: str
    policy_quote: str
    message: str


class SourceRef(BaseModel):
    ref: str
    chunk_id: str
    kind: str
    version: int | None = None


class AgentAnswer(BaseModel):
    trace_id: str
    intent: Intent
    text: str
    findings: list[Finding] = Field(default_factory=list)
    approval_notes: list[ApprovalNote] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    pending_request_id: str | None = None
    rejected_findings: int = 0
    error: str | None = None
    # True when part of the review could not be completed (e.g. a clause whose model call failed).
    incomplete: bool = False
    failed_clauses: list[str] = Field(default_factory=list)
