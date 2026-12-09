"""Domain models shared across the pipeline. No I/O and no framework dependencies."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

Severity = Literal["alta", "media", "baja"]
PolicyStatus = Literal["vigente", "derogada"]


class DocKind(StrEnum):
    POLICY = "policy"
    CONTRACT = "contract"
    PARTY = "party"


class Chunk(BaseModel):
    """One citable unit: a contract clause, a policy numeral, or a contract's party block."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    kind: DocKind
    clause: str
    text: str
    version: int | None = None
    valid_from: date | None = None
    valid_to: date | None = None
    status: PolicyStatus | None = None
    severity: Severity | None = None
    flags: tuple[str, ...] = ()

    @property
    def ref(self) -> str:
        """Human-facing reference without version, e.g. ``POL-02/2.2`` or ``C-01/8``."""
        return f"{self.doc_id}/{self.clause}"

    def with_flag(self, flag: str) -> Chunk:
        if flag in self.flags:
            return self
        return self.model_copy(update={"flags": (*self.flags, flag)})


class Finding(BaseModel):
    """A cited risk finding. Validated structurally here and semantically by guards."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_id: str
    clause: str
    contract_quote: str
    policy_id: str
    policy_version: int
    policy_numeral: str
    policy_quote: str
    severity: Severity
    recommendation: str
