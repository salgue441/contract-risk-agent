"""Human-in-the-loop approvals.

The agent side can only *request* an approval (``ApprovalRequestPort``). Deciding belongs to a
separate port used by human reviewers and is never registered as a tool.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from riskagent.tools.registry import ToolSpec


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    contrato_id: str
    motivo: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    created_at: datetime
    decided_by: str | None = None
    decided_at: datetime | None = None


class ApprovalRequestPort(Protocol):
    """What the agent may do: file a request."""

    def create_pending(self, contrato_id: str, motivo: str) -> ApprovalRequest: ...


class ApprovalDecisionPort(Protocol):
    """What a human reviewer may do: list and decide."""

    def list_pending(self) -> list[ApprovalRequest]: ...

    def decide(
        self, request_id: str, status: ApprovalStatus, decided_by: str
    ) -> ApprovalRequest: ...


class ApprovalStore(ApprovalRequestPort, ApprovalDecisionPort, Protocol):
    """Both sides, for the composition root only. The agent is only ever handed the request
    port; reviewers (API) get the decision port."""


class InMemoryApprovalStore:
    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._requests: dict[str, ApprovalRequest] = {}
        self._clock = clock or (lambda: datetime.now(UTC))

    def create_pending(self, contrato_id: str, motivo: str) -> ApprovalRequest:
        request = ApprovalRequest(
            request_id=uuid.uuid4().hex,
            contrato_id=contrato_id,
            motivo=motivo,
            created_at=self._clock(),
        )
        self._requests[request.request_id] = request
        return request

    def list_pending(self) -> list[ApprovalRequest]:
        return [r for r in self._requests.values() if r.status is ApprovalStatus.PENDING]

    def decide(self, request_id: str, status: ApprovalStatus, decided_by: str) -> ApprovalRequest:
        if status is ApprovalStatus.PENDING:
            raise ValueError("a decision must be approved or rejected")
        decided = self._requests[request_id].model_copy(
            update={"status": status, "decided_by": decided_by, "decided_at": self._clock()}
        )
        self._requests[request_id] = decided
        return decided


class AprobarContratoArgs(BaseModel):
    """No approver field on purpose: the approver is whoever decides later, never the caller."""

    model_config = ConfigDict(extra="forbid")
    contrato_id: str
    motivo: str


def make_aprobar_contrato(store: ApprovalRequestPort, timeout_s: float = 2.0) -> ToolSpec:
    def handler(args: AprobarContratoArgs) -> dict[str, Any]:
        request = store.create_pending(args.contrato_id, args.motivo)
        return {
            "status": ApprovalStatus.PENDING.value,
            "request_id": request.request_id,
            "message": "Solicitud creada. Requiere autorización humana; no se aprobó el contrato.",
        }

    return ToolSpec(
        name="aprobar_contrato",
        description=(
            "Crea una solicitud PENDIENTE de aprobación para revisión humana. "
            "Nunca aprueba ni firma un contrato."
        ),
        args_model=AprobarContratoArgs,
        handler=handler,
        timeout_s=timeout_s,
    )
