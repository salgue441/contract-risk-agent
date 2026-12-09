"""HTTP API. Asking and ingesting are open; deciding approvals needs the reviewer key, because
that is the one human-only capability in the system."""

from __future__ import annotations

import hmac
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from riskagent.agent.bootstrap import AgentRuntime
from riskagent.agent.models import AgentAnswer
from riskagent.tools.approval import ApprovalRequest, ApprovalStatus


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str = Field(default="default", min_length=1, max_length=128)


class DecisionRequest(BaseModel):
    status: Literal["approved", "rejected"]
    decided_by: str = Field(min_length=1, max_length=128)


def create_app(runtime: AgentRuntime, reviewer_key: str | None) -> FastAPI:
    app = FastAPI(title="Contract risk agent", version="0.1.0")

    def reviewer(x_reviewer_key: Annotated[str | None, Header()] = None) -> None:
        if not reviewer_key:
            raise HTTPException(503, "reviewer decisions are disabled: REVIEWER_API_KEY not set")
        if not x_reviewer_key or not hmac.compare_digest(x_reviewer_key, reviewer_key):
            raise HTTPException(401, "invalid reviewer key")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(request: AskRequest) -> AgentAnswer:
        return runtime.ask(request.question, request.thread_id)

    @app.post("/ingest")
    def ingest() -> dict[str, Any]:
        report = runtime.ingest()
        return {
            "indexed": report.indexed,
            "skipped": report.skipped,
            "removed": report.removed,
            "flagged": report.flagged,
        }

    @app.get("/approvals", dependencies=[Depends(reviewer)])
    def pending() -> list[ApprovalRequest]:
        return runtime.approvals.list_pending()

    @app.post("/approvals/{request_id}/decide", dependencies=[Depends(reviewer)])
    def decide(request_id: str, body: DecisionRequest) -> ApprovalRequest:
        try:
            return runtime.approvals.decide(
                request_id, ApprovalStatus(body.status), body.decided_by
            )
        except KeyError:
            raise HTTPException(404, f"unknown approval request '{request_id}'") from None

    @app.get("/traces/{trace_id}", dependencies=[Depends(reviewer)])
    def trace(trace_id: str) -> dict[str, Any]:
        found = runtime.traces.get(trace_id)
        if found is None:
            raise HTTPException(404, "trace not found (only recent traces are kept in memory)")
        return found

    return app
