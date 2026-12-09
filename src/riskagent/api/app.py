"""HTTP API. Asking and ingesting are open; deciding approvals needs the reviewer key, because
that is the one human-only capability in the system."""

from __future__ import annotations

import hmac
import threading
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from riskagent.agent.bootstrap import AgentRuntime
from riskagent.agent.models import AgentAnswer
from riskagent.ingest.documents import (
    MAX_DOCUMENT_BYTES,
    DocSummary,
    DocumentError,
    add_document,
)
from riskagent.ingest.service import IngestReport
from riskagent.tools.approval import ApprovalRequest, ApprovalStatus


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str = Field(default="default", min_length=1, max_length=128)


class DecisionRequest(BaseModel):
    status: Literal["approved", "rejected"]
    decided_by: str = Field(min_length=1, max_length=128)


class DocumentRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=MAX_DOCUMENT_BYTES)
    kind: Literal["policy", "contract"] | None = None


def report_payload(report: IngestReport) -> dict[str, Any]:
    return {
        "indexed": report.indexed,
        "skipped": report.skipped,
        "removed": report.removed,
        "flagged": report.flagged,
        "errors": report.errors,
        "warnings": report.warnings,
        "chunks": report.chunk_count,
    }


def document_payload(summary: DocSummary | None) -> dict[str, Any] | None:
    if summary is None:
        return None
    return {
        "kind": summary.kind,
        "id": summary.doc_id,
        "title": summary.title,
        "chunks": summary.chunks,
        "version": summary.version,
        "valid_from": summary.valid_from.isoformat() if summary.valid_from else None,
        "valid_to": summary.valid_to.isoformat() if summary.valid_to else None,
        "status": summary.status,
        "severity": summary.severity,
    }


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

    ingest_lock = threading.Lock()  # sync endpoints run in a thread pool

    @app.post("/ingest")
    def ingest() -> dict[str, Any]:
        with ingest_lock:
            return report_payload(runtime.ingest())

    @app.post("/documents")
    def add_doc(request: DocumentRequest) -> dict[str, Any]:
        if runtime.data_dir is None:
            raise HTTPException(503, "this runtime has no data directory to write documents to")
        try:
            with ingest_lock:
                result = add_document(
                    runtime.data_dir, request.filename, request.text, request.kind, runtime.ingest
                )
        except DocumentError as exc:
            raise HTTPException(422, str(exc)) from None
        return {
            "source": result.source,
            "replaced": result.replaced,
            "document": document_payload(result.summary),
            **report_payload(result.report),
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
