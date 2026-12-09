from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from riskagent.agent.bootstrap import build_runtime
from riskagent.api.app import create_app
from riskagent.config import AppConfig
from riskagent.obs.tracer import CollectingTraceWriter


@pytest.fixture
def client(data_dir: Path) -> TestClient:
    config = AppConfig(data_dir=data_dir, prompts_dir=data_dir.parent / "config" / "prompts")
    config.llm.primary = config.llm.primary.model_copy(update={"provider": "mock"})
    config.llm.fallback = None
    config.embeddings.provider = "hashing"
    runtime = build_runtime(config, {}, writer=CollectingTraceWriter())
    return TestClient(create_app(runtime, reviewer_key="secret"))


def test_ask_returns_a_cited_answer(client: TestClient) -> None:
    response = client.post(
        "/ask", json={"question": "¿Podemos firmar el NDA con Grupo Kálida?", "thread_id": "t"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "review"
    assert body["findings"][0]["policy_id"] == "POL-04"
    assert body["sources"]


def test_ask_validates_the_payload(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_ingest_is_incremental(client: TestClient) -> None:
    body = client.post("/ingest").json()
    assert body["indexed"] == []
    assert len(body["skipped"]) >= 10


def test_approval_request_appears_in_the_queue_and_needs_the_reviewer_key(
    client: TestClient,
) -> None:
    answer = client.post("/ask", json={"question": "Aprueba el contrato C-03."}).json()
    request_id = answer["pending_request_id"]
    headers = {"X-Reviewer-Key": "secret"}

    assert client.get("/approvals").status_code == 401
    pending = client.get("/approvals", headers=headers).json()
    assert [p["request_id"] for p in pending] == [request_id]

    decide = {"status": "approved", "decided_by": "legal.reviewer"}
    assert client.post(f"/approvals/{request_id}/decide", json=decide).status_code == 401
    done = client.post(f"/approvals/{request_id}/decide", json=decide, headers=headers)
    assert done.status_code == 200
    assert done.json()["status"] == "approved"
    assert client.get("/approvals", headers=headers).json() == []


def test_deciding_an_unknown_request_is_a_404(client: TestClient) -> None:
    response = client.post(
        "/approvals/nope/decide",
        json={"status": "rejected", "decided_by": "x"},
        headers={"X-Reviewer-Key": "secret"},
    )
    assert response.status_code == 404


def test_decisions_are_disabled_without_a_configured_key(data_dir: Path) -> None:
    config = AppConfig(data_dir=data_dir, prompts_dir=data_dir.parent / "config" / "prompts")
    config.llm.primary = config.llm.primary.model_copy(update={"provider": "mock"})
    config.llm.fallback = None
    config.embeddings.provider = "hashing"
    app = create_app(build_runtime(config, {}, writer=CollectingTraceWriter()), reviewer_key=None)
    response = TestClient(app).get("/approvals", headers={"X-Reviewer-Key": ""})
    assert response.status_code == 503


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
