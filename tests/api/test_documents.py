import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from riskagent.agent.bootstrap import build_runtime
from riskagent.api.app import create_app
from riskagent.config import AppConfig
from riskagent.obs.tracer import CollectingTraceWriter
from tests.ingest.annex import C_04, POL_05_V2, POL_08


@pytest.fixture
def work(data_dir: Path, tmp_path: Path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(data_dir, target)
    return target


@pytest.fixture
def client(work: Path, data_dir: Path) -> TestClient:
    config = AppConfig(data_dir=work, prompts_dir=data_dir.parent / "config" / "prompts")
    config.llm.primary = config.llm.primary.model_copy(update={"provider": "mock"})
    config.llm.fallback = None
    config.embeddings.provider = "hashing"
    runtime = build_runtime(config, {}, writer=CollectingTraceWriter())
    return TestClient(create_app(runtime, reviewer_key=None))


def _post(client: TestClient, filename: str, text: str, kind: str | None = None):  # type: ignore[no-untyped-def]
    body = {"filename": filename, "text": text, **({"kind": kind} if kind else {})}
    return client.post("/documents", json=body)


def test_new_policy_is_written_indexed_and_described(client: TestClient, work: Path) -> None:
    response = _post(client, "POL-08.txt", POL_08)
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "policies/POL-08.txt"
    assert body["indexed"] == ["policies/POL-08.txt"]
    assert body["errors"] == {}
    assert body["document"] == {
        "kind": "policy",
        "id": "POL-08",
        "title": "Subcontratación",
        "chunks": 2,
        "version": 1,
        "valid_from": "2025-01-01",
        "valid_to": None,
        "status": "vigente",
        "severity": "alta",
    }
    assert (work / "policies" / "POL-08.txt").exists()


def test_new_contract_is_asked_about_right_away(client: TestClient) -> None:
    body = _post(client, "C-04.txt", C_04).json()
    assert body["document"]["id"] == "C-04"
    assert body["document"]["chunks"] == 4
    answer = client.post(
        "/ask", json={"question": "¿Qué dice la cláusula de subcontratación de C-04?"}
    )
    assert answer.status_code == 200


def test_uploading_a_newer_version_reindexes_the_existing_old_one(client: TestClient) -> None:

    body = _post(client, "POL-05-v2.txt", POL_05_V2).json()
    assert sorted(body["indexed"]) == ["policies/POL-05-v2.txt", "policies/POL-05.md"]


def test_kind_can_be_forced(client: TestClient) -> None:
    response = _post(client, "x.txt", POL_08, kind="contract")
    assert response.status_code == 422
    assert "Cláusula" in response.json()["detail"]


@pytest.mark.parametrize("name", ["../evil.md", "a/b.md", "..\\evil.txt", "evil.exe", "/etc/x.md"])
def test_path_traversal_and_bad_extensions_are_rejected(
    client: TestClient, work: Path, name: str
) -> None:
    response = _post(client, name, POL_08)
    assert response.status_code == 422
    assert not (work.parent / "evil.md").exists()
    assert not any(p.name.startswith("evil") for p in work.rglob("*"))


def test_invalid_document_is_a_422_and_leaves_no_file(client: TestClient, work: Path) -> None:
    response = _post(client, "POL-09.txt", "esto no es una politica", kind="policy")
    assert response.status_code == 422
    assert "POL-09.txt" in response.json()["detail"]
    assert not (work / "policies" / "POL-09.txt").exists()


def test_undetectable_kind_is_a_422(client: TestClient) -> None:
    assert _post(client, "x.txt", "hola").status_code == 422


def test_empty_text_and_missing_fields_are_validated(client: TestClient) -> None:
    assert client.post("/documents", json={"filename": "a.txt", "text": ""}).status_code == 422
    assert client.post("/documents", json={"text": "x"}).status_code == 422


def test_ingest_response_lists_per_file_errors(client: TestClient, work: Path) -> None:
    (work / "policies" / "roto.txt").write_text("nada", encoding="utf-8")
    body = client.post("/ingest").json()
    assert "policies/roto.txt" in body["errors"]
    assert body["warnings"] == []
    assert client.get("/health").status_code == 200
