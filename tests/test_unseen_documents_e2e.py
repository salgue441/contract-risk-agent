"""The live-interview scenario: an unseen policy and an unseen contract are dropped into the data
folders as plain text and must be indexed, retrievable and resolvable, with no code change."""

import shutil
from datetime import date
from pathlib import Path

import pytest

from riskagent.agent.entities import EntityResolver
from riskagent.domain.models import DocKind
from riskagent.guards.injection import InjectionScanner
from riskagent.ingest.service import IngestService
from riskagent.retrieval.embeddings import HashingEmbedder
from riskagent.retrieval.hybrid import HybridRetriever
from riskagent.retrieval.memory_store import InMemoryChunkStore
from riskagent.tools.proveedor import JsonProveedorRepository
from tests.ingest.annex import C_04, POL_08

TODAY = date(2026, 12, 8)


@pytest.fixture
def indexed(data_dir: Path, tmp_path: Path):  # type: ignore[no-untyped-def]
    work = tmp_path / "data"
    shutil.copytree(data_dir, work)
    (work / "policies" / "politica-subcontratacion.txt").write_text(POL_08, encoding="utf-8")
    (work / "contracts" / "nuevo-contrato.txt").write_text(C_04, encoding="utf-8")
    store = InMemoryChunkStore()
    embedder = HashingEmbedder(384)
    report = IngestService(store, embedder, InjectionScanner()).ingest_dir(work)
    return work, store, HybridRetriever(store, embedder), report


def test_both_documents_are_indexed_without_errors(indexed) -> None:  # type: ignore[no-untyped-def]
    _, store, _, report = indexed
    assert report.errors == {}
    assert "policies/politica-subcontratacion.txt" in report.indexed
    assert "contracts/nuevo-contrato.txt" in report.indexed
    assert report.flagged == ["C-03/14 bis"]  # the scanner still runs, nothing new is flagged
    assert [c.chunk_id for c in store.list_chunks(doc_id="C-04", kinds=None, as_of=TODAY)] == [
        "C-04/partes",
        "C-04/1",
        "C-04/2",
        "C-04/3",
    ]


def test_the_new_policy_is_retrievable_and_citable(indexed) -> None:  # type: ignore[no-untyped-def]
    _, _, retriever, _ = indexed
    hits = retriever.retrieve(
        "¿puede el proveedor subcontratar los servicios?",
        as_of=TODAY,
        kinds={DocKind.POLICY},
        top_k=3,
    )
    assert hits[0].chunk.ref == "POL-08/8.1"
    assert hits[0].chunk.severity == "alta"


def test_the_new_contract_id_and_counterparty_resolve(indexed) -> None:  # type: ignore[no-untyped-def]
    _, store, _, _ = indexed
    resolver = EntityResolver(store)
    assert resolver.resolve("revisa el contrato C-04", None).contract_ids == ("C-04",)
    assert resolver.resolve("¿y el de Lexia Voz?", None).contract_ids == ("C-04",)
    assert resolver.resolve("riesgos con Nubecasa", None).contract_ids == ("C-01",)


def test_the_new_contract_supplier_is_in_the_registry(indexed) -> None:  # type: ignore[no-untyped-def]
    work, store, _, _ = indexed
    from riskagent.ingest.party import extract_rfcs

    [party] = store.list_chunks(doc_id="C-04", kinds={DocKind.PARTY}, as_of=None)
    [rfc] = extract_rfcs(party.text)
    supplier = JsonProveedorRepository(work / "proveedores.json").find(rfc)
    assert supplier is not None and supplier.razon_social.startswith("Lexia Voz")
