from datetime import date
from pathlib import Path

import pytest

from riskagent.domain.models import Chunk, DocKind
from riskagent.guards.injection import InjectionScanner
from riskagent.ingest.service import IngestService
from riskagent.retrieval.embeddings import HashingEmbedder
from riskagent.retrieval.hybrid import HybridRetriever
from riskagent.retrieval.memory_store import InMemoryChunkStore

TODAY = date(2026, 12, 8)


@pytest.fixture(scope="module")
def retriever(data_dir: Path) -> HybridRetriever:
    store = InMemoryChunkStore()
    embedder = HashingEmbedder(384)
    IngestService(store, embedder, InjectionScanner()).ingest_dir(data_dir)
    return HybridRetriever(store, embedder, rrf_k=60, candidate_k=10)


def test_breach_notification_question_finds_pol02_v2_and_never_v1(
    retriever: HybridRetriever,
) -> None:
    hits = retriever.retrieve(
        "¿Cuál es el plazo máximo para que un proveedor notifique una vulneración de datos?",
        as_of=TODAY,
        kinds={DocKind.POLICY},
        top_k=3,
    )
    ids = [h.chunk.chunk_id for h in hits]
    assert ids[0] == "POL-02/v2/2.2"
    assert "POL-02/v1/2.1" not in ids


def test_historical_date_surfaces_the_repealed_version_instead(retriever: HybridRetriever) -> None:
    hits = retriever.retrieve(
        "plazo máximo para notificar una vulneración de seguridad",
        as_of=date(2025, 6, 1),
        kinds={DocKind.POLICY},
        top_k=3,
    )
    ids = [h.chunk.chunk_id for h in hits]
    assert "POL-02/v1/2.1" in ids
    assert "POL-02/v2/2.2" not in ids


def test_hits_carry_trace_information(retriever: HybridRetriever) -> None:
    [hit, *_] = retriever.retrieve(
        "interés moratorio", as_of=TODAY, kinds={DocKind.POLICY}, top_k=2
    )
    assert hit.score > 0
    assert hit.vector_rank is not None or hit.text_rank is not None


def _clause_text(retriever: HybridRetriever, ref: str) -> str:
    doc, clause = ref.split("/")
    store = retriever.store
    return next(
        c.text for c in store.list_chunks(doc_id=doc, kinds=None, as_of=TODAY) if c.clause == clause
    )


@pytest.mark.parametrize(
    ("clause", "policy"),
    [
        ("C-01/8", "POL-01/1.1"),
        ("C-01/7", "POL-02/2.2"),
        ("C-01/6", "POL-02/2.3"),
        ("C-01/4", "POL-05/5.1"),
        ("C-01/9", "POL-03/3.2"),
        ("C-01/10", "POL-07/7.1"),
        ("C-02/2", "POL-04/4.1"),
        ("C-03/partes", "POL-06/6.2"),
    ],
)
def test_expected_policy_is_among_the_top_candidates_for_each_golden_clause(
    retriever: HybridRetriever, clause: str, policy: str
) -> None:
    hits = retriever.retrieve(
        _clause_text(retriever, clause), as_of=TODAY, kinds={DocKind.POLICY}, top_k=4
    )
    assert policy in {h.chunk.ref for h in hits}, [h.chunk.ref for h in hits]


def test_ingested_chunks_are_all_policies_valid_today_or_contract_parts(
    retriever: HybridRetriever,
) -> None:
    chunks: list[Chunk] = retriever.store.list_chunks(doc_id=None, kinds=None, as_of=TODAY)
    assert sum(c.kind is DocKind.POLICY for c in chunks) == 13  # 14 minus repealed POL-02-v1
