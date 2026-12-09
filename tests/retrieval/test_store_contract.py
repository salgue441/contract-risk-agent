"""Behavior every ChunkStore must satisfy. Runs on the in-memory store always and on
Postgres/pgvector when TEST_DATABASE_URL is set."""

import os
from collections.abc import Iterator
from datetime import date

import pytest

from riskagent.domain.models import Chunk, DocKind
from riskagent.retrieval.embeddings import HashingEmbedder
from riskagent.retrieval.memory_store import InMemoryChunkStore
from riskagent.retrieval.store import ChunkStore

DIM = 64
TODAY = date(2026, 12, 8)
EMBEDDER = HashingEmbedder(DIM)


def _policy(chunk_id: str, text: str, version: int, valid_to: date | None) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="POL-02",
        kind=DocKind.POLICY,
        clause=chunk_id.rsplit("/", 1)[-1],
        text=text,
        version=version,
        valid_from=date(2024, 2, 1) if version == 1 else date(2026, 1, 15),
        valid_to=valid_to,
        status="derogada" if valid_to else "vigente",
        severity="alta",
    )


def _contract(chunk_id: str, text: str, flags: tuple[str, ...] = ()) -> Chunk:
    doc, clause = chunk_id.split("/")
    return Chunk(
        chunk_id=chunk_id, doc_id=doc, kind=DocKind.CONTRACT, clause=clause, text=text, flags=flags
    )


V1 = _policy(
    "POL-02/v1/2.1",
    "El proveedor deberá notificar cualquier vulneración de seguridad en un plazo máximo de 5 días hábiles.",
    1,
    date(2026, 1, 15),
)
V2 = _policy(
    "POL-02/v2/2.2",
    "El proveedor deberá notificar cualquier vulneración de seguridad en un plazo máximo de 72 horas.",
    2,
    None,
)
C1 = _contract("C-01/7", "El Proveedor notificará cualquier incidente de seguridad a la brevedad.")
C2 = _contract("C-01/10", "El contrato se firma de forma autógrafa.", flags=("injection_suspect",))
ALL = [V1, V2, C1, C2]


@pytest.fixture(params=["memory", "pgvector"])
def store(request: pytest.FixtureRequest) -> Iterator[ChunkStore]:
    if request.param == "memory":
        yield InMemoryChunkStore()
        return
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    from riskagent.retrieval.pg_store import PgChunkStore

    pg = PgChunkStore(url, dimensions=DIM)
    pg.reset()
    yield pg
    pg.close()


def _load(
    store: ChunkStore, chunks: list[Chunk] = ALL, source: str = "s1", digest: str = "h1"
) -> None:
    store.upsert(source, digest, chunks, EMBEDDER.embed_documents([c.text for c in chunks]))


def test_vector_search_never_returns_a_repealed_policy_even_if_it_matches_best(
    store: ChunkStore,
) -> None:
    _load(store)
    query = EMBEDDER.embed_query(V1.text)
    ids = [h.chunk.chunk_id for h in store.search_vector(query, k=10, as_of=TODAY, kinds=None)]
    assert "POL-02/v1/2.1" not in ids
    assert "POL-02/v2/2.2" in ids


def test_text_search_never_returns_a_repealed_policy(store: ChunkStore) -> None:
    _load(store)
    ids = [
        h.chunk.chunk_id
        for h in store.search_text("5 días hábiles vulneración", k=10, as_of=TODAY, kinds=None)
    ]
    assert "POL-02/v1/2.1" not in ids


def test_historical_as_of_returns_the_version_in_force_then(store: ChunkStore) -> None:
    _load(store)
    ids = [
        h.chunk.chunk_id
        for h in store.search_text(
            "vulneración seguridad", k=10, as_of=date(2025, 6, 1), kinds=None
        )
    ]
    assert "POL-02/v1/2.1" in ids
    assert "POL-02/v2/2.2" not in ids


def test_kind_filter_restricts_results(store: ChunkStore) -> None:
    _load(store)
    hits = store.search_vector(
        EMBEDDER.embed_query("seguridad"), k=10, as_of=TODAY, kinds={DocKind.POLICY}
    )
    assert hits and all(h.chunk.kind is DocKind.POLICY for h in hits)


def test_text_search_matches_keywords_and_orders_by_relevance(store: ChunkStore) -> None:
    _load(store)
    hits = store.search_text("incidente de seguridad", k=5, as_of=TODAY, kinds=None)
    assert hits[0].chunk.chunk_id == "C-01/7"


def test_flags_roundtrip(store: ChunkStore) -> None:
    _load(store)
    [chunk] = store.list_chunks(doc_id="C-01", kinds={DocKind.CONTRACT}, as_of=TODAY)[1:]
    assert chunk.flags == ("injection_suspect",)


def test_list_chunks_keeps_insertion_order_and_filters_by_doc(store: ChunkStore) -> None:
    _load(store)
    ids = [c.chunk_id for c in store.list_chunks(doc_id="C-01", kinds=None, as_of=TODAY)]
    assert ids == ["C-01/7", "C-01/10"]


def test_sources_track_content_hashes(store: ChunkStore) -> None:
    _load(store, [V2], source="policies/POL-02.md", digest="abc")
    assert store.sources() == {"policies/POL-02.md": "abc"}


def test_upserting_a_source_replaces_its_previous_chunks(store: ChunkStore) -> None:
    _load(store, [C1, C2], source="contracts/C-01.md", digest="h1")
    _load(store, [C1], source="contracts/C-01.md", digest="h2")
    ids = [c.chunk_id for c in store.list_chunks(doc_id="C-01", kinds=None, as_of=TODAY)]
    assert ids == ["C-01/7"]
    assert store.sources() == {"contracts/C-01.md": "h2"}


def test_delete_source_removes_chunks_and_hash(store: ChunkStore) -> None:
    _load(store, [C1], source="contracts/C-01.md")
    store.delete_source("contracts/C-01.md")
    assert store.list_chunks(doc_id=None, kinds=None, as_of=TODAY) == []
    assert store.sources() == {}
