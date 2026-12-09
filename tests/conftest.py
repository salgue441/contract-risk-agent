from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture(scope="session")
def ingested(data_dir: Path):  # type: ignore[no-untyped-def]
    """Store, embedder and retriever over the real annex data (in memory, hashing embedder)."""
    from types import SimpleNamespace

    from riskagent.guards.injection import InjectionScanner
    from riskagent.ingest.service import IngestService
    from riskagent.retrieval.embeddings import HashingEmbedder
    from riskagent.retrieval.hybrid import HybridRetriever
    from riskagent.retrieval.memory_store import InMemoryChunkStore

    store = InMemoryChunkStore()
    embedder = HashingEmbedder(384)
    IngestService(store, embedder, InjectionScanner()).ingest_dir(data_dir)
    return SimpleNamespace(
        store=store, embedder=embedder, retriever=HybridRetriever(store, embedder)
    )
