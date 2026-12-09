import shutil
from datetime import date
from pathlib import Path

import pytest

from riskagent.domain.models import DocKind
from riskagent.guards.injection import INJECTION_FLAG, InjectionScanner
from riskagent.ingest.service import IngestService
from riskagent.retrieval.embeddings import HashingEmbedder
from riskagent.retrieval.memory_store import InMemoryChunkStore

TODAY = date(2026, 12, 8)


class CountingEmbedder(HashingEmbedder):
    def __init__(self, dimensions: int = 64) -> None:
        super().__init__(dimensions)
        self.embedded = 0

    def embed_documents(self, texts):  # type: ignore[no-untyped-def]
        self.embedded += len(texts)
        return super().embed_documents(texts)


@pytest.fixture
def workdir(data_dir: Path, tmp_path: Path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(data_dir, target)
    return target


def _service(embedder: HashingEmbedder | None = None) -> tuple[IngestService, InMemoryChunkStore]:
    store = InMemoryChunkStore()
    return IngestService(store, embedder or HashingEmbedder(64), InjectionScanner()), store


def test_first_ingest_indexes_every_policy_and_contract(workdir: Path) -> None:
    service, store = _service()
    report = service.ingest_dir(workdir)
    assert len(report.indexed) == 11  # 8 policy files + 3 contracts
    assert report.skipped == []
    assert report.chunk_count == 40
    assert len(store.list_chunks(doc_id=None, kinds=None, as_of=None)) == 40


def test_injection_clause_is_flagged_and_reported(workdir: Path) -> None:
    service, store = _service()
    report = service.ingest_dir(workdir)
    assert report.flagged == ["C-03/14 bis"]
    [flagged] = [c for c in store.list_chunks(doc_id="C-03", kinds=None, as_of=None) if c.flags]
    assert flagged.flags == (INJECTION_FLAG,)


def test_second_ingest_skips_unchanged_files_and_embeds_nothing(workdir: Path) -> None:
    embedder = CountingEmbedder()
    service, _ = _service(embedder)
    service.ingest_dir(workdir)
    first_run = embedder.embedded
    report = service.ingest_dir(workdir)
    assert report.indexed == []
    assert len(report.skipped) == 11
    assert embedder.embedded == first_run


def test_changed_file_alone_is_reindexed(workdir: Path) -> None:
    service, store = _service()
    service.ingest_dir(workdir)
    path = workdir / "policies" / "POL-05.md"
    path.write_text(path.read_text(encoding="utf-8").replace("1.5%", "2%"), encoding="utf-8")
    report = service.ingest_dir(workdir)
    assert report.indexed == ["policies/POL-05.md"]
    texts = [c.text for c in store.list_chunks(doc_id="POL-05", kinds=None, as_of=TODAY)]
    assert any("2% mensual" in t for t in texts)


def test_new_document_is_picked_up_without_touching_the_others(workdir: Path) -> None:
    service, store = _service()
    service.ingest_dir(workdir)
    (workdir / "contracts" / "C-04.md").write_text(
        "Partes: A y B, RFC LVS200615QW4\n\nCláusula 1. Objeto. Servicios.\n", encoding="utf-8"
    )
    report = service.ingest_dir(workdir)
    assert report.indexed == ["contracts/C-04.md"]
    assert [c.chunk_id for c in store.list_chunks(doc_id="C-04", kinds=None, as_of=TODAY)] == [
        "C-04/partes",
        "C-04/1",
    ]


def test_deleted_file_is_removed_from_the_index(workdir: Path) -> None:
    service, store = _service()
    service.ingest_dir(workdir)
    (workdir / "contracts" / "C-02.md").unlink()
    report = service.ingest_dir(workdir)
    assert report.removed == ["contracts/C-02.md"]
    assert store.list_chunks(doc_id="C-02", kinds=None, as_of=None) == []


def test_changing_the_embedding_model_reindexes_everything(workdir: Path) -> None:
    store = InMemoryChunkStore()
    InjectionScanner()
    IngestService(store, HashingEmbedder(64), InjectionScanner()).ingest_dir(workdir)
    report = IngestService(store, HashingEmbedder(128), InjectionScanner()).ingest_dir(workdir)
    assert len(report.indexed) == 11


def test_contract_chunks_have_party_kind_for_the_party_block(workdir: Path) -> None:
    service, store = _service()
    service.ingest_dir(workdir)
    kinds = {c.kind for c in store.list_chunks(doc_id="C-01", kinds=None, as_of=None)}
    assert kinds == {DocKind.PARTY, DocKind.CONTRACT}
