"""Discovery, supersession, incremental re-indexing and error isolation of the ingest service."""

from datetime import date
from pathlib import Path

import pytest

from riskagent.guards.injection import InjectionScanner
from riskagent.ingest.service import IngestService
from riskagent.retrieval.embeddings import HashingEmbedder
from riskagent.retrieval.memory_store import InMemoryChunkStore
from tests.ingest.annex import C_02, C_04, POL_02_V1, POL_02_V2, POL_05, POL_05_V2, POL_08


@pytest.fixture
def data(tmp_path: Path) -> Path:
    (tmp_path / "policies").mkdir()
    (tmp_path / "contracts").mkdir()
    return tmp_path


def _service() -> tuple[IngestService, InMemoryChunkStore]:
    store = InMemoryChunkStore()
    return IngestService(store, HashingEmbedder(64), InjectionScanner()), store


def _write(data: Path, rel: str, text: str) -> Path:
    path = data / rel
    path.write_text(text, encoding="utf-8")
    return path


def _policy_chunks(store: InMemoryChunkStore, doc_id: str, version: int):  # type: ignore[no-untyped-def]
    return [
        c for c in store.list_chunks(doc_id=doc_id, kinds=None, as_of=None) if c.version == version
    ]


def test_txt_and_md_files_are_both_discovered(data: Path) -> None:
    _write(data, "policies/POL-05.txt", POL_05)
    _write(data, "contracts/C-02.txt", C_02)
    _write(data, "contracts/notes.pdf", "ignored")
    _write(data, "policies/README.md", "# not a policy")
    report = _service()[0].ingest_dir(data)
    assert report.errors == {}
    assert report.indexed == ["contracts/C-02.txt", "policies/POL-05.txt"]


def test_repealed_and_current_versions_in_the_annex_format(data: Path) -> None:
    _write(data, "policies/POL-02-v1.txt", POL_02_V1)
    _write(data, "policies/POL-02.txt", POL_02_V2)
    service, store = _service()
    assert service.ingest_dir(data).errors == {}
    today = [
        c.chunk_id for c in store.list_chunks(doc_id="POL-02", kinds=None, as_of=date(2026, 12, 8))
    ]
    assert today == ["POL-02/v2/2.1"]
    old = [
        c.chunk_id for c in store.list_chunks(doc_id="POL-02", kinds=None, as_of=date(2025, 1, 1))
    ]
    assert old == ["POL-02/v1/2.1"]


def test_older_version_without_end_date_stops_when_the_newer_starts(data: Path) -> None:
    _write(data, "policies/POL-05.txt", POL_05)
    _write(data, "policies/POL-05-v2.txt", POL_05_V2)
    service, store = _service()
    report = service.ingest_dir(data)
    assert {c.valid_to for c in _policy_chunks(store, "POL-05", 1)} == {date(2026, 3, 1)}
    assert {c.valid_to for c in _policy_chunks(store, "POL-05", 2)} == {None}
    assert report.documents["policies/POL-05.txt"].valid_to == date(2026, 3, 1)
    for as_of, expected in [(date(2026, 2, 28), 1), (date(2026, 3, 1), 2), (date(2030, 1, 1), 2)]:
        valid = store.list_chunks(doc_id="POL-05", kinds=None, as_of=as_of)
        assert {c.version for c in valid} == {expected}


def test_adding_a_newer_version_reindexes_the_old_file_without_it_changing(data: Path) -> None:
    old = _write(data, "policies/POL-05.txt", POL_05)
    service, store = _service()
    service.ingest_dir(data)
    assert {c.valid_to for c in _policy_chunks(store, "POL-05", 1)} == {None}
    before = old.read_bytes()

    _write(data, "policies/POL-05-v2.txt", POL_05_V2)
    report = service.ingest_dir(data)
    assert old.read_bytes() == before
    assert sorted(report.indexed) == ["policies/POL-05-v2.txt", "policies/POL-05.txt"]
    assert {c.valid_to for c in _policy_chunks(store, "POL-05", 1)} == {date(2026, 3, 1)}

    # a third run changes nothing
    again = service.ingest_dir(data)
    assert again.indexed == [] and len(again.skipped) == 2

    # removing the newer version lifts the derived end date again
    (data / "policies" / "POL-05-v2.txt").unlink()
    report = service.ingest_dir(data)
    assert report.indexed == ["policies/POL-05.txt"]
    assert {c.valid_to for c in _policy_chunks(store, "POL-05", 1)} == {None}


def test_explicit_end_date_is_never_overridden(data: Path) -> None:
    _write(data, "policies/POL-02-v1.txt", POL_02_V1)
    _write(data, "policies/POL-02.txt", POL_02_V2.replace("2026-01-15", "2027-01-01"))
    service, store = _service()
    service.ingest_dir(data)
    assert {c.valid_to for c in _policy_chunks(store, "POL-02", 1)} == {date(2026, 1, 15)}


def test_future_dated_policy_is_not_used_before_its_start(data: Path) -> None:
    _write(data, "policies/POL-08.txt", POL_08.replace("2025-01-01", "2027-06-01"))
    service, store = _service()
    service.ingest_dir(data)
    assert store.list_chunks(doc_id="POL-08", kinds=None, as_of=date(2026, 12, 8)) == []
    assert store.search_text("subcontratar", k=5, as_of=date(2026, 12, 8), kinds=None) == []
    assert len(store.list_chunks(doc_id="POL-08", kinds=None, as_of=date(2027, 6, 1))) == 2


def test_version_not_starting_after_the_old_one_is_reported_not_applied(data: Path) -> None:
    _write(data, "policies/POL-05.txt", POL_05)
    _write(data, "policies/POL-05-v2.txt", POL_05_V2.replace("2026-03-01", "2024-01-01"))
    report = _service()[0].ingest_dir(data)
    assert any("does not start after" in w for w in report.warnings)
    assert report.documents["policies/POL-05.txt"].valid_to is None


def test_one_malformed_file_does_not_block_the_others(data: Path) -> None:
    _write(data, "policies/POL-08.txt", POL_08)
    _write(data, "policies/broken.txt", "esto no es una politica")
    _write(data, "contracts/empty.txt", "Un contrato sin clausulas")
    (data / "contracts" / "latin1.txt").write_bytes("Cláusula".encode("latin-1"))
    _write(data, "contracts/C-04.txt", C_04)
    service, store = _service()
    report = service.ingest_dir(data)
    assert report.indexed == ["contracts/C-04.txt", "policies/POL-08.txt"]
    assert set(report.errors) == {
        "policies/broken.txt",
        "contracts/empty.txt",
        "contracts/latin1.txt",
    }
    assert "not a policy header" in report.errors["policies/broken.txt"]
    assert "policies/broken.txt" in report.errors["policies/broken.txt"]
    assert "Cláusula 1" in report.errors["contracts/empty.txt"]
    assert "UTF-8" in report.errors["contracts/latin1.txt"]
    assert store.list_chunks(doc_id="C-04", kinds=None, as_of=None)


def test_duplicate_policy_version_and_duplicate_contract_id_are_errors(data: Path) -> None:
    _write(data, "policies/POL-08.txt", POL_08)
    _write(data, "policies/POL-08-copia.txt", POL_08)
    _write(data, "contracts/C-04.txt", C_04)
    _write(data, "contracts/otro.txt", C_04)
    report = _service()[0].ingest_dir(data)
    assert report.indexed == ["contracts/C-04.txt", "policies/POL-08-copia.txt"]
    assert "duplicate policy POL-08 version 1" in report.errors["policies/POL-08.txt"]
    assert "duplicate contract C-04" in report.errors["contracts/otro.txt"]


def test_documents_summary_reports_chunks_and_policy_metadata(data: Path) -> None:
    _write(data, "policies/POL-05.txt", POL_05)
    _write(data, "contracts/C-04.txt", C_04)
    docs = _service()[0].ingest_dir(data).documents
    policy = docs["policies/POL-05.txt"]
    assert (policy.doc_id, policy.version, policy.chunks, policy.severity) == (
        "POL-05",
        1,
        2,
        "media",
    )
    assert docs["contracts/C-04.txt"].doc_id == "C-04"
    assert docs["contracts/C-04.txt"].chunks == 4  # partes + 3 clauses
