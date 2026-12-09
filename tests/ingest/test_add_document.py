from pathlib import Path

import pytest

from riskagent.guards.injection import InjectionScanner
from riskagent.ingest.documents import (
    DocumentError,
    add_document,
    detect_kind,
    validate_filename,
)
from riskagent.ingest.service import IngestService
from riskagent.retrieval.embeddings import HashingEmbedder
from riskagent.retrieval.memory_store import InMemoryChunkStore
from tests.ingest.annex import C_04, POL_02_V1, POL_05, POL_08


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return tmp_path  # folders are created on demand


@pytest.fixture
def service() -> IngestService:
    return IngestService(InMemoryChunkStore(), HashingEmbedder(64), InjectionScanner())


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (POL_05, "policy"),
        (POL_02_V1, "policy"),
        (C_04, "contract"),
        ("---\nid: X\n---\n", "policy"),
    ],
)
def test_kind_is_detected_from_content(text: str, kind: str) -> None:
    assert detect_kind("whatever.txt", text) == kind


def test_undetectable_kind_gives_a_helpful_error() -> None:
    with pytest.raises(DocumentError, match="policy or a contract"):
        detect_kind("x.txt", "hola mundo")


@pytest.mark.parametrize(
    "name",
    ["../x.md", "a/b.md", "a\\b.md", "..\\x.txt", "x.exe", "x", "", ".md.", "C:x.md", "a..b.md"],
)
def test_bad_filenames_are_rejected(name: str) -> None:
    with pytest.raises(DocumentError):
        validate_filename(name)


@pytest.mark.parametrize("name", ["POL-08.txt", "C-04.md", "Política 8.txt", "c_04.TXT"])
def test_good_filenames_are_accepted(name: str) -> None:
    assert validate_filename(name) == name


def test_add_policy_writes_indexes_and_summarises(data: Path, service: IngestService) -> None:
    result = add_document(data, "POL-08.txt", POL_08, None, lambda: service.ingest_dir(data))
    assert (data / "policies" / "POL-08.txt").read_text(encoding="utf-8") == POL_08
    assert result.source == "policies/POL-08.txt"
    assert result.replaced is False
    assert result.summary is not None
    assert (result.summary.doc_id, result.summary.version, result.summary.chunks) == (
        "POL-08",
        1,
        2,
    )
    assert "POL-08 version 1" in result.summary.describe()
    assert result.report.indexed == ["policies/POL-08.txt"]


def test_add_contract_goes_to_the_contracts_folder(data: Path, service: IngestService) -> None:
    result = add_document(data, "nuevo.txt", C_04, None, lambda: service.ingest_dir(data))
    assert result.source == "contracts/nuevo.txt"
    assert result.summary is not None and result.summary.doc_id == "C-04"


def test_invalid_document_leaves_nothing_behind(data: Path, service: IngestService) -> None:
    with pytest.raises(DocumentError, match="Severidad"):
        add_document(
            data, "POL-09.txt", POL_05.replace("Severidad: media", ""), "policy",
            lambda: service.ingest_dir(data),
        )  # fmt: skip
    assert not (data / "policies" / "POL-09.txt").exists()


def test_document_rejected_by_the_ingest_is_rolled_back(data: Path, service: IngestService) -> None:
    add_document(data, "POL-08.txt", POL_08, None, lambda: service.ingest_dir(data))
    with pytest.raises(DocumentError, match="duplicate policy POL-08"):
        add_document(data, "POL-08-bis.txt", POL_08, None, lambda: service.ingest_dir(data))
    assert not (data / "policies" / "POL-08-bis.txt").exists()


def test_replacing_a_file_that_becomes_invalid_restores_the_old_content(
    data: Path, service: IngestService
) -> None:
    add_document(data, "POL-08.txt", POL_08, None, lambda: service.ingest_dir(data))
    # valid on its own, but a clash with another file's id/version is only seen by the ingest
    add_document(data, "POL-09.txt", POL_08.replace("POL-08", "POL-09"), None,
                 lambda: service.ingest_dir(data))  # fmt: skip
    with pytest.raises(DocumentError, match="duplicate"):
        add_document(data, "POL-09.txt", POL_08, None, lambda: service.ingest_dir(data))
    assert "POL-09" in (data / "policies" / "POL-09.txt").read_text(encoding="utf-8")


def test_oversized_document_is_rejected(data: Path, service: IngestService) -> None:
    with pytest.raises(DocumentError, match="larger"):
        add_document(data, "big.txt", "x" * 600_000, "contract", lambda: service.ingest_dir(data))
