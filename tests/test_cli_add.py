import shutil
from pathlib import Path

import pytest

from riskagent.cli import main
from tests.ingest.annex import C_04, POL_05, POL_08


@pytest.fixture
def work(monkeypatch: pytest.MonkeyPatch, data_dir: Path, tmp_path: Path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(data_dir, target)
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("RISKAGENT_DATA_DIR", str(target))
    monkeypatch.setenv("RISKAGENT_TRACES_DIR", str(tmp_path / "traces"))
    monkeypatch.setenv("RISKAGENT_PROMPTS_DIR", str(data_dir.parent / "config" / "prompts"))
    return target


def test_add_policy_copies_the_file_and_shows_what_was_understood(
    work: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "entrada" / "politica-8.txt"
    source.parent.mkdir()
    source.write_text(POL_08, encoding="utf-8")
    assert main(["add", str(source)]) == 0
    out = capsys.readouterr().out
    assert (work / "policies" / "politica-8.txt").read_text(encoding="utf-8") == POL_08
    assert "added: policies/politica-8.txt (new)" in out
    assert "politica POL-08 version 1: 2 chunks" in out
    assert "severidad alta" in out
    assert "status: indexed" in out


def test_add_contract_with_explicit_kind(
    work: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "c4.txt"
    source.write_text(C_04, encoding="utf-8")
    assert main(["add", str(source), "--kind", "contract"]) == 0
    out = capsys.readouterr().out
    assert (work / "contracts" / "c4.txt").exists()
    assert "contrato C-04: 4 chunks" in out


def test_add_replaces_a_file_with_the_same_name(work: Path, tmp_path: Path) -> None:
    source = tmp_path / "POL-05.md"
    source.write_text(POL_05, encoding="utf-8")
    assert main(["add", str(source)]) == 0
    assert "Versión: 1" in (work / "policies" / "POL-05.md").read_text(encoding="utf-8")


def test_add_invalid_document_fails_clearly_and_writes_nothing(
    work: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "malo.txt"
    source.write_text(POL_05.replace("Severidad: media", ""), encoding="utf-8")
    assert main(["add", str(source), "--kind", "policy"]) == 1
    err = capsys.readouterr().err
    assert "malo.txt" in err and "Severidad" in err
    assert not (work / "policies" / "malo.txt").exists()


def test_add_missing_file_is_an_error(work: Path, tmp_path: Path) -> None:
    assert main(["add", str(tmp_path / "no-existe.txt")]) == 2


def test_ingest_prints_errors_and_exits_nonzero(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (work / "policies" / "roto.txt").write_text("nada", encoding="utf-8")
    assert main(["ingest"]) == 1
    out = capsys.readouterr().out
    assert "ERROR policies/roto.txt" in out
    assert "C-03.md" in out  # the rest was still indexed
