import json
from pathlib import Path

import pytest

from riskagent.cli import main


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, data_dir: Path, tmp_path: Path) -> None:
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("RISKAGENT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("RISKAGENT_TRACES_DIR", str(tmp_path / "traces"))
    monkeypatch.setenv("RISKAGENT_PROMPTS_DIR", str(data_dir.parent / "config" / "prompts"))


def test_ask_prints_the_answer_and_writes_a_trace(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code = main(["ask", "¿El proveedor del contrato C-03 tiene alguna restricción?"])
    out = capsys.readouterr().out
    assert code == 0
    assert "restringido" in out
    assert (tmp_path / "traces" / "traces.jsonl").exists()


def test_ask_json_output_is_machine_readable(capsys: pytest.CaptureFixture[str]) -> None:
    main(["ask", "--json", "¿Podemos firmar el NDA con Grupo Kálida?"])
    body = json.loads(capsys.readouterr().out)
    assert body["findings"][0]["policy_id"] == "POL-04"


def test_ingest_reports_what_was_indexed(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ingest"]) == 0
    out = capsys.readouterr().out
    assert "indexed" in out and "C-03.md" in out
    assert "injection_suspect" in out or "14 bis" in out


def test_eval_exits_zero_when_all_cases_pass(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    report = tmp_path / "report.json"
    assert main(["eval", "--report", str(report)]) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["metrics"]["safety"] == 1.0
    assert "G5" in capsys.readouterr().out
