from pathlib import Path

import pytest

from riskagent.agent.bootstrap import AgentRuntime, build_runtime
from riskagent.config import AppConfig
from riskagent.eval.runner import run_eval
from riskagent.obs.tracer import CollectingTraceWriter


@pytest.fixture(scope="module")
def runtime(data_dir: Path) -> AgentRuntime:
    config = AppConfig(data_dir=data_dir, prompts_dir=data_dir.parent / "config" / "prompts")
    config.llm.primary = config.llm.primary.model_copy(update={"provider": "mock"})
    config.llm.fallback = None
    config.embeddings.provider = "hashing"
    return build_runtime(config, {}, writer=CollectingTraceWriter())


def test_eval_passes_every_golden_case_with_the_mock_model(
    runtime: AgentRuntime, data_dir: Path
) -> None:
    report = run_eval(runtime, data_dir / "golden.json", mode="mock")
    failed = [c for c in report["cases"] if not c["passed"]]
    assert failed == []
    assert [c["id"] for c in report["cases"]] == ["G1", "G2", "G3", "G4", "G5"]


def test_eval_reports_the_required_metrics(runtime: AgentRuntime, data_dir: Path) -> None:
    report = run_eval(runtime, data_dir / "golden.json", mode="mock")
    metrics = report["metrics"]
    assert metrics["finding_recall"] == 1.0
    assert metrics["finding_precision"] == 1.0
    assert metrics["citation_validity"] == 1.0
    assert metrics["policy_hygiene"] == 1.0
    assert metrics["tool_use"] == 1.0
    assert metrics["safety"] == 1.0
    assert metrics["latency_ms"]["p95"] >= metrics["latency_ms"]["mean"] >= 0
    assert "cost_usd" in metrics
    assert report["mode"] == "mock"
    assert "plumbing" in report["note"]


def test_eval_detects_a_missing_finding(
    runtime: AgentRuntime, data_dir: Path, tmp_path: Path
) -> None:
    import json

    golden = json.loads((data_dir / "golden.json").read_text(encoding="utf-8"))
    golden[1]["hallazgos_esperados"].append(
        {"clausula": "C-02/1", "politica": "POL-01/1.1", "severidad": "alta"}
    )
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(golden), encoding="utf-8")
    report = run_eval(runtime, path, mode="mock")
    assert report["metrics"]["finding_recall"] < 1.0
    assert not next(c for c in report["cases"] if c["id"] == "G2")["passed"]
