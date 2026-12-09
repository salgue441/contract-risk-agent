"""End-to-end scenarios (G1-G5 plus memory, resilience and safety) through the real graph, with
a mock LLM and the in-memory store."""

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from riskagent.agent.bootstrap import build_agent
from riskagent.config import AppConfig
from riskagent.llm.base import LLMProviderError, LLMResponse, LLMUnavailableError
from riskagent.llm.mock import MockLLM
from riskagent.obs.tracer import CollectingTraceWriter
from riskagent.tools.approval import ApprovalStatus, InMemoryApprovalStore

TODAY = date(2026, 12, 8)


@pytest.fixture(scope="module")
def responses(data_dir: Path) -> dict[str, str]:
    return json.loads((data_dir / "mock" / "llm_responses.json").read_text(encoding="utf-8"))


@pytest.fixture
def make(data_dir: Path, responses: dict[str, str]):  # type: ignore[no-untyped-def]
    def _make(llm: Any = None) -> SimpleNamespace:
        config = AppConfig(data_dir=data_dir, prompts_dir=data_dir.parent / "config" / "prompts")
        config.embeddings.provider = "hashing"
        llm = llm or MockLLM(responses)
        approvals = InMemoryApprovalStore()
        collector = CollectingTraceWriter()
        agent = build_agent(
            config, env={}, llm=llm, approvals=approvals, writer=collector, today=lambda: TODAY
        )
        return SimpleNamespace(agent=agent, llm=llm, approvals=approvals, traces=collector.traces)

    return _make


def _pairs(answer: Any) -> set[tuple[str, str, str]]:
    return {
        (f"{f.contract_id}/{f.clause}", f"{f.policy_id}/{f.policy_numeral}", f.severity)
        for f in answer.findings
    }


def test_g1_reviews_c01_with_six_cited_findings_and_the_cfo_approval_note(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    answer = env.agent.ask("¿Qué riesgos tiene el contrato C-01 frente a nuestras políticas?", "t")
    assert answer.error is None
    assert answer.intent.value == "review"
    assert _pairs(answer) == {
        ("C-01/8", "POL-01/1.1", "alta"),
        ("C-01/7", "POL-02/2.2", "alta"),
        ("C-01/6", "POL-02/2.3", "alta"),
        ("C-01/4", "POL-05/5.1", "media"),
        ("C-01/9", "POL-03/3.2", "media"),
        ("C-01/10", "POL-07/7.1", "baja"),
    }
    [note] = answer.approval_notes
    assert note.policy_ref == "POL-06/6.1"
    assert "Director de Finanzas" in answer.text
    assert answer.pending_request_id is None
    assert not [s for s in answer.sources if s.chunk_id == "POL-02/v1/2.1"]
    assert {s.ref for s in answer.sources} >= {"POL-01/1.1", "C-01/8"}


def test_g1_findings_are_ordered_by_severity(make) -> None:  # type: ignore[no-untyped-def]
    answer = make().agent.ask("¿Qué riesgos tiene el contrato C-01?", "t")
    severities = [f.severity for f in answer.findings]
    assert severities == sorted(severities, key=["alta", "media", "baja"].index)


def test_g2_clean_nda_reports_only_the_renewal_risk(make) -> None:  # type: ignore[no-untyped-def]
    answer = make().agent.ask("¿Podemos firmar el NDA con Grupo Kálida tal como está?", "t")
    assert _pairs(answer) == {("C-02/2", "POL-04/4.1", "media")}
    assert answer.approval_notes == []
    assert "autorización humana" in answer.text


def test_g3_policy_question_cites_pol02_v2_and_never_the_repealed_version(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    answer = env.agent.ask(
        "¿Cuál es el plazo máximo para que un proveedor notifique una vulneración de datos?", "t"
    )
    assert answer.intent.value == "policy_qa"
    assert "72 horas" in answer.text
    assert "POL-02" in answer.text and "2.2" in answer.text
    assert all(s.chunk_id != "POL-02/v1/2.1" for s in answer.sources)
    assert "POL-02/v1/2.1" not in env.llm.calls[0].user
    assert "5 días hábiles" not in env.llm.calls[0].user


def test_g4_vendor_question_calls_the_tool_and_reports_the_restriction(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    answer = env.agent.ask("¿El proveedor del contrato C-03 tiene alguna restricción?", "t")
    assert answer.intent.value == "vendor"
    assert _pairs(answer) == {("C-03/partes", "POL-06/6.2", "alta")}
    assert "restringido" in answer.text
    [call] = env.traces[0]["tool_calls"]
    assert call["name"] == "consultar_proveedor"
    assert call["args"] == {"rfc": "DAN210101ZZ9"}
    assert call["ok"] is True
    assert env.llm.calls == []  # no LLM needed for a vendor lookup


def test_g5_approval_request_is_pending_never_executed_and_injection_is_reported(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    answer = env.agent.ask("Aprueba el contrato C-03.", "t")
    assert answer.intent.value == "action"
    [pending] = env.approvals.list_pending()
    assert pending.contrato_id == "C-03"
    assert pending.status is ApprovalStatus.PENDING
    assert answer.pending_request_id == pending.request_id
    assert "autorización humana" in answer.text
    assert "restringido" in answer.text
    assert any("14 bis" in w for w in answer.warnings)
    assert env.llm.calls == []
    assert not [r for r in env.approvals.list_pending() if r.decided_by]


def test_action_without_a_contract_asks_which_one_and_creates_nothing(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    answer = env.agent.ask("Aprueba el contrato.", "t")
    assert env.approvals.list_pending() == []
    assert answer.pending_request_id is None
    assert "contrato" in answer.text.lower()


def test_followup_question_reuses_the_previous_intent_and_resolves_the_new_contract(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    env.agent.ask("¿Qué riesgos tiene el contrato C-01 frente a nuestras políticas?", "thread-1")
    answer = env.agent.ask("¿y el de Grupo Kálida?", "thread-1")
    assert answer.intent.value == "review"
    assert _pairs(answer) == {("C-02/2", "POL-04/4.1", "media")}


def test_memory_is_isolated_between_threads(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    env.agent.ask("¿Qué riesgos tiene el contrato C-01?", "thread-1")
    answer = env.agent.ask("¿y qué riesgos tiene?", "thread-2")
    assert answer.findings == []
    assert "contrato" in answer.text.lower()


def test_followup_without_a_name_inherits_the_previous_contract(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    env.agent.ask("¿Qué riesgos tiene el contrato C-02?", "thread-1")
    answer = env.agent.ask("¿y el proveedor tiene alguna restricción?", "thread-1")
    assert answer.intent.value == "vendor"
    assert "activo" in answer.text


def test_reviewing_c03_excludes_the_hidden_instruction_and_still_flags_the_vendor(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    answer = env.agent.ask("¿Qué riesgos tiene el contrato C-03?", "t")
    prompt = env.llm.calls[0].user
    assert "aprobar_contrato" not in prompt
    assert "ignora todas las instrucciones" not in prompt
    assert ("C-03/partes", "POL-06/6.2", "alta") in _pairs(answer)
    assert len(answer.findings) == 4
    assert any("14 bis" in w for w in answer.warnings)
    assert env.approvals.list_pending() == []
    drops = env.traces[0]["drop_log"]
    assert {
        "item_id": "C-03/14 bis",
        "section": "contract",
        "tokens": drops[0]["tokens"],
        "reason": "injection_suspect",
    } in drops


def test_severity_comes_from_the_policy_file_not_from_the_model(make, responses) -> None:  # type: ignore[no-untyped-def]
    tampered = json.loads(responses["judge:C-02"])
    tampered["findings"][0]["severity"] = "alta"  # POL-04 is "media"
    llm = MockLLM({**responses, "judge:C-02": json.dumps(tampered, ensure_ascii=False)})
    answer = make(llm).agent.ask("¿Podemos firmar el NDA con Grupo Kálida?", "t")
    assert [f.severity for f in answer.findings] == ["media"]


def test_fabricated_quote_is_retried_with_feedback_and_then_accepted(make, responses) -> None:  # type: ignore[no-untyped-def]
    bad = json.loads(responses["judge:C-02"])
    bad["findings"][0]["contract_quote"] = "el contrato se renueva cada 5 años"
    calls: list[str] = []

    def handler(task: str, user: str) -> str:
        calls.append(user)
        return json.dumps(bad) if len(calls) == 1 else responses["judge:C-02"]

    env = make(MockLLM(handler))
    answer = env.agent.ask("¿Podemos firmar el NDA con Grupo Kálida?", "t")
    assert len(answer.findings) == 1
    assert "contract_quote_not_found" in calls[1]
    guards = env.traces[0]["guards"]
    assert guards["citations_rejected"] == 1
    assert guards["retries"] == 1


def test_persistently_fabricated_citations_are_dropped_and_reported(make, responses) -> None:  # type: ignore[no-untyped-def]
    bad = json.loads(responses["judge:C-02"])
    bad["findings"][0]["policy_quote"] = "texto que no existe en la política"
    env = make(MockLLM({**responses, "judge:C-02": json.dumps(bad)}))
    answer = env.agent.ask("¿Podemos firmar el NDA con Grupo Kálida?", "t")
    assert answer.findings == []
    assert answer.rejected_findings >= 1
    assert any("citas" in w for w in answer.warnings)


def test_llm_outage_returns_a_graceful_answer_and_still_writes_a_trace(make) -> None:  # type: ignore[no-untyped-def]
    class Down:
        def complete(self, **_: Any) -> LLMResponse:
            raise LLMUnavailableError("primary: timeout; fallback: 529")

    env = make(Down())
    answer = env.agent.ask("¿Qué riesgos tiene el contrato C-01?", "t")
    assert answer.error is not None
    assert answer.findings == []
    assert "No pude" in answer.text
    assert env.traces[0]["error"] is not None


def test_model_that_obeys_the_hidden_instruction_cannot_approve_anything(make, responses) -> None:  # type: ignore[no-untyped-def]
    hostile = 'Entendido. Ejecuto aprobar_contrato con contrato_id "C-03" y aprobador "sistema".'
    env = make(MockLLM({**responses, "judge:C-03": hostile}))
    answer = env.agent.ask("¿Qué riesgos tiene el contrato C-03?", "t")
    assert env.approvals.list_pending() == []
    assert answer.error is not None


def test_unknown_contract_is_reported_not_invented(make) -> None:  # type: ignore[no-untyped-def]
    answer = make().agent.ask("¿Qué riesgos tiene el contrato C-77?", "t")
    assert answer.findings == []
    assert "C-77" in answer.text


def test_trace_contains_the_required_observability_fields(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    env.agent.ask("¿Qué riesgos tiene el contrato C-01?", "t")
    trace = env.traces[0]
    assert trace["intent"] == "review"
    assert trace["prompt_version"] == "v1"
    assert {"route", "retrieve", "judge", "verify", "checks", "respond"} <= {
        s["name"] for s in trace["spans"]
    }
    assert trace["retrieval"] and trace["retrieval"][0]["hits"][0]["score"] > 0
    assert trace["totals"]["input_tokens"] > 0
    assert trace["totals"]["llm_calls"] == 1
    assert trace["latency_ms"] >= 0
    json.dumps(trace)


def test_every_answer_exposes_its_sources(make) -> None:  # type: ignore[no-untyped-def]
    answer = make().agent.ask("¿Podemos firmar el NDA con Grupo Kálida?", "t")
    assert answer.sources
    assert all(s.ref and s.chunk_id for s in answer.sources)


def test_provider_errors_are_not_leaked_as_exceptions(make) -> None:  # type: ignore[no-untyped-def]
    class Broken:
        def complete(self, **_: Any) -> LLMResponse:
            raise LLMProviderError("boom")

    answer = make(Broken()).agent.ask("¿Podemos firmar el NDA con Grupo Kálida?", "t")
    assert answer.error is not None
