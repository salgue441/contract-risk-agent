"""End-to-end scenarios (G1-G5 plus memory, resilience and safety) through the real graph, with
a mock LLM and the in-memory store."""

import json
import re
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from riskagent.agent.bootstrap import build_agent
from riskagent.config import AppConfig
from riskagent.llm.base import LLMProviderError, LLMResponse, LLMUnavailableError
from riskagent.llm.mock import MOCK_DEFAULTS, MockLLM
from riskagent.obs.tracer import CollectingTraceWriter
from riskagent.tools.approval import ApprovalStatus, InMemoryApprovalStore

TODAY = date(2026, 12, 8)


@pytest.fixture(scope="module")
def responses(data_dir: Path) -> dict[str, str]:
    return json.loads((data_dir / "mock" / "llm_responses.json").read_text(encoding="utf-8"))


@pytest.fixture
def make(data_dir: Path, responses: dict[str, str]):  # type: ignore[no-untyped-def]
    def _make(
        llm: Any = None, mode: str = "clause", top_k: int | None = None, confirm: bool = False
    ) -> SimpleNamespace:
        config = AppConfig(data_dir=data_dir, prompts_dir=data_dir.parent / "config" / "prompts")
        config.review.mode = mode  # type: ignore[assignment]
        config.review.confirm_findings = confirm
        if top_k is not None:
            config.retrieval.top_k_policies = top_k
        config.embeddings.provider = "hashing"
        llm = llm or MockLLM(responses, defaults=MOCK_DEFAULTS)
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
    prompts = " ".join(call.user for call in env.llm.calls)
    assert "aprobar_contrato" not in prompts
    assert "ignora todas las instrucciones" not in prompts
    assert "judge:C-03/14 bis" not in [call.task for call in env.llm.calls]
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
    tampered = json.loads(responses["judge:C-02/2"])
    tampered["findings"][0]["severity"] = "alta"  # POL-04 is "media"
    llm = MockLLM(
        {**responses, "judge:C-02/2": json.dumps(tampered, ensure_ascii=False)},
        defaults=MOCK_DEFAULTS,
    )
    answer = make(llm).agent.ask("¿Podemos firmar el NDA con Grupo Kálida?", "t")
    assert [f.severity for f in answer.findings] == ["media"]


def _fabricated_quote_handler(responses: dict[str, str], calls: list[tuple[str, str]]):  # type: ignore[no-untyped-def]
    bad = json.loads(responses["judge:C-02/2"])
    bad["findings"][0]["contract_quote"] = "el contrato se renueva cada 5 años"

    def handler(task: str, user: str) -> str:
        calls.append((task, user))
        if task == "judge:C-02/2":
            first = sum(1 for t, _ in calls if t == task) == 1
            return json.dumps(bad) if first else responses[task]
        return '{"findings": []}'

    return handler


def test_fabricated_quote_is_retried_with_feedback_and_then_accepted(make, responses) -> None:  # type: ignore[no-untyped-def]
    calls: list[tuple[str, str]] = []
    env = make(MockLLM(_fabricated_quote_handler(responses, calls)))
    answer = env.agent.ask("¿Podemos firmar el NDA con Grupo Kálida?", "t")
    assert len(answer.findings) == 1
    guards = env.traces[0]["guards"]
    assert guards["citations_rejected"] == 1
    assert guards["retries"] == 1
    # The retry reaches only the clause whose finding was rejected, and carries the reason.
    first_pass, retry = calls[:6], calls[6:]
    assert [t for t, _ in first_pass] == [f"judge:C-02/{n}" for n in range(1, 7)]
    assert [t for t, _ in retry] == ["judge:C-02/2"]
    assert "contract_quote_not_found" in retry[0][1]
    assert not any("Correcciones" in user for _, user in first_pass)


def test_contract_mode_retry_feedback_goes_to_the_contract_call(make, responses) -> None:  # type: ignore[no-untyped-def]
    calls: list[tuple[str, str]] = []
    bad = json.loads(responses["judge:C-02/2"])
    bad["findings"][0]["contract_quote"] = "el contrato se renueva cada 5 años"

    def handler(task: str, user: str) -> str:
        calls.append((task, user))
        return json.dumps(bad) if len(calls) == 1 else responses["judge:C-02/2"]

    answer = make(MockLLM(handler), mode="contract").agent.ask(
        "¿Qué riesgos tiene el contrato C-02?", "t"
    )
    assert [t for t, _ in calls] == ["judge:C-02", "judge:C-02"]
    assert "contract_quote_not_found" in calls[1][1]
    assert len(answer.findings) == 1


def test_findings_accepted_before_a_retry_are_kept(make, responses) -> None:  # type: ignore[no-untyped-def]
    calls: list[tuple[str, str]] = []
    bad = json.loads(responses["judge:C-03/3"])
    bad["findings"][0]["contract_quote"] = "texto inventado"

    def handler(task: str, user: str) -> str:
        calls.append((task, user))
        if task == "judge:C-03/3" and sum(1 for t, _ in calls if t == task) == 1:
            return json.dumps(bad)
        return responses.get(task, '{"findings": []}')

    answer = make(MockLLM(handler)).agent.ask("¿Qué riesgos tiene el contrato C-03?", "t")
    assert {(f.clause, f.policy_numeral) for f in answer.findings} >= {("3", "5.2"), ("4", "1.2")}
    assert [t for t, _ in calls].count("judge:C-03/4") == 1  # not judged again


def test_persistently_fabricated_citations_are_dropped_and_reported(make, responses) -> None:  # type: ignore[no-untyped-def]
    bad = json.loads(responses["judge:C-02/2"])
    bad["findings"][0]["policy_quote"] = "texto que no existe en la política"
    env = make(MockLLM({**responses, "judge:C-02/2": json.dumps(bad)}, defaults=MOCK_DEFAULTS))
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
    env = make(MockLLM(lambda task, user: hostile))
    answer = env.agent.ask("¿Qué riesgos tiene el contrato C-03?", "t")
    assert env.approvals.list_pending() == []
    assert answer.error is not None


def test_clause_mode_makes_one_call_per_reviewable_clause_with_only_its_policies(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    env.agent.ask("¿Qué riesgos tiene el contrato C-01?", "t")
    trace = env.traces[0]
    tasks = [c.task for c in env.llm.calls]
    assert tasks == [f"judge:C-01/{n}" for n in range(1, 11)]
    assert [u["task"] for u in trace["llm_calls"]] == tasks
    retrieved = {r["query"]: {h["chunk_id"] for h in r["hits"]} for r in trace["retrieval"]}
    for call in env.llm.calls:
        clause_id = call.task.removeprefix("judge:")
        sent = set(re.findall(r'<document id="([^"]+)"', call.user))
        assert sent == {clause_id} | retrieved[clause_id]  # this clause + its policies only
    judge_span = next(s for s in trace["spans"] if s["name"] == "judge")
    assert judge_span["mode"] == "clause"
    assert judge_span["context_tokens:C-01/4"] > 0


def test_flagged_clause_is_never_sent_and_is_logged_as_a_drop(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    env.agent.ask("¿Qué riesgos tiene el contrato C-03?", "t")
    assert [c.task for c in env.llm.calls] == [f"judge:C-03/{n}" for n in range(1, 7)]
    assert env.traces[0]["guards"]["injection_flagged"] == ["C-03/14 bis"]


def test_clause_without_retrieved_policies_is_skipped(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    env.agent.ask("¿Qué riesgos tiene el contrato C-02?", "t")
    assert len(env.llm.calls) == 6
    # Retrieval finds nothing for any clause: no model call is made, and that is not a failure.
    none = make(top_k=0)
    answer = none.agent.ask("¿Qué riesgos tiene el contrato C-02?", "t")
    assert none.llm.calls == []
    assert answer.error is None and not answer.incomplete


def test_a_failing_clause_keeps_the_other_findings_and_says_the_review_is_incomplete(  # type: ignore[no-untyped-def]
    make, responses
) -> None:
    def handler(task: str, user: str) -> str:
        if task == "judge:C-01/8":
            return "no es JSON"
        return responses.get(task, '{"findings": []}')

    env = make(MockLLM(handler))
    answer = env.agent.ask("¿Qué riesgos tiene el contrato C-01?", "t")
    pairs = _pairs(answer)
    assert len(pairs) == 5 and ("C-01/8", "POL-01/1.1", "alta") not in pairs
    assert answer.error is None
    assert answer.incomplete is True
    assert answer.failed_clauses == ["C-01/8"]
    assert "REVISIÓN INCOMPLETA" in answer.text and "C-01 cláusula 8" in answer.text
    assert "no pude analizar" in answer.text
    assert "invalid_model_output" in env.traces[0]["error"] or "C-01/8" in env.traces[0]["error"]
    # the invalid answer was retried once by the structured-output helper, then given up on
    assert [c.task for c in env.llm.calls].count("judge:C-01/8") == 2


def test_a_review_with_no_findings_and_a_failed_clause_is_not_reported_as_clean(  # type: ignore[no-untyped-def]
    make,
) -> None:
    def handler(task: str, user: str) -> str:
        if task == "judge:C-02/3":
            raise LLMProviderError("boom")
        return '{"findings": []}'

    answer = make(MockLLM(handler)).agent.ask("¿Qué riesgos tiene el contrato C-02?", "t")
    assert answer.findings == [] and answer.incomplete
    assert "no encontré incumplimientos verificables" not in answer.text
    assert "incompleta" in answer.text


def test_contract_mode_still_judges_the_whole_contract_in_one_call(make, responses) -> None:  # type: ignore[no-untyped-def]
    def handler(task: str, user: str) -> str:
        assert task == "judge:C-01"
        merged = [
            f
            for key, text in responses.items()
            if key.startswith("judge:C-01/")
            for f in json.loads(text)["findings"]
        ]
        return json.dumps({"findings": merged})

    env = make(MockLLM(handler), mode="contract")
    answer = env.agent.ask("¿Qué riesgos tiene el contrato C-01?", "t")
    assert len(answer.findings) == 6
    assert len(env.llm.calls) == 1
    assert '<document id="C-01/10">' in env.llm.calls[0].user
    span = next(s for s in env.traces[0]["spans"] if s["name"] == "judge")
    assert span["mode"] == "contract"


def test_unknown_contract_is_reported_not_invented(make) -> None:  # type: ignore[no-untyped-def]
    answer = make().agent.ask("¿Qué riesgos tiene el contrato C-77?", "t")
    assert answer.findings == []
    assert "C-77" in answer.text


def test_trace_contains_the_required_observability_fields(make) -> None:  # type: ignore[no-untyped-def]
    env = make()
    env.agent.ask("¿Qué riesgos tiene el contrato C-01?", "t")
    trace = env.traces[0]
    assert trace["intent"] == "review"
    assert trace["prompt_version"] == "v2"
    assert {"route", "retrieve", "judge", "verify", "checks", "respond"} <= {
        s["name"] for s in trace["spans"]
    }
    assert trace["retrieval"] and trace["retrieval"][0]["hits"][0]["score"] > 0
    assert trace["totals"]["input_tokens"] > 0
    assert trace["totals"]["llm_calls"] == 10  # one call per clause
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


def test_unconfirmed_findings_are_dropped_and_traced_and_confirmations_are_counted(  # type: ignore[no-untyped-def]
    make, responses
) -> None:
    def handler(task: str, user: str) -> str:
        if task.startswith("confirm:"):
            return json.dumps({"comparacion": "x", "incumple": task != "confirm:C-01/4"})
        return responses.get(task, '{"findings": []}')

    env = make(MockLLM(handler), confirm=True)
    answer = env.agent.ask("¿Qué riesgos tiene el contrato C-01?", "t")
    assert ("C-01/4", "POL-05/5.1", "media") not in _pairs(answer)
    assert len(answer.findings) == 5
    tasks = [u["task"] for u in env.traces[0]["llm_calls"]]
    # one per proposed finding whose policy was retrieved for the clause (the offline hashing
    # retriever does not surface 2.3 for clause 6, so that one is left to the verifier)
    assert len([t for t in tasks if t.startswith("confirm:")]) == 5
    span = next(s for s in env.traces[0]["spans"] if s["name"] == "judge")
    assert span["unconfirmed:C-01/4"] == ["POL-05/5.1"]
