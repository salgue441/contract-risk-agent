import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from riskagent.agent.judge import ContractJudge, PolicyQAService
from riskagent.context.builder import ApproxTokenCounter, ContextBudgetError
from riskagent.domain.models import DocKind
from riskagent.llm.mock import MockLLM
from riskagent.llm.prompts import PromptLoader

TODAY = date(2026, 12, 8)


@pytest.fixture(scope="module")
def prompts(data_dir: Path) -> PromptLoader:
    return PromptLoader(data_dir.parent / "config" / "prompts", "v2")


@pytest.fixture(scope="module")
def mock_responses(data_dir: Path) -> dict[str, str]:
    """Canned per-clause answers plus, for whole-contract mode, one merged answer per contract."""
    responses: dict[str, str] = json.loads(
        (data_dir / "mock" / "llm_responses.json").read_text(encoding="utf-8")
    )
    merged: dict[str, list[object]] = {}
    for task, text in list(responses.items()):
        if task.startswith("judge:"):
            contract_id = task.removeprefix("judge:").split("/")[0]
            merged.setdefault(contract_id, []).extend(json.loads(text)["findings"])
    for contract_id, findings in merged.items():
        responses[f"judge:{contract_id}"] = json.dumps({"findings": findings})
    return responses


def _policies(ingested: SimpleNamespace):  # type: ignore[no-untyped-def]
    return ingested.retriever.retrieve(
        "responsabilidad plazo pago jurisdicción", as_of=TODAY, kinds={DocKind.POLICY}, top_k=6
    )


def _clauses(ingested: SimpleNamespace, doc_id: str):  # type: ignore[no-untyped-def]
    return ingested.store.list_chunks(doc_id=doc_id, kinds={DocKind.CONTRACT}, as_of=TODAY)


def _clause(ingested: SimpleNamespace, chunk_id: str):  # type: ignore[no-untyped-def]
    doc_id = chunk_id.split("/")[0]
    return next(c for c in _clauses(ingested, doc_id) if c.chunk_id == chunk_id)


def _judge(llm: MockLLM, prompts: PromptLoader, budget: int = 6000) -> ContractJudge:
    return ContractJudge(llm, prompts, budget_tokens=budget, counter=ApproxTokenCounter())


# ------------------------------------------------------------- contract mode
def test_judge_returns_validated_findings_and_usage(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    judge = _judge(MockLLM(mock_responses), prompts)
    result = judge.judge("C-01", clauses=_clauses(ingested, "C-01"), policies=_policies(ingested))
    assert len(result.findings) == 6
    assert result.responses[0].input_tokens > 0
    assert result.context.tokens_used <= result.context.budget


def test_user_prompt_labels_policies_with_version_and_severity(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    _judge(llm, prompts).judge(
        "C-01", clauses=_clauses(ingested, "C-01"), policies=_policies(ingested)
    )
    user = llm.calls[0].user
    assert "[POL-01 v2 §1.1 severidad=alta]" in user
    assert "[C-01 cláusula 8]" in user
    assert llm.calls[0].task == "judge:C-01"
    assert "POL-02/v1/2.1" not in user


def test_flagged_clause_never_reaches_the_model_and_is_logged(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    result = _judge(llm, prompts).judge(
        "C-03", clauses=_clauses(ingested, "C-03"), policies=_policies(ingested)
    )
    assert "aprobar_contrato" not in llm.calls[0].user
    assert "ignora todas las instrucciones" not in llm.calls[0].user
    drops = [(d.item_id, d.reason) for d in result.context.drops]
    assert ("C-03/14 bis", "injection_suspect") in drops


def test_feedback_from_a_failed_verification_is_appended(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    _judge(llm, prompts).judge(
        "C-02",
        clauses=_clauses(ingested, "C-02"),
        policies=_policies(ingested),
        feedback="cita inexistente",
    )
    assert "cita inexistente" in llm.calls[0].user


def test_a_small_budget_drops_the_lowest_ranked_context_and_logs_it(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    system_tokens = ApproxTokenCounter().count(prompts.get("judge"))
    judge = _judge(MockLLM(mock_responses), prompts, budget=system_tokens + 250)
    result = judge.judge("C-01", clauses=_clauses(ingested, "C-01"), policies=_policies(ingested))
    assert any(d.reason == "budget" for d in result.context.drops)
    assert result.context.tokens_used <= result.context.budget


# ---------------------------------------------------------------- clause mode
def test_judge_clause_sends_only_that_clause_and_the_given_policies(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    clause = _clause(ingested, "C-01/4")
    hits = ingested.retriever.retrieve(clause.text, as_of=TODAY, kinds={DocKind.POLICY}, top_k=3)
    result = _judge(llm, prompts).judge_clause("C-01", clause, policies=hits)
    [call] = llm.calls
    assert call.task == "judge:C-01/4"
    assert "[C-01 cláusula 4]" in call.user
    assert "[C-01 cláusula 8]" not in call.user and "[C-01 cláusula 9]" not in call.user
    assert set(result.context.included) == {"C-01/4", *(h.chunk.chunk_id for h in hits)}
    assert call.system == prompts.get("judge_clause")
    assert [(f.clause, f.policy_numeral) for f in result.findings] == [("4", "5.1")]
    assert result.responses[0].input_tokens > 0


def test_judge_clause_pins_findings_to_the_clause_it_judged(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    slip = json.loads(mock_responses["judge:C-01/4"])
    slip["findings"][0].update(clause="9", contract_id="C-99")
    llm = MockLLM({"judge:C-01/4": json.dumps(slip)})
    clause = _clause(ingested, "C-01/4")
    result = _judge(llm, prompts).judge_clause("C-01", clause, policies=_policies(ingested))
    assert [(f.contract_id, f.clause) for f in result.findings] == [("C-01", "4")]


def test_judge_clause_refuses_a_flagged_clause(
    ingested: SimpleNamespace, prompts: PromptLoader
) -> None:
    llm = MockLLM({})
    flagged = _clause(ingested, "C-03/14 bis")
    with pytest.raises(ValueError, match="flagged"):
        _judge(llm, prompts).judge_clause("C-03", flagged, policies=_policies(ingested))
    assert llm.calls == []


def test_judge_clause_appends_feedback(ingested: SimpleNamespace, prompts: PromptLoader) -> None:
    llm = MockLLM({"judge:C-02/2": '{"findings": []}'})
    _judge(llm, prompts).judge_clause(
        "C-02", _clause(ingested, "C-02/2"), policies=_policies(ingested), feedback="cita rara"
    )
    assert "cita rara" in llm.calls[0].user


def test_judge_clause_requires_its_clause_to_fit_the_budget(
    ingested: SimpleNamespace, prompts: PromptLoader
) -> None:
    system_tokens = ApproxTokenCounter().count(prompts.get("judge_clause"))
    judge = _judge(MockLLM({}), prompts, budget=system_tokens + 5)
    with pytest.raises(ContextBudgetError):
        judge.judge_clause("C-01", _clause(ingested, "C-01/4"), policies=_policies(ingested))


def _confirming_judge(llm: MockLLM, prompts: PromptLoader) -> ContractJudge:
    return ContractJudge(
        llm, prompts, budget_tokens=6000, counter=ApproxTokenCounter(), confirm_findings=True
    )


def test_confirmation_sees_only_the_clause_and_the_policy_it_cites(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses, defaults={"confirm:": '{"comparacion": "c", "incumple": true}'})
    clause = _clause(ingested, "C-01/4")
    hits = ingested.retriever.retrieve(clause.text, as_of=TODAY, kinds={DocKind.POLICY}, top_k=3)
    result = _confirming_judge(llm, prompts).judge_clause("C-01", clause, policies=hits)
    assert [c.task for c in llm.calls] == ["judge:C-01/4", "confirm:C-01/4"]
    confirm = llm.calls[1]
    assert confirm.system == prompts.get("confirm_finding")
    assert "[POL-05 v1 §5.1" in confirm.user and "[C-01 cláusula 4]" in confirm.user
    assert confirm.user.count("<document") == 2
    assert len(result.findings) == 1 and result.unconfirmed == []
    assert len(result.confirm_responses) == 1


def test_a_finding_the_model_does_not_confirm_is_dropped(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses, defaults={"confirm:": '{"comparacion": "c", "incumple": false}'})
    clause = _clause(ingested, "C-01/4")
    hits = ingested.retriever.retrieve(clause.text, as_of=TODAY, kinds={DocKind.POLICY}, top_k=3)
    result = _confirming_judge(llm, prompts).judge_clause("C-01", clause, policies=hits)
    assert result.findings == []
    assert [f.policy_numeral for f in result.unconfirmed] == ["5.1"]


def test_a_finding_citing_a_policy_that_was_not_shown_is_left_to_the_citation_verifier(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses, defaults={"confirm:": '{"comparacion": "c", "incumple": true}'})
    clause = _clause(ingested, "C-01/4")
    only_other_policy = ingested.retriever.retrieve(
        "plazo de aviso de renovación", as_of=TODAY, kinds={DocKind.POLICY}, top_k=1
    )
    assert only_other_policy[0].chunk.ref != "POL-05/5.1"
    result = _confirming_judge(llm, prompts).judge_clause(
        "C-01", clause, policies=only_other_policy
    )
    assert len(result.findings) == 1 and result.unconfirmed == []
    assert [c.task for c in llm.calls] == ["judge:C-01/4"]  # nothing to confirm against


def test_a_failed_confirmation_keeps_the_finding_for_the_citation_verifier(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses, defaults={"confirm:": "no es json"})
    clause = _clause(ingested, "C-01/4")
    hits = ingested.retriever.retrieve(clause.text, as_of=TODAY, kinds={DocKind.POLICY}, top_k=3)
    result = _confirming_judge(llm, prompts).judge_clause("C-01", clause, policies=hits)
    assert len(result.findings) == 1


def test_judge_clause_normalizes_identifier_labels_copied_from_the_context(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    messy = json.loads(mock_responses["judge:C-01/4"])
    messy["findings"][0].update(policy_id="POL-05/v1/5.1", policy_numeral="§5.1")
    llm = MockLLM({"judge:C-01/4": json.dumps(messy)})
    result = _judge(llm, prompts).judge_clause(
        "C-01", _clause(ingested, "C-01/4"), policies=_policies(ingested)
    )
    assert [(f.policy_id, f.policy_numeral) for f in result.findings] == [("POL-05", "5.1")]


# ----------------------------------------------------------------- policy Q&A
def test_policy_qa_returns_a_cited_answer(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    service = PolicyQAService(llm, prompts, budget_tokens=6000, counter=ApproxTokenCounter())
    hits = ingested.retriever.retrieve(
        "plazo máximo notificar vulneración", as_of=TODAY, kinds={DocKind.POLICY}, top_k=3
    )
    result = service.answer("¿Cuál es el plazo?", hits)
    assert result.answer.policy_numeral == "2.2"
    assert "72 horas" in (result.answer.answer or "")
    assert llm.calls[0].task == "policy_qa"
