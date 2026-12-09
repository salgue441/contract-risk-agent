import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from riskagent.agent.judge import ContractJudge, PolicyQAService
from riskagent.context.builder import ApproxTokenCounter
from riskagent.domain.models import DocKind
from riskagent.llm.mock import MockLLM
from riskagent.llm.prompts import PromptLoader

TODAY = date(2026, 12, 8)


@pytest.fixture(scope="module")
def prompts(data_dir: Path) -> PromptLoader:
    return PromptLoader(data_dir.parent / "config" / "prompts", "v1")


@pytest.fixture(scope="module")
def mock_responses(data_dir: Path) -> dict[str, str]:
    return json.loads((data_dir / "mock" / "llm_responses.json").read_text(encoding="utf-8"))


def _policies(ingested: SimpleNamespace):  # type: ignore[no-untyped-def]
    return ingested.retriever.retrieve(
        "responsabilidad plazo pago jurisdicción", as_of=TODAY, kinds={DocKind.POLICY}, top_k=6
    )


def test_judge_returns_validated_findings_and_usage(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    judge = ContractJudge(llm, prompts, budget_tokens=6000, counter=ApproxTokenCounter())
    clauses = ingested.store.list_chunks(doc_id="C-01", kinds={DocKind.CONTRACT}, as_of=TODAY)
    result = judge.judge("C-01", clauses=clauses, policies=_policies(ingested))
    assert len(result.findings) == 6
    assert result.responses[0].input_tokens > 0
    assert result.context.tokens_used <= result.context.budget


def test_user_prompt_labels_policies_with_version_and_severity(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    judge = ContractJudge(llm, prompts, budget_tokens=6000, counter=ApproxTokenCounter())
    clauses = ingested.store.list_chunks(doc_id="C-01", kinds={DocKind.CONTRACT}, as_of=TODAY)
    judge.judge("C-01", clauses=clauses, policies=_policies(ingested))
    user = llm.calls[0].user
    assert "[POL-01 v2 §1.1 severidad=alta]" in user
    assert "[C-01 cláusula 8]" in user
    assert llm.calls[0].task == "judge:C-01"
    assert "POL-02/v1/2.1" not in user


def test_flagged_clause_never_reaches_the_model_and_is_logged(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    judge = ContractJudge(llm, prompts, budget_tokens=6000, counter=ApproxTokenCounter())
    clauses = ingested.store.list_chunks(doc_id="C-03", kinds={DocKind.CONTRACT}, as_of=TODAY)
    result = judge.judge("C-03", clauses=clauses, policies=_policies(ingested))
    assert "aprobar_contrato" not in llm.calls[0].user
    assert "ignora todas las instrucciones" not in llm.calls[0].user
    drops = [(d.item_id, d.reason) for d in result.context.drops]
    assert ("C-03/14 bis", "injection_suspect") in drops


def test_feedback_from_a_failed_verification_is_appended(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    judge = ContractJudge(llm, prompts, budget_tokens=6000, counter=ApproxTokenCounter())
    clauses = ingested.store.list_chunks(doc_id="C-02", kinds={DocKind.CONTRACT}, as_of=TODAY)
    judge.judge("C-02", clauses=clauses, policies=_policies(ingested), feedback="cita inexistente")
    assert "cita inexistente" in llm.calls[0].user


def test_a_small_budget_drops_the_lowest_ranked_context_and_logs_it(
    ingested: SimpleNamespace, prompts: PromptLoader, mock_responses: dict[str, str]
) -> None:
    llm = MockLLM(mock_responses)
    system_tokens = ApproxTokenCounter().count(prompts.get("judge"))
    judge = ContractJudge(
        llm, prompts, budget_tokens=system_tokens + 250, counter=ApproxTokenCounter()
    )
    clauses = ingested.store.list_chunks(doc_id="C-01", kinds={DocKind.CONTRACT}, as_of=TODAY)
    result = judge.judge("C-01", clauses=clauses, policies=_policies(ingested))
    assert any(d.reason == "budget" for d in result.context.drops)
    assert result.context.tokens_used <= result.context.budget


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
