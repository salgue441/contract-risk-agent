"""The recorded mock LLM responses must themselves be valid against the real corpus, otherwise
the offline evaluation would measure a broken fixture instead of the pipeline."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from riskagent.agent.models import JudgeOutput
from riskagent.guards.citations import CitationVerifier
from riskagent.llm.base import LLMProviderError
from riskagent.llm.mock import MOCK_DEFAULTS, MockLLM


def _responses(data_dir: Path) -> dict[str, str]:
    return json.loads((data_dir / "mock" / "llm_responses.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_every_mock_finding_passes_the_citation_verifier(
    data_dir: Path, ingested: SimpleNamespace
) -> None:
    verifier = CitationVerifier(ingested.store.list_chunks(doc_id=None, kinds=None, as_of=None))
    checked = 0
    for task, text in _responses(data_dir).items():
        if not task.startswith("judge:"):
            continue
        for finding in JudgeOutput.model_validate_json(text).findings:
            result = verifier.verify(finding)
            assert result.valid, (task, finding.clause, result.reasons)
            checked += 1
    assert checked == 10  # 6 for C-01, 1 for C-02, 3 for C-03


def test_every_judge_key_names_a_real_clause_and_holds_only_that_clauses_findings(
    data_dir: Path, ingested: SimpleNamespace
) -> None:
    clause_ids = {
        c.chunk_id
        for c in ingested.store.list_chunks(doc_id=None, kinds=None, as_of=None)
        if c.kind.value == "contract"
    }
    for task, text in _responses(data_dir).items():
        if not task.startswith("judge:"):
            continue
        chunk_id = task.removeprefix("judge:")
        assert chunk_id in clause_ids, task
        contract_id, _, clause = chunk_id.partition("/")
        for finding in JudgeOutput.model_validate_json(text).findings:
            assert (finding.contract_id, finding.clause) == (contract_id, clause), task


def test_a_clause_without_a_canned_answer_gets_no_findings_in_mock_mode() -> None:
    llm = MockLLM({}, defaults=MOCK_DEFAULTS)
    response = llm.complete(system="s", user="u", task="judge:C-99/1")
    assert JudgeOutput.model_validate_json(response.text).findings == []


def test_other_unknown_tasks_still_fail_loudly() -> None:
    with pytest.raises(LLMProviderError):
        MockLLM({}, defaults=MOCK_DEFAULTS).complete(system="s", user="u", task="policy_qa")
    with pytest.raises(LLMProviderError):
        MockLLM({}).complete(system="s", user="u", task="judge:C-99/1")
