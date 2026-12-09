"""The recorded mock LLM responses must themselves be valid against the real corpus, otherwise
the offline evaluation would measure a broken fixture instead of the pipeline."""

import json
from pathlib import Path
from types import SimpleNamespace

from riskagent.agent.models import JudgeOutput
from riskagent.guards.citations import CitationVerifier


def test_every_mock_finding_passes_the_citation_verifier(
    data_dir: Path, ingested: SimpleNamespace
) -> None:
    responses = json.loads((data_dir / "mock" / "llm_responses.json").read_text(encoding="utf-8"))
    verifier = CitationVerifier(ingested.store.list_chunks(doc_id=None, kinds=None, as_of=None))
    checked = 0
    for task, text in responses.items():
        if not task.startswith("judge:"):
            continue
        for finding in JudgeOutput.model_validate_json(text).findings:
            result = verifier.verify(finding)
            assert result.valid, (task, finding.clause, result.reasons)
            checked += 1
    assert checked == 10  # 6 for C-01, 1 for C-02, 3 for C-03
