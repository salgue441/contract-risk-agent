"""The golden file must reference chunks that really exist, with the severity the policy file
declares. Catches data drift between golden.json, policies and contracts."""

import json
from datetime import date
from pathlib import Path

import pytest

from riskagent.domain.models import Chunk
from riskagent.ingest.contract_chunker import split_contract
from riskagent.ingest.policy_loader import load_policies_dir
from riskagent.ingest.validity import filter_valid

TODAY = date(2026, 12, 8)


@pytest.fixture(scope="module")
def corpus(data_dir: Path) -> dict[str, Chunk]:
    chunks = load_policies_dir(data_dir / "policies")
    for path in sorted((data_dir / "contracts").glob("*.md")):
        chunks += split_contract(path.stem, path.read_text(encoding="utf-8"))
    return {c.ref: c for c in filter_valid(chunks, TODAY)}


@pytest.fixture(scope="module")
def expected_findings(data_dir: Path) -> list[dict[str, str]]:
    golden = json.loads((data_dir / "golden.json").read_text(encoding="utf-8"))
    return [f for case in golden for f in case.get("hallazgos_esperados", [])]


def test_every_expected_clause_and_policy_resolves(
    corpus: dict[str, Chunk], expected_findings: list[dict[str, str]]
) -> None:
    missing = [
        ref
        for finding in expected_findings
        for ref in (finding["clausula"], finding["politica"])
        if ref not in corpus
    ]
    assert missing == []


def test_expected_severity_matches_the_policy_file(
    corpus: dict[str, Chunk], expected_findings: list[dict[str, str]]
) -> None:
    mismatches = [
        (f["politica"], f["severidad"], corpus[f["politica"]].severity)
        for f in expected_findings
        if corpus[f["politica"]].severity != f["severidad"]
    ]
    assert mismatches == []


def test_repealed_policy_never_appears_in_the_valid_corpus(corpus: dict[str, Chunk]) -> None:
    assert all(c.version != 1 for c in corpus.values() if c.doc_id == "POL-02")
    assert corpus["POL-02/2.1"].version == 2
