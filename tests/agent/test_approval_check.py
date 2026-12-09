from types import SimpleNamespace

import pytest

from riskagent.agent.approval_check import check_approval_threshold
from riskagent.domain.models import Chunk, DocKind


@pytest.fixture(scope="module")
def policy(ingested: SimpleNamespace) -> Chunk:
    return next(
        c
        for c in ingested.store.list_chunks(doc_id="POL-06", kinds=None, as_of=None)
        if c.clause == "6.1"
    )


def _clauses(ingested: SimpleNamespace, doc: str) -> list[Chunk]:
    return ingested.store.list_chunks(doc_id=doc, kinds={DocKind.CONTRACT}, as_of=None)


def test_c01_exceeds_the_cfo_threshold(ingested: SimpleNamespace, policy: Chunk) -> None:
    note = check_approval_threshold(_clauses(ingested, "C-01"), policy)
    assert note is not None
    assert note.annual_amount == 2_400_000
    assert note.threshold == 2_000_000
    assert note.clause == "3"
    assert note.policy_ref == "POL-06/6.1"
    assert "Director de Finanzas" in note.message
    assert note.contract_quote in next(
        c.text for c in _clauses(ingested, "C-01") if c.clause == "3"
    )
    assert note.policy_quote in policy.text


def test_c03_is_below_the_threshold(ingested: SimpleNamespace, policy: Chunk) -> None:
    assert check_approval_threshold(_clauses(ingested, "C-03"), policy) is None


def test_contract_without_amounts_needs_no_approval(
    ingested: SimpleNamespace, policy: Chunk
) -> None:
    assert check_approval_threshold(_clauses(ingested, "C-02"), policy) is None


def _clause(text: str) -> Chunk:
    return Chunk(chunk_id="C-9/1", doc_id="C-9", kind=DocKind.CONTRACT, clause="1", text=text)


def test_amount_equal_to_the_threshold_does_not_exceed_it(policy: Chunk) -> None:
    assert check_approval_threshold([_clause("Pagará $2,000,000 MXN anuales.")], policy) is None


def test_largest_annual_amount_is_used(policy: Chunk) -> None:
    clauses = [_clause("Pagará $500,000 MXN anuales."), _clause("Más $3,100,000.50 MXN anuales.")]
    note = check_approval_threshold(clauses, policy)
    assert note is not None
    assert note.annual_amount == 3_100_000.50
