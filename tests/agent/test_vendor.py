from types import SimpleNamespace

import pytest

from riskagent.agent.vendor import build_vendor_finding
from riskagent.domain.models import Chunk
from riskagent.guards.citations import CitationVerifier


def _party(ingested: SimpleNamespace, doc: str) -> Chunk:
    return next(
        c
        for c in ingested.store.list_chunks(doc_id=doc, kinds=None, as_of=None)
        if c.clause == "partes"
    )


@pytest.fixture(scope="module")
def policy(ingested: SimpleNamespace) -> Chunk:
    return next(
        c
        for c in ingested.store.list_chunks(doc_id="POL-06", kinds=None, as_of=None)
        if c.clause == "6.2"
    )


RESTRICTED = {
    "found": True,
    "rfc": "DAN210101ZZ9",
    "razon_social": "Datavance Analytics, S.A.P.I. de C.V.",
    "estatus": "restringido",
    "motivo": "Observaciones en auditoría interna de proveedores (dato simulado)",
}


def test_restricted_vendor_produces_a_party_level_finding(
    ingested: SimpleNamespace, policy: Chunk
) -> None:
    finding = build_vendor_finding(_party(ingested, "C-03"), RESTRICTED, policy)
    assert finding is not None
    assert (finding.contract_id, finding.clause) == ("C-03", "partes")
    assert (finding.policy_id, finding.policy_numeral, finding.severity) == (
        "POL-06",
        "6.2",
        "alta",
    )
    assert "Datavance" in finding.recommendation


def test_the_vendor_finding_passes_the_citation_verifier(
    ingested: SimpleNamespace, policy: Chunk
) -> None:
    finding = build_vendor_finding(_party(ingested, "C-03"), RESTRICTED, policy)
    assert finding is not None
    chunks = ingested.store.list_chunks(doc_id=None, kinds=None, as_of=None)
    assert CitationVerifier(chunks).verify(finding).valid


def test_active_vendor_produces_no_finding(ingested: SimpleNamespace, policy: Chunk) -> None:
    active = {**RESTRICTED, "estatus": "activo", "motivo": None}
    assert build_vendor_finding(_party(ingested, "C-02"), active, policy) is None


def test_unknown_vendor_produces_no_finding(ingested: SimpleNamespace, policy: Chunk) -> None:
    assert (
        build_vendor_finding(_party(ingested, "C-02"), {"found": False, "rfc": "X"}, policy) is None
    )
