from pathlib import Path

import pytest

from riskagent.domain.models import Chunk, Finding
from riskagent.guards.citations import CitationVerifier
from riskagent.ingest.contract_chunker import split_contract
from riskagent.ingest.policy_loader import load_policies_dir


@pytest.fixture(scope="module")
def chunks(data_dir: Path) -> list[Chunk]:
    contract = (data_dir / "contracts" / "C-01.md").read_text(encoding="utf-8")
    return [*split_contract("C-01", contract), *load_policies_dir(data_dir / "policies")]


def _finding(**overrides: object) -> Finding:
    base: dict[str, object] = {
        "contract_id": "C-01",
        "clause": "8",
        "contract_quote": "se limitará al monto pagado por el Cliente durante los 3 meses",
        "policy_id": "POL-01",
        "policy_version": 2,
        "policy_numeral": "1.1",
        "policy_quote": "no podrá limitarse a un monto inferior a la contraprestación",
        "severity": "alta",
        "recommendation": "Negociar un tope no inferior a 12 meses de contraprestación.",
    }
    base.update(overrides)
    return Finding.model_validate(base)


def test_accepts_finding_with_exact_quotes_and_policy_severity(chunks: list[Chunk]) -> None:
    result = CitationVerifier(chunks).verify(_finding())
    assert result.valid
    assert result.reasons == ()


def test_quotes_match_regardless_of_whitespace(chunks: list[Chunk]) -> None:
    finding = _finding(contract_quote="se  limitará   al monto\npagado por el Cliente")
    assert CitationVerifier(chunks).verify(finding).valid


def test_rejects_altered_contract_quote(chunks: list[Chunk]) -> None:
    finding = _finding(contract_quote="se limitará al monto pagado durante los 6 meses")
    result = CitationVerifier(chunks).verify(finding)
    assert not result.valid
    assert "contract_quote_not_found" in result.reasons


def test_rejects_fabricated_policy_quote(chunks: list[Chunk]) -> None:
    finding = _finding(policy_quote="el proveedor responderá siempre sin límite alguno")
    result = CitationVerifier(chunks).verify(finding)
    assert "policy_quote_not_found" in result.reasons


def test_rejects_unknown_clause(chunks: list[Chunk]) -> None:
    result = CitationVerifier(chunks).verify(_finding(clause="99"))
    assert "unknown_contract_clause" in result.reasons


def test_rejects_policy_version_not_in_the_indexed_set(chunks: list[Chunk]) -> None:
    result = CitationVerifier(chunks).verify(_finding(policy_version=1))
    assert "unknown_policy_clause" in result.reasons


def test_rejects_severity_that_differs_from_policy_file(chunks: list[Chunk]) -> None:
    result = CitationVerifier(chunks).verify(_finding(severity="baja"))
    assert "severity_mismatch" in result.reasons


def test_rejects_empty_quotes(chunks: list[Chunk]) -> None:
    result = CitationVerifier(chunks).verify(_finding(contract_quote="   "))
    assert "empty_quote" in result.reasons


def test_partition_separates_accepted_and_rejected(chunks: list[Chunk]) -> None:
    good, bad = _finding(), _finding(clause="99")
    accepted, rejected = CitationVerifier(chunks).partition([good, bad])
    assert accepted == [good]
    assert [item.finding for item in rejected] == [bad]
    assert "unknown_contract_clause" in rejected[0].reasons


def test_policy_quote_verification_accepts_exact_text(chunks: list[Chunk]) -> None:
    result = CitationVerifier(chunks).verify_policy_quote(
        "POL-02", 2, "2.2", "en un plazo máximo de 72 horas"
    )
    assert result.valid


def test_policy_quote_verification_rejects_repealed_or_unknown_versions(
    chunks: list[Chunk],
) -> None:
    from datetime import date

    from riskagent.ingest.validity import filter_valid

    valid_only = filter_valid(chunks, date(2026, 12, 8))
    verifier = CitationVerifier(valid_only)
    result = verifier.verify_policy_quote("POL-02", 1, "2.1", "5 días hábiles")
    assert not result.valid
    assert "unknown_policy_clause" in result.reasons


def test_policy_quote_verification_rejects_fabricated_quotes(chunks: list[Chunk]) -> None:
    result = CitationVerifier(chunks).verify_policy_quote("POL-02", 2, "2.2", "dentro de 10 años")
    assert "policy_quote_not_found" in result.reasons
