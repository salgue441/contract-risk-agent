from datetime import date

from riskagent.domain.models import Chunk, DocKind
from riskagent.ingest.validity import filter_valid, is_valid_on


def _policy(version: int, valid_from: date, valid_to: date | None) -> Chunk:
    return Chunk(
        chunk_id=f"POL-02/v{version}/2.1",
        doc_id="POL-02",
        kind=DocKind.POLICY,
        clause="2.1",
        version=version,
        text="texto",
        valid_from=valid_from,
        valid_to=valid_to,
        severity="alta",
    )


V1 = _policy(1, date(2024, 2, 1), date(2026, 1, 15))
V2 = _policy(2, date(2026, 1, 15), None)


def test_current_version_is_valid_today() -> None:
    assert is_valid_on(V2, date(2026, 12, 8))


def test_repealed_version_is_not_valid_today() -> None:
    assert not is_valid_on(V1, date(2026, 12, 8))


def test_validity_end_date_is_exclusive() -> None:
    assert not is_valid_on(V1, date(2026, 1, 15))
    assert is_valid_on(V2, date(2026, 1, 15))


def test_historical_date_selects_the_version_in_force_then() -> None:
    assert is_valid_on(V1, date(2025, 6, 1))
    assert not is_valid_on(V2, date(2025, 6, 1))


def test_contract_chunks_are_not_subject_to_validity_window() -> None:
    clause = Chunk(chunk_id="C-01/1", doc_id="C-01", kind=DocKind.CONTRACT, clause="1", text="x")
    assert is_valid_on(clause, date(1999, 1, 1))


def test_filter_valid_keeps_only_chunks_in_force() -> None:
    assert filter_valid([V1, V2], date(2026, 12, 8)) == [V2]


def test_policy_valid_from_a_future_date_is_not_used_before_it() -> None:
    future = _policy(3, date(2027, 1, 1), None)
    assert not is_valid_on(future, date(2026, 12, 31))
    assert is_valid_on(future, date(2027, 1, 1))
    assert filter_valid([V2, future], date(2026, 12, 31)) == [V2]
