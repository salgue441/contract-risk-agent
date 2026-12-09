from datetime import date
from pathlib import Path

import pytest

from riskagent.domain.models import DocKind
from riskagent.ingest.policy_loader import PolicyFormatError, load_policies_dir, parse_policy

GOOD = """---
id: POL-99
title: Demo
version: 3
valid_from: 2025-01-01
valid_to: null
status: vigente
severity: media
---
9.1 Primera regla
que continúa en otra línea.
9.2 Segunda regla.
"""


def test_one_chunk_per_numeral_with_policy_metadata() -> None:
    chunks = parse_policy(GOOD)
    assert [c.chunk_id for c in chunks] == ["POL-99/v3/9.1", "POL-99/v3/9.2"]
    first = chunks[0]
    assert first.kind is DocKind.POLICY
    assert first.version == 3
    assert first.severity == "media"
    assert first.valid_from == date(2025, 1, 1)
    assert first.valid_to is None
    assert first.ref == "POL-99/9.1"


def test_numeral_text_joins_continuation_lines() -> None:
    assert parse_policy(GOOD)[0].text == "Primera regla que continúa en otra línea."


def test_repealed_policy_must_declare_end_of_validity() -> None:
    bad = GOOD.replace("status: vigente", "status: derogada")
    with pytest.raises(PolicyFormatError, match="valid_to"):
        parse_policy(bad)


def test_missing_front_matter_field_is_rejected() -> None:
    bad = GOOD.replace("severity: media\n", "")
    with pytest.raises(PolicyFormatError, match="severity"):
        parse_policy(bad)


def test_missing_front_matter_is_rejected() -> None:
    with pytest.raises(PolicyFormatError, match="front matter"):
        parse_policy("1.1 sin encabezado")


def test_policy_without_numerals_is_rejected() -> None:
    header = GOOD.split("---\n")[1]
    with pytest.raises(PolicyFormatError, match="numeral"):
        parse_policy(f"---\n{header}---\nsolo texto\n")


def test_load_real_policy_directory(data_dir: Path) -> None:
    chunks = load_policies_dir(data_dir / "policies")
    assert len(chunks) == 14
    ids = {c.chunk_id for c in chunks}
    assert "POL-02/v2/2.2" in ids
    assert "POL-02/v1/2.1" in ids
    assert {c.version for c in chunks if c.doc_id == "POL-02"} == {1, 2}
