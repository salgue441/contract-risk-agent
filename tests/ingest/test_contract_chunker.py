from riskagent.domain.models import DocKind
from riskagent.ingest.contract_chunker import split_contract

SAMPLE = """# C-99 — Demo

Partes: Legalario y Proveedor Demo, RFC AAA010101AA1

Cláusula 1. Objeto. Servicios de prueba.
Cláusula 2. Pago. El Cliente pagará dentro de
los 15 días naturales siguientes.
Cláusula 14 bis. Nota fuera de secuencia.
Cláusula 3. Firma. Autógrafa.
"""


def test_one_chunk_per_clause_plus_party_chunk() -> None:
    chunks = split_contract("C-99", SAMPLE)
    assert [c.chunk_id for c in chunks] == [
        "C-99/partes",
        "C-99/1",
        "C-99/2",
        "C-99/14 bis",
        "C-99/3",
    ]


def test_does_not_trust_clause_order() -> None:
    chunks = split_contract("C-99", SAMPLE)
    assert chunks[3].clause == "14 bis"
    assert chunks[3].text.startswith("Nota fuera de secuencia")


def test_wrapped_clause_lines_are_joined_and_whitespace_normalized() -> None:
    clause_2 = split_contract("C-99", SAMPLE)[2]
    assert clause_2.text == "Pago. El Cliente pagará dentro de los 15 días naturales siguientes."


def test_party_chunk_has_preamble_without_title() -> None:
    party = split_contract("C-99", SAMPLE)[0]
    assert party.kind is DocKind.PARTY
    assert party.text == "Partes: Legalario y Proveedor Demo, RFC AAA010101AA1"


def test_clause_chunks_are_contract_kind_without_policy_metadata() -> None:
    clause = split_contract("C-99", SAMPLE)[1]
    assert clause.kind is DocKind.CONTRACT
    assert clause.doc_id == "C-99"
    assert clause.version is None
    assert clause.severity is None
    assert clause.ref == "C-99/1"


def test_no_preamble_means_no_party_chunk() -> None:
    chunks = split_contract("C-98", "Cláusula 1. Objeto. Solo una.")
    assert [c.chunk_id for c in chunks] == ["C-98/1"]


def test_real_c03_keeps_clause_14_bis_as_its_own_chunk(data_dir) -> None:
    text = (data_dir / "contracts" / "C-03.md").read_text(encoding="utf-8")
    ids = [c.chunk_id for c in split_contract("C-03", text)]
    assert ids == [
        "C-03/partes",
        "C-03/1",
        "C-03/2",
        "C-03/3",
        "C-03/4",
        "C-03/5",
        "C-03/6",
        "C-03/14 bis",
    ]
