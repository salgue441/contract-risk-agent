from datetime import date

import pytest

from riskagent.ingest.contract_chunker import (
    ContractFormatError,
    parse_contract,
    split_contract,
)
from riskagent.ingest.policy_loader import (
    PolicyFormatError,
    parse_policy_document,
)
from tests.ingest.annex import C_02, C_04, POL_02_V1, POL_05

# ---- policies -------------------------------------------------------------------------------


def test_plain_policy_is_understood() -> None:
    doc = parse_policy_document(POL_05)
    assert (doc.id, doc.version, doc.severity, doc.status) == ("POL-05", 1, "media", "vigente")
    assert doc.title == "Condiciones de pago"
    assert doc.valid_from == date(2024, 6, 1)
    assert doc.valid_to is None
    assert [c.chunk_id for c in doc.chunks] == ["POL-05/v1/5.1", "POL-05/v1/5.2"]
    assert doc.chunks[0].text == (
        "El plazo de pago a proveedores no será menor a 30 días naturales desde la "
        "recepción de la factura."
    )


def test_repealed_policy_with_wrapped_header_and_version_suffix() -> None:
    doc = parse_policy_document(POL_02_V1)
    assert doc.id == "POL-02"
    assert doc.version == 1
    assert doc.status == "derogada"
    assert doc.valid_to == date(2026, 1, 15)
    assert doc.severity == "baja"  # documented default for a repealed policy without severity
    assert [c.chunk_id for c in doc.chunks] == ["POL-02/v1/2.1"]
    assert doc.chunks[0].valid_to == date(2026, 1, 15)


@pytest.mark.parametrize(
    "header",
    [
        "POL-05 - Condiciones de pago",
        "POL-05 – Condiciones de pago",
        "pol-05 — Condiciones de pago",
        "# POL-05 — Condiciones de pago",
    ],
)
def test_header_dash_and_case_variations(header: str) -> None:
    doc = parse_policy_document(POL_05.replace("POL-05 — Condiciones de pago", header))
    assert (doc.id, doc.title) == ("POL-05", "Condiciones de pago")


def test_metadata_variations_and_windows_line_endings() -> None:
    raw = POL_05.replace("Versión", "Version").replace("Severidad: media", "severidad: MEDIA")
    raw = raw.replace("\n", "\r\n")
    doc = parse_policy_document("\n\n" + raw.replace("5.1", "\r\n5.1"))
    assert (doc.version, doc.severity, len(doc.chunks)) == (1, "media", 2)


def test_version_comes_from_the_id_suffix_when_there_is_no_version_field() -> None:
    raw = POL_02_V1.replace("Versión: 1 | ", "")
    assert parse_policy_document(raw).version == 1


def test_front_matter_policy_still_works_and_normalises_the_id() -> None:
    raw = (
        "---\nid: POL-02-v1\nversion: 1\nvalid_from: 2024-02-01\nvalid_to: 2026-01-15\n"
        "status: derogada\n---\n2.1 Texto.\n"
    )
    doc = parse_policy_document(raw)
    assert (doc.id, doc.version, doc.severity) == ("POL-02", 1, "baja")


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (POL_05.replace("Severidad: media", ""), "Severidad"),
        (POL_05.replace("Vigente desde: 2024-06-01", ""), "Vigente desde"),
        (POL_05.replace("Versión: 1 | ", ""), "Versión"),
        (POL_05.replace("media", "critica"), "invalid severity"),
        (POL_05.replace("2024-06-01", "2024-13-45"), "invalid date"),
        (POL_02_V1.replace("el 2026-01-15", ""), "end date"),
        ("Esto no es una politica\n1.1 algo", "not a policy header"),
        (POL_05.split("5.1")[0], "no numeral"),
        ("", "empty"),
    ],
)
def test_malformed_plain_policy_gives_a_specific_error(raw: str, message: str) -> None:
    with pytest.raises(PolicyFormatError, match=message):
        parse_policy_document(raw)


# ---- contracts ------------------------------------------------------------------------------


def test_contract_id_comes_from_the_title_line_and_title_stays_out_of_partes() -> None:
    doc = parse_contract("fichero-cualquiera", C_02)
    assert doc.doc_id == "C-02"
    assert doc.title == "Acuerdo de confidencialidad"
    party, first, second = doc.chunks
    assert party.chunk_id == "C-02/partes"
    assert party.text.startswith("Partes: Legalario")
    assert party.text.endswith("RFC GKC150820XY3")
    assert "Acuerdo" not in party.text
    assert (first.clause, second.clause) == ("1", "2")


def test_contract_id_falls_back_to_the_file_stem() -> None:
    doc = parse_contract("C-07", "Partes: A y B\nCláusula 1. Objeto. Algo.\n")
    assert doc.doc_id == "C-07"
    assert doc.title is None


@pytest.mark.parametrize("contract_id", ["NDA-01", "C-10A", "c-04"])
def test_unusual_id_shapes_are_read_from_the_title(contract_id: str) -> None:
    doc = parse_contract("x", f"{contract_id} — Titulo\nCláusula 1. Objeto. Algo.\n")
    assert doc.doc_id == contract_id.upper()


def test_markdown_title_with_id_is_used_too() -> None:
    assert parse_contract("x", "# C-09 — Demo\nCláusula 1. A. b.\n").doc_id == "C-09"


def test_markdown_title_without_id_is_dropped_and_stem_used() -> None:
    doc = parse_contract("C-08", "# Contrato de demo\nPartes: A\nCláusula 1. A. b.\n")
    assert doc.doc_id == "C-08"
    assert [c.chunk_id for c in doc.chunks] == ["C-08/partes", "C-08/1"]


@pytest.mark.parametrize(
    "header",
    ["CLÁUSULA 1. Objeto.", "Clausula 1 - Objeto.", "Cláusula 1.- Objeto.", "cláusula 1: Objeto."],
)
def test_clause_header_variations(header: str) -> None:
    chunks = split_contract("C-01", f"{header} Texto del objeto.\nCláusula 2. Otra. Cosa.")
    assert [c.clause for c in chunks] == ["1", "2"]


def test_ordinal_clause_headers() -> None:
    text = "PRIMERA. Objeto. Algo.\nSEGUNDA. Pago. Otro.\nCláusula Tercera. Firma. Fin.\n"
    assert [c.clause for c in split_contract("C-01", text)] == ["1", "2", "3"]


def test_clause_text_is_the_documents_own_words() -> None:
    clause = parse_contract("x", C_04).chunks[2]
    assert clause.text == (
        "Subcontratación. El Proveedor podrá subcontratar libremente cualquier parte de los "
        "servicios sin aviso al Cliente."
    )


def test_contract_without_clauses_is_an_error_that_says_what_is_expected() -> None:
    with pytest.raises(ContractFormatError, match="Cláusula 1"):
        parse_contract("C-05", "Un texto cualquiera sin clausulas.")


def test_repeated_clause_number_is_rejected() -> None:
    with pytest.raises(ContractFormatError, match="twice"):
        parse_contract("C-05", "Cláusula 1. A. x.\nCláusula 1. B. y.")
