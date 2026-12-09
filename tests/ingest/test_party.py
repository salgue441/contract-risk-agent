from riskagent.ingest.party import extract_rfcs


def test_extracts_rfc_from_party_text() -> None:
    text = 'Partes: Legalario y Datavance Analytics ("el Proveedor"), RFC DAN210101ZZ9'
    assert extract_rfcs(text) == ["DAN210101ZZ9"]


def test_returns_empty_when_no_rfc() -> None:
    assert extract_rfcs("Partes: sin identificador fiscal") == []


def test_does_not_match_inside_longer_words() -> None:
    assert extract_rfcs("ABCDEF123456789XYZ") == []
