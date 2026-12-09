from types import SimpleNamespace

import pytest

from riskagent.agent.entities import Entities, EntityResolver


@pytest.fixture(scope="module")
def resolver(ingested: SimpleNamespace) -> EntityResolver:
    return EntityResolver(ingested.store)


def test_explicit_contract_id(resolver: EntityResolver) -> None:
    assert resolver.resolve("¿Qué riesgos tiene el contrato C-01?", None).contract_ids == ("C-01",)


def test_contract_id_is_case_insensitive_and_deduplicated(resolver: EntityResolver) -> None:
    result = resolver.resolve("compara c-02 con C-01 y luego c-02", None)
    assert result.contract_ids == ("C-02", "C-01")


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("¿Podemos firmar el NDA con Grupo Kálida tal como está?", "C-02"),
        ("¿y el de Grupo Kálida?", "C-02"),
        ("riesgos con Nubecasa", "C-01"),
        ("el contrato de Datavance Analytics", "C-03"),
        ("proveedor con RFC DAN210101ZZ9", "C-03"),
    ],
)
def test_resolves_a_counterparty_name_to_its_contract(
    resolver: EntityResolver, question: str, expected: str
) -> None:
    assert resolver.resolve(question, None).contract_ids == (expected,)


def test_inherits_previous_entities_when_the_question_names_none(resolver: EntityResolver) -> None:
    previous = Entities(contract_ids=("C-01",))
    assert resolver.resolve("¿y qué severidad tiene?", previous) == previous


def test_new_mention_overrides_previous_entities(resolver: EntityResolver) -> None:
    previous = Entities(contract_ids=("C-01",))
    assert resolver.resolve("¿y el de Grupo Kálida?", previous).contract_ids == ("C-02",)


def test_no_match_and_no_history_gives_empty_entities(resolver: EntityResolver) -> None:
    assert resolver.resolve("¿cuál es la política de pagos?", None).contract_ids == ()


def test_generic_words_shared_by_every_contract_do_not_match(resolver: EntityResolver) -> None:
    assert resolver.resolve("el proveedor y el cliente de Legalario", None).contract_ids == ()
