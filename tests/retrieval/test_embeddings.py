import math

from riskagent.retrieval.embeddings import HashingEmbedder


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_vectors_have_requested_dimension_and_unit_norm() -> None:
    [vector] = HashingEmbedder(dimensions=64).embed_documents(
        ["responsabilidad total del proveedor"]
    )
    assert len(vector) == 64
    assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, rel_tol=1e-9)


def test_embedding_is_deterministic_across_instances() -> None:
    text = "interés moratorio mensual"
    assert HashingEmbedder(64).embed_query(text) == HashingEmbedder(64).embed_query(text)


def test_related_texts_are_closer_than_unrelated_ones() -> None:
    embedder = HashingEmbedder(256)
    query = embedder.embed_query("responsabilidad del proveedor por daños")
    related = embedder.embed_documents(["La responsabilidad total del Proveedor se limitará"])[0]
    unrelated = embedder.embed_documents(["El acuerdo se firma con firma electrónica avanzada"])[0]
    assert _cosine(query, related) > _cosine(query, unrelated)


def test_accents_and_case_do_not_change_the_embedding() -> None:
    embedder = HashingEmbedder(64)
    assert embedder.embed_query("Vulneración de SEGURIDAD") == embedder.embed_query(
        "vulneracion de seguridad"
    )


def test_empty_text_gives_a_zero_vector_without_error() -> None:
    [vector] = HashingEmbedder(8).embed_documents([""])
    assert vector == [0.0] * 8


def test_model_id_identifies_the_configuration() -> None:
    assert HashingEmbedder(64).model_id != HashingEmbedder(128).model_id
