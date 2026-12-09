import json
import math
from typing import Any

import httpx
import pytest

from riskagent.config import EmbeddingConfig, OllamaConfig
from riskagent.retrieval.embeddings import (
    EmbedderUnavailableError,
    HashingEmbedder,
    OllamaEmbedder,
    build_embedder,
)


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


def _ollama(handler: Any, dimensions: int = 3, **kwargs: Any) -> OllamaEmbedder:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaEmbedder("bge-m3", dimensions, client=http, **kwargs)


def _echo_handler(seen: list[dict[str, Any]], dimensions: int = 3) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={"embeddings": [[0.5] * dimensions for _ in body["input"]]})

    return handler


def test_ollama_embedder_batches_documents() -> None:
    seen: list[dict[str, Any]] = []
    embedder = _ollama(_echo_handler(seen), batch_size=2)
    vectors = embedder.embed_documents(["a", "b", "c", "d", "e"])
    assert len(vectors) == 5
    assert [b["input"] for b in seen] == [["a", "b"], ["c", "d"], ["e"]]
    assert all(b["model"] == "bge-m3" for b in seen)


def test_ollama_embedder_query_and_model_id() -> None:
    seen: list[dict[str, Any]] = []
    embedder = _ollama(_echo_handler(seen))
    assert embedder.embed_query("hola") == [0.5, 0.5, 0.5]
    assert seen[0]["input"] == ["hola"]
    assert embedder.model_id == "ollama-bge-m3"


def test_ollama_embedder_rejects_wrong_dimension() -> None:
    embedder = _ollama(_echo_handler([], dimensions=4), dimensions=3)
    with pytest.raises(EmbedderUnavailableError, match="4-dimensional.*dimensions is 3"):
        embedder.embed_query("x")


def test_ollama_embedder_unreachable_is_actionable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(EmbedderUnavailableError, match="ollama serve"):
        _ollama(handler).embed_query("x")


def test_ollama_embedder_timeout_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(EmbedderUnavailableError, match="timed out"):
        _ollama(handler).embed_query("x")


def test_ollama_embedder_missing_model_says_to_pull_it() -> None:
    with pytest.raises(EmbedderUnavailableError, match="ollama pull bge-m3"):
        _ollama(lambda r: httpx.Response(404, json={"error": "not found"})).embed_query("x")


def test_ollama_embedder_server_error_is_reported() -> None:
    with pytest.raises(EmbedderUnavailableError, match="HTTP 500"):
        _ollama(lambda r: httpx.Response(500, text="boom")).embed_query("x")


def test_build_embedder_selects_by_provider() -> None:
    assert isinstance(build_embedder(EmbeddingConfig(provider="hashing")), HashingEmbedder)
    built = build_embedder(EmbeddingConfig(), OllamaConfig(base_url="http://box:11434"))
    assert isinstance(built, OllamaEmbedder)
    assert built.model_id == "ollama-bge-m3"
