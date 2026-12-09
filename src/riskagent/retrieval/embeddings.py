"""Embedding providers behind one small interface."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Protocol

import httpx

from riskagent.config import EmbeddingConfig, OllamaConfig
from riskagent.textutil import fold, tokenize


class EmbedderUnavailableError(RuntimeError):
    """The configured embedding backend cannot be used."""


class Embedder(Protocol):
    dimensions: int

    @property
    def model_id(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Deterministic, dependency-free embedder (signed feature hashing of words and char
    4-grams). Used for tests and offline runs; not a substitute for a trained model."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    @property
    def model_id(self) -> str:
        return f"hashing-{self.dimensions}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in tokenize(text):
            self._add(vector, f"w:{word}", 1.0)
            if len(word) >= 5:
                padded = f"^{word}$"
                for i in range(len(padded) - 3):
                    self._add(vector, f"g:{padded[i : i + 4]}", 0.5)
        norm = math.sqrt(sum(x * x for x in vector))
        return vector if norm == 0 else [x / norm for x in vector]

    def _add(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(fold(feature).encode(), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        sign = 1.0 if (number >> 63) & 1 else -1.0
        vector[number % self.dimensions] += sign * weight


class OllamaEmbedder:
    """Embeddings from a local Ollama server (``/api/embed``, batched)."""

    def __init__(
        self,
        model: str,
        dimensions: int,
        *,
        base_url: str = "http://localhost:11434",
        timeout_s: float = 120.0,
        batch_size: int = 32,
        client: httpx.Client | None = None,
    ) -> None:
        self.dimensions = dimensions
        self._name = model
        self._base_url = base_url.rstrip("/")
        self._url = f"{self._base_url}/api/embed"
        self._timeout_s = timeout_s
        self._batch_size = max(1, batch_size)
        self._client = client or httpx.Client()

    @property
    def model_id(self) -> str:
        return f"ollama-{self._name}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(list(texts[start : start + self._batch_size])))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            response = self._client.post(
                self._url, json={"model": self._name, "input": batch}, timeout=self._timeout_s
            )
        except httpx.TimeoutException as error:
            raise EmbedderUnavailableError(
                f"Ollama embeddings timed out after {self._timeout_s}s at {self._url}; "
                "raise embeddings.timeout_s (the first call loads the model)"
            ) from error
        except httpx.HTTPError as error:
            raise EmbedderUnavailableError(
                f"cannot reach Ollama at {self._base_url} ({error or type(error).__name__}); "
                "start it with `ollama serve`, set OLLAMA_BASE_URL, or use "
                "embeddings.provider 'hashing'"
            ) from error
        if response.status_code == 404:
            raise EmbedderUnavailableError(
                f"embedding model '{self._name}' is not available in Ollama; "
                f"run `ollama pull {self._name}`"
            )
        if response.status_code >= 400:
            raise EmbedderUnavailableError(
                f"Ollama embeddings failed with HTTP {response.status_code}: {response.text[:300]}"
            )
        try:
            vectors = [[float(x) for x in v] for v in response.json()["embeddings"]]
        except (ValueError, KeyError, TypeError) as error:
            raise EmbedderUnavailableError(
                f"unexpected Ollama embeddings response: {response.text[:200]}"
            ) from error
        if len(vectors) != len(batch):
            raise EmbedderUnavailableError(
                f"Ollama returned {len(vectors)} embeddings for {len(batch)} inputs"
            )
        for vector in vectors:
            if len(vector) != self.dimensions:
                raise EmbedderUnavailableError(
                    f"model '{self._name}' returned {len(vector)}-dimensional vectors but "
                    f"embeddings.dimensions is {self.dimensions}; fix the config"
                )
        return vectors


def build_embedder(config: EmbeddingConfig, ollama: OllamaConfig | None = None) -> Embedder:
    if config.provider == "hashing":
        return HashingEmbedder(config.dimensions)
    return OllamaEmbedder(
        config.model,
        config.dimensions,
        base_url=(ollama or OllamaConfig()).base_url,
        timeout_s=config.timeout_s,
        batch_size=config.batch_size,
    )
