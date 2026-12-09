"""Embedding providers behind one small interface."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any, Protocol

from riskagent.config import EmbeddingConfig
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


class FastEmbedEmbedder:
    """Local multilingual model through fastembed (``pip install riskagent[embeddings]``)."""

    def __init__(self, model: str, dimensions: int) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as error:  # pragma: no cover - depends on optional extra
            raise EmbedderUnavailableError(
                "fastembed is not installed; install riskagent[embeddings] "
                "or set embeddings.provider to 'hashing'"
            ) from error
        self.dimensions = dimensions
        self._name = model
        self._is_e5 = "e5" in model.lower()
        self._model: Any = TextEmbedding(model_name=model)  # pragma: no cover

    @property
    def model_id(self) -> str:
        return f"fastembed-{self._name}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:  # pragma: no cover
        prefix = "passage: " if self._is_e5 else ""
        return [[float(x) for x in v] for v in self._model.embed([prefix + t for t in texts])]

    def embed_query(self, text: str) -> list[float]:  # pragma: no cover
        prefix = "query: " if self._is_e5 else ""
        return [float(x) for x in next(iter(self._model.embed([prefix + text])))]


def build_embedder(config: EmbeddingConfig) -> Embedder:
    if config.provider == "hashing":
        return HashingEmbedder(config.dimensions)
    return FastEmbedEmbedder(config.model, config.dimensions)
