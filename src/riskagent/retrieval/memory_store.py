"""In-memory ChunkStore: the default for tests and local runs."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from datetime import date

from riskagent.domain.models import Chunk, DocKind
from riskagent.ingest.validity import is_valid_on
from riskagent.retrieval.bm25 import bm25_scores
from riskagent.retrieval.store import ScoredChunk
from riskagent.textutil import stem, tokenize


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _terms(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text)]


class InMemoryChunkStore:
    def __init__(self) -> None:
        self._entries: dict[str, tuple[Chunk, Sequence[float], str]] = {}
        self._hashes: dict[str, str] = {}

    def upsert(
        self,
        source: str,
        content_hash: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        self.delete_source(source)
        for chunk, vector in zip(chunks, embeddings, strict=True):
            self._entries[chunk.chunk_id] = (chunk, vector, source)
        self._hashes[source] = content_hash

    def delete_source(self, source: str) -> None:
        for chunk_id in [cid for cid, (_, _, src) in self._entries.items() if src == source]:
            del self._entries[chunk_id]
        self._hashes.pop(source, None)

    def sources(self) -> dict[str, str]:
        return dict(self._hashes)

    def _candidates(
        self, as_of: date | None, kinds: Collection[DocKind] | None
    ) -> list[tuple[Chunk, Sequence[float]]]:
        """Validity and kind filters run first, before any scoring."""
        return [
            (chunk, vector)
            for chunk, vector, _ in self._entries.values()
            if (as_of is None or is_valid_on(chunk, as_of))
            and (kinds is None or chunk.kind in kinds)
        ]

    def search_vector(
        self,
        embedding: Sequence[float],
        *,
        k: int,
        as_of: date | None,
        kinds: Collection[DocKind] | None,
    ) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(chunk, _cosine(embedding, vector))
            for chunk, vector in self._candidates(as_of, kinds)
        ]
        scored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return scored[:k]

    def search_text(
        self,
        query: str,
        *,
        k: int,
        as_of: date | None,
        kinds: Collection[DocKind] | None,
    ) -> list[ScoredChunk]:
        candidates = [chunk for chunk, _ in self._candidates(as_of, kinds)]
        scores = bm25_scores(_terms(query), [_terms(c.text) for c in candidates])
        scored = [ScoredChunk(c, s) for c, s in zip(candidates, scores, strict=True) if s > 0]
        scored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return scored[:k]

    def list_chunks(
        self,
        *,
        doc_id: str | None,
        kinds: Collection[DocKind] | None,
        as_of: date | None,
    ) -> list[Chunk]:
        return [
            chunk
            for chunk, _ in self._candidates(as_of, kinds)
            if doc_id is None or chunk.doc_id == doc_id
        ]
