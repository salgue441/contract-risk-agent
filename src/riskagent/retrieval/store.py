"""Storage port for indexed chunks. Implementations must apply the validity filter *before*
ranking, so a repealed policy can never be ranked in."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from riskagent.domain.models import Chunk, DocKind


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class ChunkStore(Protocol):
    def upsert(
        self,
        source: str,
        content_hash: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Replace everything previously stored for ``source``."""
        ...

    def delete_source(self, source: str) -> None: ...

    def sources(self) -> dict[str, str]:
        """Map of source name to the content hash it was indexed with."""
        ...

    def search_vector(
        self,
        embedding: Sequence[float],
        *,
        k: int,
        as_of: date | None,
        kinds: Collection[DocKind] | None,
    ) -> list[ScoredChunk]: ...

    def search_text(
        self,
        query: str,
        *,
        k: int,
        as_of: date | None,
        kinds: Collection[DocKind] | None,
    ) -> list[ScoredChunk]: ...

    def list_chunks(
        self,
        *,
        doc_id: str | None,
        kinds: Collection[DocKind] | None,
        as_of: date | None,
    ) -> list[Chunk]:
        """Chunks in insertion order (clause order within a document)."""
        ...
