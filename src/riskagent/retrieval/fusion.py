"""Reciprocal rank fusion of the vector and full-text rankings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from riskagent.domain.models import Chunk
from riskagent.retrieval.store import ScoredChunk


@dataclass(frozen=True)
class RetrievalHit:
    """A fused result, keeping each retriever's rank and score for the trace."""

    chunk: Chunk
    score: float
    vector_rank: int | None = None
    vector_score: float | None = None
    text_rank: int | None = None
    text_score: float | None = None


def reciprocal_rank_fusion(
    *,
    vector: Sequence[ScoredChunk],
    text: Sequence[ScoredChunk],
    rrf_k: int,
    top_k: int,
) -> list[RetrievalHit]:
    fused: dict[str, dict[str, object]] = {}

    def add(ranking: Sequence[ScoredChunk], prefix: str) -> None:
        for rank, item in enumerate(ranking, start=1):
            entry = fused.setdefault(item.chunk.chunk_id, {"chunk": item.chunk, "score": 0.0})
            entry["score"] = float(entry["score"]) + 1 / (rrf_k + rank)  # type: ignore[arg-type]
            entry[f"{prefix}_rank"] = rank
            entry[f"{prefix}_score"] = item.score

    add(vector, "vector")
    add(text, "text")
    hits = [
        RetrievalHit(
            chunk=e["chunk"],  # type: ignore[arg-type]
            score=float(e["score"]),  # type: ignore[arg-type]
            vector_rank=e.get("vector_rank"),  # type: ignore[arg-type]
            vector_score=e.get("vector_score"),  # type: ignore[arg-type]
            text_rank=e.get("text_rank"),  # type: ignore[arg-type]
            text_score=e.get("text_score"),  # type: ignore[arg-type]
        )
        for e in fused.values()
    ]
    hits.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
    return hits[:top_k]
