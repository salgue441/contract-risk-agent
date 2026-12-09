"""Hybrid retrieval: semantic + keyword search, fused with RRF."""

from __future__ import annotations

from collections.abc import Collection
from datetime import date

from riskagent.domain.models import DocKind
from riskagent.retrieval.embeddings import Embedder
from riskagent.retrieval.fusion import RetrievalHit, reciprocal_rank_fusion
from riskagent.retrieval.store import ChunkStore


class HybridRetriever:
    def __init__(
        self, store: ChunkStore, embedder: Embedder, rrf_k: int = 60, candidate_k: int = 10
    ) -> None:
        self.store = store
        self._embedder = embedder
        self._rrf_k = rrf_k
        self._candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        *,
        as_of: date,
        kinds: Collection[DocKind] | None,
        top_k: int,
    ) -> list[RetrievalHit]:
        vector = self.store.search_vector(
            self._embedder.embed_query(query), k=self._candidate_k, as_of=as_of, kinds=kinds
        )
        text = self.store.search_text(query, k=self._candidate_k, as_of=as_of, kinds=kinds)
        return reciprocal_rank_fusion(vector=vector, text=text, rrf_k=self._rrf_k, top_k=top_k)
