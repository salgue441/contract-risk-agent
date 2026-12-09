from riskagent.domain.models import Chunk, DocKind
from riskagent.retrieval.fusion import reciprocal_rank_fusion
from riskagent.retrieval.store import ScoredChunk


def _chunk(chunk_id: str) -> Chunk:
    return Chunk(chunk_id=chunk_id, doc_id="D", kind=DocKind.POLICY, clause=chunk_id, text="t")


def _ranking(*ids: str) -> list[ScoredChunk]:
    return [ScoredChunk(_chunk(i), score=1.0 / (n + 1)) for n, i in enumerate(ids)]


def test_items_ranked_high_by_both_retrievers_win() -> None:
    hits = reciprocal_rank_fusion(
        vector=_ranking("a", "b", "c"), text=_ranking("b", "a", "d"), rrf_k=60, top_k=4
    )
    assert [h.chunk.chunk_id for h in hits][:2] == ["a", "b"]


def test_item_found_by_only_one_retriever_is_still_returned() -> None:
    hits = reciprocal_rank_fusion(vector=_ranking("a"), text=_ranking("z"), rrf_k=60, top_k=5)
    assert {h.chunk.chunk_id for h in hits} == {"a", "z"}


def test_hits_expose_per_retriever_rank_and_score_for_traces() -> None:
    hits = reciprocal_rank_fusion(vector=_ranking("a", "b"), text=_ranking("b"), rrf_k=60, top_k=5)
    by_id = {h.chunk.chunk_id: h for h in hits}
    assert by_id["b"].vector_rank == 2
    assert by_id["b"].text_rank == 1
    assert by_id["a"].text_rank is None
    assert by_id["a"].vector_score == 1.0


def test_score_follows_the_rrf_formula() -> None:
    [hit] = reciprocal_rank_fusion(vector=_ranking("a"), text=_ranking("a"), rrf_k=60, top_k=1)
    assert hit.score == 2 / 61


def test_top_k_truncates_and_ties_break_by_chunk_id() -> None:
    hits = reciprocal_rank_fusion(vector=_ranking("b"), text=_ranking("a"), rrf_k=60, top_k=1)
    assert [h.chunk.chunk_id for h in hits] == ["a"]
