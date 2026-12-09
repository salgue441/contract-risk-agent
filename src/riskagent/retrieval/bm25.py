"""Minimal BM25 over a small in-memory corpus."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


def bm25_scores(
    query_terms: Sequence[str],
    documents: Sequence[Sequence[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    if not documents:
        return []
    n_docs = len(documents)
    avg_len = sum(len(d) for d in documents) / n_docs or 1.0
    doc_freq: Counter[str] = Counter()
    for doc in documents:
        doc_freq.update(set(doc))

    scores: list[float] = []
    for doc in documents:
        counts = Counter(doc)
        score = 0.0
        for term in set(query_terms):
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            idf = math.log(1 + (n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avg_len))
        scores.append(score)
    return scores
