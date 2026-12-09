"""Resolve which contract(s) a question is about, using ids, counterparty names and history."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from riskagent.domain.models import DocKind
from riskagent.retrieval.store import ChunkStore
from riskagent.textutil import tokenize

_CONTRACT_ID = re.compile(r"\bC-\d+\b")


@dataclass(frozen=True)
class Entities:
    contract_ids: tuple[str, ...] = ()


class EntityResolver:
    def __init__(self, store: ChunkStore) -> None:
        self._store = store

    def resolve(self, question: str, previous: Entities | None) -> Entities:
        found: list[str] = []
        for contract_id in _CONTRACT_ID.findall(question.upper()):
            if contract_id not in found:
                found.append(contract_id)
        for contract_id in self._by_counterparty(question):
            if contract_id not in found:
                found.append(contract_id)
        if found:
            return Entities(contract_ids=tuple(found))
        return previous or Entities()

    def _by_counterparty(self, question: str) -> list[str]:
        """Match tokens that appear in exactly one contract's party block (so generic words
        such as 'proveedor' or 'Legalario' never match)."""
        parties = self._store.list_chunks(doc_id=None, kinds={DocKind.PARTY}, as_of=None)
        tokens = {party.doc_id: set(tokenize(party.text)) for party in parties}
        counts = Counter(token for toks in tokens.values() for token in toks)
        question_tokens = set(tokenize(question))
        return [
            doc_id
            for doc_id, toks in tokens.items()
            if any(counts[t] == 1 and len(t) >= 4 and t in question_tokens for t in toks)
        ]
