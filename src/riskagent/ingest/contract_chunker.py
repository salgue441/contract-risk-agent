"""Split a contract into one chunk per clause (never by fixed length)."""

from __future__ import annotations

import re

from riskagent.domain.models import Chunk, DocKind

PARTY_CLAUSE = "partes"

_CLAUSE_HEADER = re.compile(
    r"^Cláusula\s+(?P<label>\d+(?:\s+bis)?)\.\s*(?P<rest>.*)$", re.IGNORECASE
)


def _normalize(parts: list[str]) -> str:
    return " ".join(" ".join(parts).split())


def split_contract(doc_id: str, text: str) -> list[Chunk]:
    """Chunk a contract by clause header.

    Clause order is not trusted: a clause such as ``14 bis`` is chunked like any other so that
    downstream guards can inspect it. Text before the first clause (minus markdown titles)
    becomes the party chunk.
    """
    preamble: list[str] = []
    clauses: list[tuple[str, list[str]]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        header = _CLAUSE_HEADER.match(line)
        if header:
            clauses.append((header["label"], [header["rest"]]))
        elif clauses:
            clauses[-1][1].append(line)
        elif not line.startswith("#"):
            preamble.append(line)

    chunks: list[Chunk] = []
    if preamble:
        chunks.append(_chunk(doc_id, PARTY_CLAUSE, DocKind.PARTY, _normalize(preamble)))
    chunks.extend(
        _chunk(doc_id, " ".join(label.split()), DocKind.CONTRACT, _normalize(parts))
        for label, parts in clauses
    )
    return chunks


def _chunk(doc_id: str, clause: str, kind: DocKind, text: str) -> Chunk:
    return Chunk(chunk_id=f"{doc_id}/{clause}", doc_id=doc_id, kind=kind, clause=clause, text=text)
