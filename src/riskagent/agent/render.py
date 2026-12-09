"""How chunks are labeled inside the model context (metadata the model must cite back)."""

from __future__ import annotations

from riskagent.domain.models import Chunk, DocKind


def render_policy(chunk: Chunk) -> str:
    return (
        f"[{chunk.doc_id} v{chunk.version} §{chunk.clause} severidad={chunk.severity}] {chunk.text}"
    )


def render_clause(chunk: Chunk) -> str:
    label = "partes" if chunk.kind is DocKind.PARTY else f"cláusula {chunk.clause}"
    return f"[{chunk.doc_id} {label}] {chunk.text}"
