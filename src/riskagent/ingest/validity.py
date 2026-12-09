"""Validity rules. Policies are valid in the half-open window [valid_from, valid_to)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

from riskagent.domain.models import Chunk, DocKind


def is_valid_on(chunk: Chunk, as_of: date) -> bool:
    """Contract chunks are always valid. Policies fail closed when they lack a start date."""
    if chunk.kind is not DocKind.POLICY:
        return True
    if chunk.valid_from is None:
        return False
    return chunk.valid_from <= as_of and (chunk.valid_to is None or as_of < chunk.valid_to)


def filter_valid(chunks: Iterable[Chunk], as_of: date) -> list[Chunk]:
    return [chunk for chunk in chunks if is_valid_on(chunk, as_of)]
