"""Split a contract into one chunk per clause (never by fixed length).

Accepted clause headers (case-insensitive, accent optional): ``Cláusula 3.``, ``CLÁUSULA 3 -``,
``Cláusula 14 bis.``, ``Cláusula Primera.`` and a bare upper-case ordinal such as ``PRIMERA.``.
The contract id comes from the document's own title line (``C-04 — Título``, optionally behind a
Markdown ``#``) and falls back to the file stem. The title line is not part of any chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from riskagent.domain.models import Chunk, DocKind

PARTY_CLAUSE = "partes"

_ORDINALS = (
    "primera segunda tercera cuarta quinta sexta septima octava novena decima "
    "decimoprimera decimosegunda decimotercera decimocuarta decimoquinta decimosexta "
    "decimoseptima decimoctava decimonovena vigesima"
).split()
_ORDINAL_NUMBER = {word: str(i) for i, word in enumerate(_ORDINALS, start=1)}
_ORDINAL_NUMBER["undecima"] = "11"
_ORDINAL_NUMBER["duodecima"] = "12"
_WORDS = [*_ORDINALS, "undecima", "duodecima"]


def _accented(word: str) -> str:
    return "".join(f"[{c}{c.translate(_ACCENT)}]" if c in "aeiou" else c for c in word)


_ACCENT = str.maketrans("aeiouAEIOU", "áéíóúÁÉÍÓÚ")
_ORDINAL_ALT = "|".join(_accented(w) for w in _WORDS)
_ORDINAL_UPPER = "|".join(_accented(w.upper()) for w in _WORDS)

_SEP = r"[.:)\-–—]+"
_NUMBERED = re.compile(
    rf"^Cl[aá]usula\s+(?P<label>\d+(?:\s*(?:bis|ter|qu[aá]ter))?)\s*{_SEP}\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
_ORDINAL_AFTER_WORD = re.compile(
    rf"^Cl[aá]usula\s+(?P<word>{_ORDINAL_ALT})\s*{_SEP}\s*(?P<rest>.*)$", re.IGNORECASE
)
_ORDINAL_BARE = re.compile(rf"^(?P<word>{_ORDINAL_UPPER})\s*{_SEP}\s*(?P<rest>.*)$")
_TITLE_ID = re.compile(
    r"^#*\s*(?P<id>[A-Za-z]{1,10}-\d+[A-Za-z]?)\s*(?:[—–:]|\s-)\s*(?P<title>.+)$"
)
_FOLD = str.maketrans("áéíóúÁÉÍÓÚ", "aeiouAEIOU")


class ContractFormatError(ValueError):
    """A contract file does not follow the expected format."""


@dataclass(frozen=True)
class ContractDoc:
    doc_id: str
    title: str | None
    chunks: tuple[Chunk, ...]

    @property
    def clause_count(self) -> int:
        return sum(1 for c in self.chunks if c.kind is DocKind.CONTRACT)


def _normalize(parts: list[str]) -> str:
    return " ".join(" ".join(parts).split())


def _clause_header(line: str) -> tuple[str, str] | None:
    numbered = _NUMBERED.match(line)
    if numbered:
        return " ".join(numbered["label"].lower().split()), numbered["rest"]
    for pattern in (_ORDINAL_AFTER_WORD, _ORDINAL_BARE):
        match = pattern.match(line)
        if match:
            return _ORDINAL_NUMBER[match["word"].lower().translate(_FOLD)], match["rest"]
    return None


def _split(text: str) -> tuple[str | None, str | None, list[str], list[tuple[str, list[str]]]]:
    """Return (title id, title text, preamble lines, clauses)."""
    title_id: str | None = None
    title: str | None = None
    preamble: list[str] = []
    clauses: list[tuple[str, list[str]]] = []
    seen_content = False

    for raw_line in text.lstrip("\ufeff").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        header = _clause_header(line)
        if header:
            clauses.append((header[0], [header[1]]))
        elif clauses:
            clauses[-1][1].append(line)
        elif not seen_content and (match := _TITLE_ID.match(line)):
            title_id, title = match["id"].upper(), match["title"].strip()
        elif not line.startswith("#"):
            preamble.append(line)
        elif not seen_content and title is None:
            title = line.lstrip("#").strip()
        seen_content = True
    return title_id, title, preamble, clauses


def _chunks(doc_id: str, preamble: list[str], clauses: list[tuple[str, list[str]]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    if preamble:
        chunks.append(_chunk(doc_id, PARTY_CLAUSE, DocKind.PARTY, _normalize(preamble)))
    chunks.extend(
        _chunk(doc_id, label, DocKind.CONTRACT, _normalize(parts)) for label, parts in clauses
    )
    return chunks


def split_contract(doc_id: str, text: str) -> list[Chunk]:
    """Chunk a contract by clause header.

    Clause order is not trusted: a clause such as ``14 bis`` is chunked like any other so that
    downstream guards can inspect it. Text before the first clause (minus the title) becomes the
    party chunk.
    """
    _, _, preamble, clauses = _split(text)
    return _chunks(doc_id, preamble, clauses)


def parse_contract(stem: str, text: str) -> ContractDoc:
    """Parse a contract file; the id is the title line's id when present, else ``stem``."""
    title_id, title, preamble, clauses = _split(text)
    if not clauses:
        raise ContractFormatError(
            "no clauses found; expected headers like 'Cláusula 1. Objeto. ...' at line start"
        )
    doc_id = title_id or stem
    seen: set[str] = set()
    for label, _ in clauses:
        if label in seen:
            raise ContractFormatError(f"clause {label} appears twice in contract {doc_id}")
        seen.add(label)
    return ContractDoc(doc_id, title, tuple(_chunks(doc_id, preamble, clauses)))


def looks_like_contract(text: str) -> bool:
    return any(_clause_header(line.strip()) for line in text.splitlines())


def _chunk(doc_id: str, clause: str, kind: DocKind, text: str) -> Chunk:
    return Chunk(chunk_id=f"{doc_id}/{clause}", doc_id=doc_id, kind=kind, clause=clause, text=text)
