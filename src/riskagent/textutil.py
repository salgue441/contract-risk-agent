"""Small text helpers shared by guards and retrieval."""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    (
        "a al ante bajo con contra de del desde el ella en entre es esta este esto la las le les "
        "lo los me mi mas no o para pero por que se sin sobre su sus te tu un una uno unos unas y "
        "ya como cual cuales cuando donde son ser sea sera seran han hay"
    ).split()
)


def fold(text: str) -> str:
    """Lowercase and strip accents."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def tokenize(text: str) -> list[str]:
    """Folded word tokens without stopwords or single characters."""
    return [w for w in _WORD.findall(fold(text)) if w not in _STOPWORDS and len(w) > 1]


def stem(token: str, length: int = 6) -> str:
    """Crude prefix stemmer, good enough to match Spanish inflections in a small corpus."""
    return token[:length]
