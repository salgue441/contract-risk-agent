"""Dynamic context assembly under an explicit token budget.

The builder decides what stays out and records why. Untrusted text is rendered inside
delimited data blocks so it cannot masquerade as instructions or close its own block.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from html import escape
from typing import Protocol


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class ApproxTokenCounter:
    """~4 characters per token. Rounds up, so sums of parts never undercount."""

    def count(self, text: str) -> int:
        return math.ceil(len(text) / 4)


class ContextBudgetError(Exception):
    """A required item does not fit in the budget."""


@dataclass(frozen=True)
class ContextItem:
    item_id: str
    text: str
    score: float = 0.0
    required: bool = False


@dataclass(frozen=True)
class ContextSection:
    name: str
    priority: int
    items: tuple[ContextItem, ...] = ()


@dataclass(frozen=True)
class DropRecord:
    item_id: str
    section: str
    tokens: int
    reason: str


@dataclass(frozen=True)
class BuiltContext:
    text: str
    included: tuple[str, ...]
    drops: tuple[DropRecord, ...]
    tokens_used: int
    budget: int


_DELIMITER = re.compile(r"<(/?)(document|section)\b", re.IGNORECASE)


def _neutralize(text: str) -> str:
    """Break any delimiter-looking sequence inside untrusted text with a zero-width space."""
    return _DELIMITER.sub(lambda m: f"<​{m.group(1)}{m.group(2)}", text)


def _render_item(item: ContextItem) -> str:
    return f'<document id="{escape(item.item_id, quote=True)}">{_neutralize(item.text)}</document>'


class ContextBuilder:
    def __init__(self, budget: int, counter: TokenCounter | None = None) -> None:
        self._budget = budget
        self._counter = counter or ApproxTokenCounter()

    def build(
        self, sections: Iterable[ContextSection], excluded: Iterable[DropRecord] = ()
    ) -> BuiltContext:
        drops: list[DropRecord] = list(excluded)
        included: list[str] = []
        blocks: list[str] = []
        used = 0

        for section in sorted(sections, key=lambda s: s.priority):
            opening = f'<section name="{escape(section.name, quote=True)}">\n'
            closing = "\n</section>"
            wrapper_cost = self._counter.count(opening) + self._counter.count(closing)
            ranked = sorted(section.items, key=lambda i: (not i.required, -i.score))
            rendered: list[str] = []

            for item in ranked:
                text = _render_item(item)
                cost = self._counter.count(text)
                extra = 0 if rendered else wrapper_cost
                if used + cost + extra <= self._budget:
                    rendered.append(text)
                    included.append(item.item_id)
                    used += cost + extra
                elif item.required:
                    raise ContextBudgetError(
                        f"required item '{item.item_id}' needs {cost + extra} tokens; "
                        f"{self._budget - used} left of {self._budget}"
                    )
                else:
                    drops.append(DropRecord(item.item_id, section.name, cost, "budget"))

            if rendered:
                blocks.append(opening + "\n".join(rendered) + closing)

        return BuiltContext(
            text="\n".join(blocks),
            included=tuple(included),
            drops=tuple(drops),
            tokens_used=used,
            budget=self._budget,
        )
