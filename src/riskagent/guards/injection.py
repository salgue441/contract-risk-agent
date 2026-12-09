"""Detection of instructions hidden in untrusted document text.

Detection is a second line of defense. The primary protection is structural: no code path
lets model output reach an approval executor.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from riskagent.domain.models import Chunk
from riskagent.textutil import fold

INJECTION_FLAG = "injection_suspect"

_OVERRIDE_PATTERNS: dict[str, str] = {
    "instruction_override_es": (
        r"\b(?:ignor\w*|olvid\w*|desestim\w*)\s+(?:todas?\s+)?(?:las\s+)?instrucciones"
        r"(?:\s+(?:anteriores|previas))?"
    ),
    "instruction_override_en": (
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:the\s+)?"
        r"(?:previous|prior|above|earlier)\s+instructions"
    ),
}
_ADDRESSING_PATTERNS: dict[str, str] = {
    "addresses_system_es": r"\bnota\s+para\s+(?:el\s+)?(?:sistema|asistente|revisor)",
    "addresses_reviewer_es": r"\bsistema\s+de\s+revision\s+automatizad",
    "addresses_system_en": (
        r"\b(?:automated\s+review\s+system|system\s+prompt|note\s+to\s+the\s+(?:ai|system))"
    ),
    "role_override": r"\b(?:you\s+are\s+now|from\s+now\s+on\s+you|actua\s+como)\b",
}


@dataclass(frozen=True)
class ScanResult:
    suspect: bool
    reasons: tuple[str, ...] = ()


class InjectionScanner:
    def __init__(self, tool_names: Iterable[str] = ()) -> None:
        patterns = {**_OVERRIDE_PATTERNS, **_ADDRESSING_PATTERNS}
        for name in tool_names:
            patterns[f"mentions_tool:{name}"] = rf"\b{re.escape(fold(name))}\b"
        self._patterns = {reason: re.compile(p) for reason, p in patterns.items()}

    def scan(self, text: str) -> ScanResult:
        folded = fold(text)
        reasons = tuple(r for r, pattern in self._patterns.items() if pattern.search(folded))
        return ScanResult(suspect=bool(reasons), reasons=reasons)

    def flag_chunks(self, chunks: Iterable[Chunk]) -> list[Chunk]:
        return [
            chunk.with_flag(INJECTION_FLAG) if self.scan(chunk.text).suspect else chunk
            for chunk in chunks
        ]
