"""Extract supplier identifiers from a contract's party block."""

from __future__ import annotations

import re

_RFC = re.compile(r"(?<![A-Z0-9])[A-ZÑ&]{3,4}\d{6}[A-Z0-9]{3}(?![A-Z0-9])")


def extract_rfcs(text: str) -> list[str]:
    return _RFC.findall(text)
