"""Versioned prompts kept outside the code (config/prompts/<version>/<name>.md)."""

from __future__ import annotations

from pathlib import Path


class PromptNotFoundError(FileNotFoundError):
    """The requested prompt file does not exist in the selected version."""


class PromptLoader:
    def __init__(self, root: Path, version: str) -> None:
        self._dir = root / version
        self.version = version

    def get(self, name: str) -> str:
        path = self._dir / f"{name}.md"
        if not path.exists():
            raise PromptNotFoundError(f"prompt '{name}' not found in version '{self.version}'")
        return path.read_text(encoding="utf-8").strip()
