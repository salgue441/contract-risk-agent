"""Provider-agnostic LLM contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class LLMError(Exception):
    """Base class for LLM failures."""


class LLMTimeoutError(LLMError):
    """The provider did not answer in time."""


class LLMProviderError(LLMError):
    """The provider returned an error or could not be reached."""


class LLMUnavailableError(LLMError):
    """Primary and fallback models are both unavailable."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    fallback_used: bool = False


class LLMClient(Protocol):
    def complete(
        self, *, system: str, user: str, task: str, max_tokens: int = 2048
    ) -> LLMResponse: ...
