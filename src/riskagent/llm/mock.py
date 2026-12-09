"""Deterministic LLM double for tests, offline demos and plumbing evaluation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from riskagent.context.builder import ApproxTokenCounter
from riskagent.llm.base import LLMProviderError, LLMResponse

# Offline runs: a clause (or contract) with no canned review has no findings. Documents added live
# after the canned responses were recorded must not crash mock mode.
MOCK_DEFAULTS: Mapping[str, str] = {
    "judge:": '{"findings": []}',
    "confirm:": '{"comparacion": "mock", "incumple": true}',
}


@dataclass(frozen=True)
class MockCall:
    task: str
    system: str
    user: str


class MockLLM:
    """Answers from a ``task -> text`` mapping or a ``(task, user) -> text`` callable.

    ``defaults`` maps a task *prefix* to the text returned when no exact entry exists; a task
    matching neither raises, so a typo in a test cannot pass silently.
    """

    def __init__(
        self,
        responses: Mapping[str, str] | Callable[[str, str], str],
        model: str = "mock",
        defaults: Mapping[str, str] | None = None,
    ) -> None:
        self._responses = responses
        self._model = model
        self._defaults = defaults or {}
        self._counter = ApproxTokenCounter()
        self.calls: list[MockCall] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        task: str,
        max_tokens: int = 2048,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(MockCall(task=task, system=system, user=user))
        if callable(self._responses):
            text = self._responses(task, user)
        elif task in self._responses:
            text = self._responses[task]
        else:
            default = next((v for p, v in self._defaults.items() if task.startswith(p)), None)
            if default is None:
                raise LLMProviderError(f"no mock response for task '{task}'")
            text = default
        return LLMResponse(
            text=text,
            model=self._model,
            input_tokens=self._counter.count(system) + self._counter.count(user),
            output_tokens=self._counter.count(text),
        )
