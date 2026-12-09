"""Retry with backoff on the primary model, then fall back to a secondary model."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from riskagent.llm.base import LLMClient, LLMError, LLMResponse, LLMUnavailableError


class ResilientLLM:
    def __init__(
        self,
        primary: LLMClient,
        fallback: LLMClient | None,
        max_retries: int = 1,
        backoff_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._max_retries = max_retries
        self._backoff_s = backoff_s
        self._sleep = sleep

    def complete(
        self,
        *,
        system: str,
        user: str,
        task: str,
        max_tokens: int = 2048,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        errors: list[str] = []
        for attempt in range(self._max_retries + 1):
            try:
                return self._primary.complete(
                    system=system,
                    user=user,
                    task=task,
                    max_tokens=max_tokens,
                    response_schema=response_schema,
                )
            except LLMError as error:
                errors.append(f"primary: {error}")
                if attempt < self._max_retries:
                    self._sleep(self._backoff_s * 2**attempt)

        if self._fallback is not None:
            try:
                response = self._fallback.complete(
                    system=system,
                    user=user,
                    task=task,
                    max_tokens=max_tokens,
                    response_schema=response_schema,
                )
                return replace(response, fallback_used=True)
            except LLMError as error:
                errors.append(f"fallback: {error}")

        raise LLMUnavailableError("; ".join(errors))
