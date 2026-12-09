"""Anthropic Messages API adapter."""

from __future__ import annotations

from typing import Any

import anthropic

from riskagent.llm.base import LLMProviderError, LLMResponse, LLMTimeoutError


class AnthropicClient:
    def __init__(
        self,
        model: str,
        timeout_s: float,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._timeout_s = timeout_s
        # Retries are owned by ResilientLLM, so the SDK's own retrying is disabled.
        self._client = client or anthropic.Anthropic(api_key=api_key, max_retries=0)

    def complete(
        self,
        *,
        system: str,
        user: str,
        task: str,
        max_tokens: int = 2048,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        try:
            message = self._client.messages.create(
                model=self._model,
                system=system,
                messages=[{"role": "user", "content": user}],
                max_tokens=max_tokens,
                timeout=self._timeout_s,
            )
        except anthropic.APITimeoutError as error:
            raise LLMTimeoutError(str(error)) from error
        except anthropic.APIError as error:
            raise LLMProviderError(str(error)) from error

        text = "".join(
            getattr(block, "text", "")
            for block in message.content
            if getattr(block, "type", None) == "text"
        )
        return LLMResponse(
            text=text,
            model=self._model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )
