"""Ollama adapter (native ``/api/chat``, non-streaming) for local models."""

from __future__ import annotations

from typing import Any

import httpx

from riskagent.llm.base import LLMProviderError, LLMResponse, LLMTimeoutError

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_NUM_CTX = 8192


class OllamaClient:
    def __init__(
        self,
        model: str,
        timeout_s: float,
        *,
        base_url: str = DEFAULT_BASE_URL,
        num_ctx: int = DEFAULT_NUM_CTX,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._timeout_s = timeout_s
        self._num_ctx = num_ctx
        self._url = base_url.rstrip("/") + "/api/chat"
        self._client = client or httpx.Client()
        # Models without thinking support reject "think"; once seen, stop sending it.
        self._send_think = True

    def complete(
        self,
        *,
        system: str,
        user: str,
        task: str,
        max_tokens: int = 2048,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            # Every call in this codebase expects a JSON object; a schema constrains decoding.
            "format": response_schema if response_schema else "json",
            "options": {
                "temperature": 0,
                "num_ctx": self._num_ctx,  # Ollama's default context silently truncates prompts
                "num_predict": max_tokens,
            },
        }
        if self._send_think:
            payload["think"] = False

        response = self._post(payload)
        if response.status_code == 400 and self._send_think and "think" in response.text.lower():
            self._send_think = False
            payload.pop("think")
            response = self._post(payload)
        if response.status_code >= 400:
            raise LLMProviderError(self._http_error(response))

        try:
            body = response.json()
            text = body["message"]["content"]
        except (ValueError, KeyError, TypeError) as error:
            raise LLMProviderError(f"unexpected Ollama response: {response.text[:200]}") from error
        return LLMResponse(
            text=text,
            model=self._model,
            input_tokens=int(body.get("prompt_eval_count") or 0),
            output_tokens=int(body.get("eval_count") or 0),
        )

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        try:
            return self._client.post(self._url, json=payload, timeout=self._timeout_s)
        except httpx.TimeoutException as error:
            raise LLMTimeoutError(f"Ollama timed out after {self._timeout_s}s") from error
        except httpx.HTTPError as error:
            raise LLMProviderError(
                f"cannot reach Ollama at {self._url}: {error or type(error).__name__}"
            ) from error

    def _http_error(self, response: httpx.Response) -> str:
        detail = response.text[:300]
        hint = f" (run `ollama pull {self._model}`)" if response.status_code == 404 else ""
        return f"Ollama HTTP {response.status_code}: {detail}{hint}"
