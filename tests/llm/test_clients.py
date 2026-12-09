from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest

from riskagent.llm.anthropic_client import AnthropicClient
from riskagent.llm.base import (
    LLMProviderError,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
)
from riskagent.llm.mock import MockLLM
from riskagent.llm.pricing import estimate_cost
from riskagent.llm.resilient import ResilientLLM

_REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


class FakeMessages:
    def __init__(self, behavior: Any) -> None:
        self._behavior = behavior
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._behavior, Exception):
            raise self._behavior
        return self._behavior


def _fake_client(behavior: Any) -> SimpleNamespace:
    return SimpleNamespace(messages=FakeMessages(behavior))


def _message(text: str = "hola") -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=11, output_tokens=7),
    )


def test_anthropic_client_maps_text_and_usage() -> None:
    fake = _fake_client(_message("respuesta"))
    client = AnthropicClient(model="claude-x", timeout_s=5, client=fake)
    response = client.complete(system="s", user="u", task="t")
    assert response == LLMResponse(
        text="respuesta", model="claude-x", input_tokens=11, output_tokens=7
    )
    sent = fake.messages.calls[0]
    assert sent["model"] == "claude-x"
    assert sent["system"] == "s"
    assert sent["messages"] == [{"role": "user", "content": "u"}]
    assert sent["timeout"] == 5


def test_anthropic_timeout_becomes_llm_timeout_error() -> None:
    client = AnthropicClient(
        "m", 1, client=_fake_client(anthropic.APITimeoutError(request=_REQUEST))
    )
    with pytest.raises(LLMTimeoutError):
        client.complete(system="s", user="u", task="t")


def test_anthropic_api_error_becomes_provider_error() -> None:
    error = anthropic.APIConnectionError(request=_REQUEST)
    client = AnthropicClient("m", 1, client=_fake_client(error))
    with pytest.raises(LLMProviderError):
        client.complete(system="s", user="u", task="t")


class Flaky:
    def __init__(
        self, failures: int, error: Exception | None = None, model: str = "primary"
    ) -> None:
        self.failures = failures
        self.calls = 0
        self._error = error or LLMProviderError("boom")
        self._model = model

    def complete(self, *, system: str, user: str, task: str, max_tokens: int = 2048) -> LLMResponse:
        self.calls += 1
        if self.calls <= self.failures:
            raise self._error
        return LLMResponse(text="ok", model=self._model, input_tokens=1, output_tokens=1)


def test_resilient_retries_the_primary_with_backoff() -> None:
    sleeps: list[float] = []
    primary = Flaky(failures=1)
    llm = ResilientLLM(primary, fallback=None, max_retries=2, backoff_s=0.5, sleep=sleeps.append)
    response = llm.complete(system="s", user="u", task="t")
    assert response.text == "ok"
    assert primary.calls == 2
    assert sleeps == [0.5]
    assert not response.fallback_used


def test_resilient_uses_fallback_when_primary_keeps_failing() -> None:
    primary = Flaky(failures=99, error=LLMTimeoutError("slow"))
    fallback = Flaky(failures=0, model="fallback")
    llm = ResilientLLM(primary, fallback, max_retries=1, backoff_s=0, sleep=lambda s: None)
    response = llm.complete(system="s", user="u", task="t")
    assert response.model == "fallback"
    assert response.fallback_used
    assert primary.calls == 2


def test_resilient_raises_when_everything_fails() -> None:
    llm = ResilientLLM(Flaky(99), Flaky(99), max_retries=0, backoff_s=0, sleep=lambda s: None)
    with pytest.raises(LLMUnavailableError):
        llm.complete(system="s", user="u", task="t")


def test_mock_llm_returns_by_task_and_records_calls() -> None:
    llm = MockLLM({"judge:C-01": '{"findings": []}'})
    response = llm.complete(system="s", user="u", task="judge:C-01")
    assert response.text == '{"findings": []}'
    assert response.input_tokens > 0
    assert [c.task for c in llm.calls] == ["judge:C-01"]


def test_mock_llm_unknown_task_is_an_error() -> None:
    with pytest.raises(LLMProviderError, match="no mock response"):
        MockLLM({}).complete(system="s", user="u", task="other")


def test_cost_estimate_uses_per_million_token_prices() -> None:
    assert estimate_cost(1_000_000, 500_000, input_price=3.0, output_price=15.0) == 10.5


def test_cost_is_unknown_without_prices() -> None:
    assert estimate_cost(10, 10, input_price=None, output_price=None) is None
