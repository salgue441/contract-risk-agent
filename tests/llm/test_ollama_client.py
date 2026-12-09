import json
from typing import Any

import httpx
import pytest

from riskagent.llm.base import LLMProviderError, LLMResponse, LLMTimeoutError
from riskagent.llm.ollama_client import OllamaClient

_OK = {
    "model": "qwen3:8b",
    "message": {"role": "assistant", "content": '{"findings": []}'},
    "prompt_eval_count": 120,
    "eval_count": 9,
}


def _client(handler: Any, **kwargs: Any) -> OllamaClient:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaClient("qwen3:8b", 30, client=http, **kwargs)


def _recorder(reply: Any = None) -> tuple[list[httpx.Request], Any]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return reply(request) if callable(reply) else httpx.Response(200, json=reply or _OK)

    return seen, handler


def test_maps_text_model_and_token_counts() -> None:
    _, handler = _recorder()
    response = _client(handler).complete(system="s", user="u", task="t")
    assert response == LLMResponse(
        text='{"findings": []}', model="qwen3:8b", input_tokens=120, output_tokens=9
    )


def test_request_is_deterministic_non_streaming_with_explicit_context() -> None:
    seen, handler = _recorder()
    _client(handler, base_url="http://box:11434/", num_ctx=4096).complete(
        system="sys", user="usr", task="t", max_tokens=777
    )
    assert str(seen[0].url) == "http://box:11434/api/chat"
    body = json.loads(seen[0].content)
    assert body["model"] == "qwen3:8b"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert body["options"] == {"temperature": 0, "num_ctx": 4096, "num_predict": 777}


def test_default_context_is_8192() -> None:
    seen, handler = _recorder()
    _client(handler).complete(system="s", user="u", task="t")
    assert json.loads(seen[0].content)["options"]["num_ctx"] == 8192


def test_json_schema_is_sent_as_format() -> None:
    seen, handler = _recorder()
    schema = {"type": "object", "properties": {"findings": {"type": "array"}}}
    _client(handler).complete(system="s", user="u", task="t", response_schema=schema)
    assert json.loads(seen[0].content)["format"] == schema


def test_format_falls_back_to_plain_json() -> None:
    seen, handler = _recorder()
    _client(handler).complete(system="s", user="u", task="t")
    assert json.loads(seen[0].content)["format"] == "json"


def test_model_rejecting_think_is_retried_without_it_and_remembered() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        if "think" in json.loads(request.content):
            return httpx.Response(400, json={"error": "granite does not support thinking"})
        return httpx.Response(200, json=_OK)

    seen, handler = _recorder(reply)
    client = _client(handler)
    assert client.complete(system="s", user="u", task="t").text == '{"findings": []}'
    client.complete(system="s", user="u", task="t")
    bodies = [json.loads(r.content) for r in seen]
    assert ["think" in b for b in bodies] == [True, False, False]


def test_timeout_becomes_llm_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMTimeoutError):
        _client(handler).complete(system="s", user="u", task="t")


def test_per_request_timeout_comes_from_the_spec() -> None:
    seen, handler = _recorder()
    _client(handler).complete(system="s", user="u", task="t")
    assert seen[0].extensions["timeout"]["read"] == 30


def test_http_500_becomes_provider_error() -> None:
    with pytest.raises(LLMProviderError, match="500"):
        _client(lambda r: httpx.Response(500, json={"error": "boom"})).complete(
            system="s", user="u", task="t"
        )


def test_unknown_model_hints_at_pull() -> None:
    with pytest.raises(LLMProviderError, match="ollama pull qwen3:8b"):
        _client(lambda r: httpx.Response(404, json={"error": "model not found"})).complete(
            system="s", user="u", task="t"
        )


def test_connection_refused_becomes_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMProviderError, match="cannot reach Ollama"):
        _client(handler).complete(system="s", user="u", task="t")


def test_malformed_body_becomes_provider_error() -> None:
    with pytest.raises(LLMProviderError, match="unexpected"):
        _client(lambda r: httpx.Response(200, json={"nope": 1})).complete(
            system="s", user="u", task="t"
        )
