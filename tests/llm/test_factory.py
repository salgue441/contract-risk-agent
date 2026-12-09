import pytest

from riskagent.config import LLMConfig, ModelSpec, OllamaConfig
from riskagent.llm.factory import LLMConfigError, build_llm
from riskagent.llm.mock import MockLLM
from riskagent.llm.ollama_client import OllamaClient


def test_mock_provider_uses_the_supplied_client() -> None:
    mock = MockLLM({"t": "ok"})
    config = LLMConfig(primary=ModelSpec(provider="mock"), fallback=None)
    llm = build_llm(config, env={}, mock=mock)
    assert llm.complete(system="s", user="u", task="t").text == "ok"


def test_mock_provider_without_a_client_is_a_configuration_error() -> None:
    config = LLMConfig(primary=ModelSpec(provider="mock"), fallback=None)
    with pytest.raises(LLMConfigError, match="mock"):
        build_llm(config, env={})


def test_default_config_builds_ollama_clients_without_any_key() -> None:
    llm = build_llm(LLMConfig(), env={}, ollama=OllamaConfig(base_url="http://x:1", num_ctx=4096))
    assert isinstance(llm._primary, OllamaClient)
    assert isinstance(llm._fallback, OllamaClient)


def test_anthropic_provider_requires_an_api_key() -> None:
    config = LLMConfig(primary=ModelSpec(provider="anthropic", model="claude-x"), fallback=None)
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        build_llm(config, env={})


def test_anthropic_provider_is_built_from_config_alone() -> None:
    pytest.importorskip("anthropic")
    config = LLMConfig(primary=ModelSpec(provider="anthropic", model="claude-x"), fallback=None)
    llm = build_llm(config, env={"ANTHROPIC_API_KEY": "k"})
    assert type(llm._primary).__name__ == "AnthropicClient"
