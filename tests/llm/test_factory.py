import pytest

from riskagent.config import LLMConfig, ModelSpec
from riskagent.llm.factory import LLMConfigError, build_llm
from riskagent.llm.mock import MockLLM


def test_mock_provider_uses_the_supplied_client() -> None:
    mock = MockLLM({"t": "ok"})
    config = LLMConfig(primary=ModelSpec(provider="mock"), fallback=None)
    llm = build_llm(config, env={}, mock=mock)
    assert llm.complete(system="s", user="u", task="t").text == "ok"


def test_mock_provider_without_a_client_is_a_configuration_error() -> None:
    config = LLMConfig(primary=ModelSpec(provider="mock"), fallback=None)
    with pytest.raises(LLMConfigError, match="mock"):
        build_llm(config, env={})


def test_real_provider_requires_an_api_key() -> None:
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        build_llm(LLMConfig(), env={})
