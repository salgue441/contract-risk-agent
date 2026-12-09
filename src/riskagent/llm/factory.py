"""Build the configured LLM client (primary + optional fallback) from config."""

from __future__ import annotations

from collections.abc import Mapping

from riskagent.config import LLMConfig, ModelSpec, OllamaConfig
from riskagent.llm.base import LLMClient
from riskagent.llm.ollama_client import OllamaClient
from riskagent.llm.resilient import ResilientLLM


class LLMConfigError(Exception):
    """The LLM cannot be built from the current configuration."""


def _build_one(
    spec: ModelSpec, env: Mapping[str, str], mock: LLMClient | None, ollama: OllamaConfig
) -> LLMClient:
    if spec.provider == "mock":
        if mock is None:
            raise LLMConfigError("provider 'mock' selected but no mock client was supplied")
        return mock
    if spec.provider == "ollama":
        return OllamaClient(
            spec.model, spec.timeout_s, base_url=ollama.base_url, num_ctx=ollama.num_ctx
        )
    api_key = env.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "provider 'anthropic' needs ANTHROPIC_API_KEY (or use provider 'ollama', LLM_MODE=mock)"
        )
    try:
        from riskagent.llm.anthropic_client import AnthropicClient
    except ImportError as error:
        raise LLMConfigError(
            "provider 'anthropic' needs the SDK: pip install 'riskagent[anthropic]'"
        ) from error
    return AnthropicClient(spec.model, spec.timeout_s, api_key=api_key)


def build_llm(
    config: LLMConfig,
    env: Mapping[str, str],
    mock: LLMClient | None = None,
    ollama: OllamaConfig | None = None,
) -> ResilientLLM:
    ollama = ollama or OllamaConfig()
    primary = _build_one(config.primary, env, mock, ollama)
    fallback = _build_one(config.fallback, env, mock, ollama) if config.fallback else None
    return ResilientLLM(primary, fallback, config.max_retries, config.backoff_s)
