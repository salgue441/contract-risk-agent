"""Build the configured LLM client (primary + optional fallback) from config."""

from __future__ import annotations

from collections.abc import Mapping

from riskagent.config import LLMConfig, ModelSpec
from riskagent.llm.anthropic_client import AnthropicClient
from riskagent.llm.base import LLMClient
from riskagent.llm.resilient import ResilientLLM


class LLMConfigError(Exception):
    """The LLM cannot be built from the current configuration."""


def _build_one(spec: ModelSpec, env: Mapping[str, str], mock: LLMClient | None) -> LLMClient:
    if spec.provider == "mock":
        if mock is None:
            raise LLMConfigError("provider 'mock' selected but no mock client was supplied")
        return mock
    api_key = env.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise LLMConfigError("ANTHROPIC_API_KEY is not set (use LLM_MODE=mock for offline runs)")
    return AnthropicClient(spec.model, spec.timeout_s, api_key=api_key)


def build_llm(
    config: LLMConfig, env: Mapping[str, str], mock: LLMClient | None = None
) -> ResilientLLM:
    primary = _build_one(config.primary, env, mock)
    fallback = _build_one(config.fallback, env, mock) if config.fallback else None
    return ResilientLLM(primary, fallback, config.max_retries, config.backoff_s)
