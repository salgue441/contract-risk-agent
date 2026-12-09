"""Typed application configuration: YAML file plus a few environment overrides."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    provider: Literal["anthropic", "mock"] = "anthropic"
    model: str = "claude-sonnet-5-5"
    timeout_s: float = 30.0
    # Prices in USD per million tokens. Leave null until set; cost is then reported as unknown.
    input_price_per_mtok: float | None = None
    output_price_per_mtok: float | None = None


class LLMConfig(BaseModel):
    primary: ModelSpec = Field(default_factory=ModelSpec)
    fallback: ModelSpec | None = Field(default_factory=lambda: ModelSpec(model="claude-haiku-5-5"))
    max_retries: int = 1
    backoff_s: float = 1.0
    max_output_tokens: int = 2048


class RetrievalConfig(BaseModel):
    top_k_policies: int = 3
    candidate_k: int = 10
    rrf_k: int = 60


class ContextConfig(BaseModel):
    budget_tokens: int = 6000


class EmbeddingConfig(BaseModel):
    provider: Literal["fastembed", "hashing"] = "hashing"
    model: str = "intfloat/multilingual-e5-small"
    dimensions: int = 384


class StoreConfig(BaseModel):
    kind: Literal["memory", "pgvector"] = "memory"
    database_url: str | None = None


class AppConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    prompts_version: str = "v1"
    data_dir: Path = Path("data")
    prompts_dir: Path = Path("config/prompts")
    traces_dir: Path = Path("traces")


def load_config(path: Path | None = None, env: Mapping[str, str] | None = None) -> AppConfig:
    """Load config from YAML (optional), then apply environment overrides."""
    env = os.environ if env is None else env
    raw: dict[str, Any] = {}
    if path is not None and path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config = AppConfig.model_validate(raw)

    if env.get("LLM_MODE") == "mock":
        config.llm.primary = config.llm.primary.model_copy(update={"provider": "mock"})
        config.llm.fallback = None
    if env.get("RISKAGENT_DATA_DIR"):
        config.data_dir = Path(env["RISKAGENT_DATA_DIR"])
    if env.get("RISKAGENT_TRACES_DIR"):
        config.traces_dir = Path(env["RISKAGENT_TRACES_DIR"])
    if env.get("RISKAGENT_PROMPTS_DIR"):
        config.prompts_dir = Path(env["RISKAGENT_PROMPTS_DIR"])
    if env.get("STORE"):
        config.store.kind = env["STORE"]  # type: ignore[assignment]
    if env.get("DATABASE_URL"):
        config.store.database_url = env["DATABASE_URL"]
    return config
