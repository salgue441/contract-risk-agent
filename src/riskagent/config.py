"""Typed application configuration: YAML file plus a few environment overrides."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    provider: Literal["ollama", "anthropic", "mock"] = "ollama"
    model: str = "qwen3:8b"
    timeout_s: float = 120.0
    # Prices in USD per million tokens. Local models cost 0.0; null means unknown.
    input_price_per_mtok: float | None = 0.0
    output_price_per_mtok: float | None = 0.0


class OllamaConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    # Ollama's default context is small and silently truncates prompts.
    num_ctx: int = 8192


class LLMConfig(BaseModel):
    primary: ModelSpec = Field(default_factory=ModelSpec)
    fallback: ModelSpec | None = Field(default_factory=lambda: ModelSpec(model="granite3.3:8b"))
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
    provider: Literal["ollama", "hashing"] = "ollama"
    model: str = "bge-m3"
    dimensions: int = 1024
    timeout_s: float = 120.0
    batch_size: int = 32


class ReviewConfig(BaseModel):
    """How a contract review is split into model calls.

    ``clause``: one call per clause, against the policies retrieved for that clause (small,
    focused prompts; a failure only loses one clause). ``contract``: one call with the whole
    contract and all retrieved policies (fewer calls; needs a model that copes with long input).
    """

    mode: Literal["clause", "contract"] = "clause"
    # Clause mode only: each finding proposed for a clause is put to the model once more, alone,
    # as a yes/no decision against the single policy it cites; unconfirmed findings are dropped.
    # Costs one short call per proposed finding; trades some recall risk for precision.
    confirm_findings: bool = True


class StoreConfig(BaseModel):
    kind: Literal["memory", "pgvector"] = "memory"
    database_url: str | None = None


class AppConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    store: StoreConfig = Field(default_factory=StoreConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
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
        # Offline runs must not need Ollama for embeddings either.
        config.embeddings.provider = "hashing"
    if env.get("EMBEDDINGS_PROVIDER"):
        config.embeddings.provider = env["EMBEDDINGS_PROVIDER"]  # type: ignore[assignment]
    if env.get("OLLAMA_BASE_URL"):
        config.ollama.base_url = env["OLLAMA_BASE_URL"]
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
