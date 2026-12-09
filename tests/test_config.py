from pathlib import Path

import pytest
from pydantic import ValidationError

from riskagent.config import load_config

YAML = """
llm:
  primary: {provider: ollama, model: qwen3:8b, timeout_s: 20}
  fallback: {provider: ollama, model: granite3.3:8b}
retrieval: {top_k_policies: 4}
context: {budget_tokens: 5000}
"""


def test_loads_values_from_yaml_and_applies_defaults(tmp_path: Path) -> None:
    path = tmp_path / "app.yaml"
    path.write_text(YAML, encoding="utf-8")
    config = load_config(path, env={})
    assert config.llm.primary.model == "qwen3:8b"
    assert config.llm.primary.timeout_s == 20
    assert config.llm.fallback is not None
    assert config.llm.fallback.model == "granite3.3:8b"
    assert config.retrieval.top_k_policies == 4
    assert config.retrieval.rrf_k == 60
    assert config.context.budget_tokens == 5000
    assert config.store.kind == "memory"


def test_llm_mode_mock_overrides_provider_without_touching_the_file(tmp_path: Path) -> None:
    path = tmp_path / "app.yaml"
    path.write_text(YAML, encoding="utf-8")
    config = load_config(path, env={"LLM_MODE": "mock"})
    assert config.llm.primary.provider == "mock"
    assert config.llm.fallback is None


def test_database_url_selects_pgvector_store(tmp_path: Path) -> None:
    path = tmp_path / "app.yaml"
    path.write_text(YAML, encoding="utf-8")
    config = load_config(path, env={"DATABASE_URL": "postgresql://u:p@h/db", "STORE": "pgvector"})
    assert config.store.kind == "pgvector"
    assert config.store.database_url == "postgresql://u:p@h/db"


def test_missing_file_gives_defaults() -> None:
    config = load_config(Path("/nonexistent/app.yaml"), env={})
    assert config.prompts_version == "v2"
    assert config.llm.primary.provider == "ollama"
    assert config.embeddings.provider == "ollama"
    assert config.embeddings.model == "bge-m3"
    assert config.embeddings.dimensions == 1024
    assert config.ollama.base_url == "http://localhost:11434"
    assert config.ollama.num_ctx == 8192
    assert config.llm.primary.input_price_per_mtok == 0.0


def test_llm_mode_mock_forces_hashing_embeddings() -> None:
    config = load_config(None, env={"LLM_MODE": "mock"})
    assert config.embeddings.provider == "hashing"


def test_hashing_embeddings_can_be_chosen_deliberately() -> None:
    config = load_config(None, env={"EMBEDDINGS_PROVIDER": "hashing"})
    assert config.embeddings.provider == "hashing"
    assert config.llm.primary.provider == "ollama"


def test_ollama_base_url_comes_from_the_environment() -> None:
    config = load_config(None, env={"OLLAMA_BASE_URL": "http://host.docker.internal:11434"})
    assert config.ollama.base_url == "http://host.docker.internal:11434"


def test_shipped_config_defaults_to_ollama() -> None:
    config = load_config(Path("config/app.yaml"), env={})
    assert config.llm.primary.provider == "ollama"
    assert config.llm.fallback is not None
    assert config.llm.fallback.provider == "ollama"
    assert config.embeddings.provider == "ollama"


def test_review_mode_defaults_to_clause_and_can_be_switched(tmp_path: Path) -> None:
    assert load_config(None, env={}).review.mode == "clause"
    path = tmp_path / "app.yaml"
    path.write_text("review: {mode: contract}\n", encoding="utf-8")
    assert load_config(path, env={}).review.mode == "contract"


def test_review_mode_rejects_unknown_values(tmp_path: Path) -> None:
    path = tmp_path / "app.yaml"
    path.write_text("review: {mode: paragraph}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path, env={})


def test_shipped_config_reviews_by_clause_with_the_v2_prompts() -> None:
    config = load_config(Path("config/app.yaml"), env={})
    assert config.review.mode == "clause"
    assert config.review.confirm_findings is True
    assert config.prompts_version == "v2"
