from pathlib import Path

from riskagent.config import load_config

YAML = """
llm:
  primary: {provider: anthropic, model: claude-sonnet-5-5, timeout_s: 20}
  fallback: {provider: anthropic, model: claude-haiku-5-5}
retrieval: {top_k_policies: 4}
context: {budget_tokens: 5000}
"""


def test_loads_values_from_yaml_and_applies_defaults(tmp_path: Path) -> None:
    path = tmp_path / "app.yaml"
    path.write_text(YAML, encoding="utf-8")
    config = load_config(path, env={})
    assert config.llm.primary.model == "claude-sonnet-5-5"
    assert config.llm.primary.timeout_s == 20
    assert config.llm.fallback is not None
    assert config.llm.fallback.model == "claude-haiku-5-5"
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
    assert config.prompts_version == "v1"
    assert config.llm.primary.provider == "anthropic"
