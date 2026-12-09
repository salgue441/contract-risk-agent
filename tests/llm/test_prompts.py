from pathlib import Path

import pytest

from riskagent.llm.prompts import PromptLoader, PromptNotFoundError


def test_loads_prompt_by_name_and_exposes_version(tmp_path: Path) -> None:
    (tmp_path / "v7").mkdir()
    (tmp_path / "v7" / "judge.md").write_text("Eres un revisor.", encoding="utf-8")
    loader = PromptLoader(tmp_path, version="v7")
    assert loader.get("judge") == "Eres un revisor."
    assert loader.version == "v7"


def test_missing_prompt_raises(tmp_path: Path) -> None:
    (tmp_path / "v1").mkdir()
    with pytest.raises(PromptNotFoundError, match="judge"):
        PromptLoader(tmp_path, version="v1").get("judge")


def test_real_prompts_exist(data_dir: Path) -> None:
    loader = PromptLoader(data_dir.parent / "config" / "prompts", version="v1")
    assert "JSON" in loader.get("judge")
    assert "JSON" in loader.get("policy_qa")
