from typing import Any

import pytest
from pydantic import BaseModel

from riskagent.llm.base import LLMResponse
from riskagent.llm.structured import StructuredOutputError, complete_structured, parse_json_object


class Answer(BaseModel):
    value: int


class Scripted:
    def __init__(self, *texts: str) -> None:
        self._texts = list(texts)
        self.users: list[str] = []
        self.schemas: list[dict[str, Any] | None] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        task: str,
        max_tokens: int = 2048,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.users.append(user)
        self.schemas.append(response_schema)
        return LLMResponse(text=self._texts.pop(0), model="m", input_tokens=5, output_tokens=3)


def test_parse_plain_json() -> None:
    assert parse_json_object('{"a": 1}') == {"a": 1}


def test_parse_json_inside_markdown_fence_with_prose() -> None:
    text = 'Aquí está:\n```json\n{"a": [1, 2]}\n```\nListo.'
    assert parse_json_object(text) == {"a": [1, 2]}


def test_parse_rejects_text_without_json() -> None:
    with pytest.raises(StructuredOutputError):
        parse_json_object("sin json")


def test_complete_structured_returns_model_and_usage() -> None:
    llm = Scripted('{"value": 3}')
    parsed, responses = complete_structured(llm, Answer, system="s", user="u", task="t")
    assert parsed == Answer(value=3)
    assert len(responses) == 1


def test_invalid_output_is_retried_once_with_error_feedback() -> None:
    llm = Scripted('{"value": "no"}', '{"value": 4}')
    parsed, responses = complete_structured(llm, Answer, system="s", user="pregunta", task="t")
    assert parsed.value == 4
    assert len(responses) == 2
    assert "value" in llm.users[1]
    assert "pregunta" in llm.users[1]


def test_raises_after_retries_are_exhausted() -> None:
    llm = Scripted("x", "y")
    with pytest.raises(StructuredOutputError):
        complete_structured(llm, Answer, system="s", user="u", task="t", retries=1)


def test_the_models_json_schema_is_passed_to_the_client() -> None:
    llm = Scripted('{"value": 3}')
    complete_structured(llm, Answer, system="s", user="u", task="t")
    assert llm.schemas == [Answer.model_json_schema()]
