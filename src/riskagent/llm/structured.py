"""Structured output: extract JSON from model text and validate it against a Pydantic model."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from riskagent.llm.base import LLMClient, LLMResponse

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class StructuredOutputError(Exception):
    """The model did not return valid structured output."""


def parse_json_object(text: str) -> dict[str, Any]:
    candidates = [text.strip()]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.append(fenced.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise StructuredOutputError("no JSON object found in the model output")


def complete_structured[M: BaseModel](
    llm: LLMClient,
    model_cls: type[M],
    *,
    system: str,
    user: str,
    task: str,
    retries: int = 1,
    max_tokens: int = 2048,
) -> tuple[M, list[LLMResponse]]:
    """Call the model and validate; on failure retry with the error as feedback."""
    responses: list[LLMResponse] = []
    prompt = user
    last_error = "unknown error"
    schema = model_cls.model_json_schema()
    for _ in range(retries + 1):
        response = llm.complete(
            system=system,
            user=prompt,
            task=task,
            max_tokens=max_tokens,
            response_schema=schema,
        )
        responses.append(response)
        try:
            return model_cls.model_validate(parse_json_object(response.text)), responses
        except (StructuredOutputError, ValidationError) as error:
            last_error = str(error)
            prompt = (
                f"{user}\n\nTu respuesta anterior no fue válida: {last_error}\n"
                "Responde SOLO con un objeto JSON válido que cumpla el esquema indicado."
            )
    raise StructuredOutputError(last_error)
