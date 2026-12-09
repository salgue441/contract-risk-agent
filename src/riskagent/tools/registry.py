"""Declarative tool registry: a tool is a schema plus a function. Adding one never touches
the agent loop."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], Any]
    timeout_s: float = 2.0


@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    data: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    duration_ms: float = 0.0


class ToolRegistry:
    def __init__(self, max_workers: int = 4) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tool")

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "input_schema": spec.args_model.model_json_schema(),
            }
            for spec in self._tools.values()
        ]

    def invoke(self, name: str, raw_args: dict[str, Any]) -> ToolResult:
        """Validate, run with a timeout, and never raise: failures are returned as results."""
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(name, ok=False, error_code="unknown_tool", error_message=name)
        try:
            args = spec.args_model.model_validate(raw_args)
        except ValidationError as error:
            return ToolResult(name, ok=False, error_code="validation", error_message=str(error))

        started = time.perf_counter()
        future = self._executor.submit(spec.handler, args)
        try:
            output = future.result(timeout=spec.timeout_s)
        except Exception as error:  # noqa: BLE001 - tool failures must never escape
            elapsed = _elapsed_ms(started)
            if not future.done():
                future.cancel()
                return ToolResult(
                    name,
                    ok=False,
                    error_code="timeout",
                    error_message=f"no response within {spec.timeout_s}s",
                    duration_ms=elapsed,
                )
            return ToolResult(
                name,
                ok=False,
                error_code="execution_error",
                error_message=str(error),
                duration_ms=elapsed,
            )
        data = output.model_dump(mode="json") if isinstance(output, BaseModel) else output
        return ToolResult(name, ok=True, data=data, duration_ms=_elapsed_ms(started))


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
