import time
from typing import Any

from pydantic import BaseModel, ConfigDict

from riskagent.tools.registry import ToolRegistry, ToolSpec


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


def _spec(name: str = "echo", handler: Any = None, timeout_s: float = 1.0) -> ToolSpec:
    return ToolSpec(
        name=name,
        description="Echo text",
        args_model=EchoArgs,
        handler=handler or (lambda args: {"echo": args.text}),
        timeout_s=timeout_s,
    )


def test_invokes_registered_tool_with_validated_args() -> None:
    registry = ToolRegistry()
    registry.register(_spec())
    result = registry.invoke("echo", {"text": "hola"})
    assert result.ok
    assert result.data == {"echo": "hola"}
    assert result.duration_ms >= 0


def test_invalid_arguments_return_validation_error_without_calling_handler() -> None:
    calls: list[object] = []
    registry = ToolRegistry()
    registry.register(_spec(handler=lambda args: calls.append(args)))
    result = registry.invoke("echo", {"text": "x", "extra": 1})
    assert not result.ok
    assert result.error_code == "validation"
    assert calls == []


def test_unknown_tool_is_an_error_result() -> None:
    result = ToolRegistry().invoke("missing", {})
    assert not result.ok
    assert result.error_code == "unknown_tool"


def test_slow_tool_times_out_without_blocking() -> None:
    registry = ToolRegistry()
    registry.register(_spec(handler=lambda args: time.sleep(0.5), timeout_s=0.05))
    started = time.perf_counter()
    result = registry.invoke("echo", {"text": "x"})
    assert not result.ok
    assert result.error_code == "timeout"
    assert time.perf_counter() - started < 0.3


def test_handler_exception_becomes_error_result() -> None:
    def boom(args: EchoArgs) -> None:
        raise RuntimeError("fallo interno")

    registry = ToolRegistry()
    registry.register(_spec(handler=boom))
    result = registry.invoke("echo", {"text": "x"})
    assert not result.ok
    assert result.error_code == "execution_error"
    assert "fallo interno" in (result.error_message or "")


def test_duplicate_registration_is_rejected() -> None:
    registry = ToolRegistry()
    registry.register(_spec())
    try:
        registry.register(_spec())
    except ValueError as error:
        assert "echo" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_specs_expose_json_schema_for_the_model() -> None:
    registry = ToolRegistry()
    registry.register(_spec())
    [spec] = registry.describe()
    assert spec["name"] == "echo"
    assert spec["input_schema"]["properties"]["text"]["type"] == "string"
