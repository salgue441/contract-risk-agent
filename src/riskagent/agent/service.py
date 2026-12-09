"""Public facade: one call per question, always producing a trace."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

from riskagent.agent.models import AgentAnswer
from riskagent.agent.run import RunContext
from riskagent.obs.tracer import TraceBuilder, TraceWriter


class RiskAgent:
    def __init__(
        self,
        graph: Any,
        writer: TraceWriter,
        prompt_version: str,
        today: Callable[[], date],
    ) -> None:
        self._graph = graph
        self._writer = writer
        self._prompt_version = prompt_version
        self._today = today

    def ask(self, question: str, thread_id: str = "default") -> AgentAnswer:
        trace = TraceBuilder(
            question=question, thread_id=thread_id, prompt_version=self._prompt_version
        )
        run = RunContext(trace=trace, today=self._today())
        config = {"configurable": {"thread_id": thread_id, "run": run}}
        try:
            self._graph.invoke({"question": question}, config)
        except Exception as error:
            trace.set_error(f"unhandled: {error}")
            raise
        finally:
            self._writer.write(trace.finish())
        assert run.answer is not None
        return run.answer
