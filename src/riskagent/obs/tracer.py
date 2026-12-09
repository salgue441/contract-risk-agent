"""Per-request tracing: one JSON document per question with spans, retrieval, drops, tool calls,
token usage, cost and guard events. Chunk text is never stored, only ids and scores."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from riskagent.context.builder import DropRecord
from riskagent.llm.base import LLMResponse
from riskagent.retrieval.fusion import RetrievalHit
from riskagent.tools.registry import ToolResult


class TraceWriter(Protocol):
    def write(self, trace: dict[str, Any]) -> None: ...


class TraceBuilder:
    def __init__(self, *, question: str, thread_id: str, prompt_version: str) -> None:
        self.trace_id = uuid.uuid4().hex
        self._started = time.perf_counter()
        self._started_at = datetime.now(UTC).isoformat()
        self._question = question
        self._thread_id = thread_id
        self._prompt_version = prompt_version
        self._spans: list[dict[str, Any]] = []
        self._retrieval: list[dict[str, Any]] = []
        self._drops: list[dict[str, Any]] = []
        self._tools: list[dict[str, Any]] = []
        self._usage: list[dict[str, Any]] = []
        self._citations_rejected = 0
        self._retries = 0
        self._injection: list[str] = []
        self._extra: dict[str, Any] = {}
        self._error: str | None = None

    @contextmanager
    def span(self, name: str) -> Iterator[dict[str, Any]]:
        attrs: dict[str, Any] = {}
        started = time.perf_counter()
        record: dict[str, Any] = {"name": name}
        try:
            yield attrs
        except Exception as error:
            record["error"] = str(error)
            raise
        finally:
            record["duration_ms"] = round((time.perf_counter() - started) * 1000, 3)
            record.update(attrs)
            self._spans.append(record)

    def add_usage(self, task: str, response: LLMResponse, cost: float | None) -> None:
        self._usage.append(
            {
                "task": task,
                "model": response.model,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "cost_usd": cost,
                "fallback_used": response.fallback_used,
            }
        )
        self._extra["model"] = response.model

    def add_retrieval(self, query: str, hits: Sequence[RetrievalHit]) -> None:
        self._retrieval.append(
            {
                "query": query,
                "hits": [
                    {
                        "chunk_id": h.chunk.chunk_id,
                        "score": h.score,
                        "vector_rank": h.vector_rank,
                        "vector_score": h.vector_score,
                        "text_rank": h.text_rank,
                        "text_score": h.text_score,
                    }
                    for h in hits
                ],
            }
        )

    def add_drops(self, drops: Iterable[DropRecord]) -> None:
        self._drops += [
            {"item_id": d.item_id, "section": d.section, "tokens": d.tokens, "reason": d.reason}
            for d in drops
        ]

    def add_tool_call(self, name: str, args: dict[str, Any], result: ToolResult) -> None:
        self._tools.append(
            {
                "name": name,
                "args": args,
                "ok": result.ok,
                "error_code": result.error_code,
                "duration_ms": result.duration_ms,
            }
        )

    def note_citations_rejected(self, count: int) -> None:
        self._citations_rejected += count

    def note_retry(self) -> None:
        self._retries += 1

    def note_injection(self, refs: Iterable[str]) -> None:
        for ref in refs:
            if ref not in self._injection:
                self._injection.append(ref)

    def set_error(self, message: str) -> None:
        self._error = message

    def set(self, **attributes: Any) -> None:
        self._extra.update(attributes)

    def finish(self) -> dict[str, Any]:
        costs = [u["cost_usd"] for u in self._usage]
        cost = None if any(c is None for c in costs) else round(sum(costs), 10)
        return {
            "trace_id": self.trace_id,
            "thread_id": self._thread_id,
            "question": self._question,
            "started_at": self._started_at,
            "prompt_version": self._prompt_version,
            **self._extra,
            "spans": list(self._spans),
            "retrieval": list(self._retrieval),
            "drop_log": list(self._drops),
            "tool_calls": list(self._tools),
            "llm_calls": list(self._usage),
            "totals": {
                "input_tokens": sum(u["input_tokens"] for u in self._usage),
                "output_tokens": sum(u["output_tokens"] for u in self._usage),
                "cost_usd": cost,
                "llm_calls": len(self._usage),
            },
            "guards": {
                "citations_rejected": self._citations_rejected,
                "retries": self._retries,
                "injection_flagged": list(self._injection),
            },
            "latency_ms": round((time.perf_counter() - self._started) * 1000, 3),
            "error": self._error,
        }


class JsonlTraceWriter:
    def __init__(self, directory: Path) -> None:
        self._path = directory / "traces.jsonl"
        directory.mkdir(parents=True, exist_ok=True)

    def write(self, trace: dict[str, Any]) -> None:
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")


class CollectingTraceWriter:
    """Keeps traces in memory (tests, eval) and optionally forwards them."""

    def __init__(self, inner: TraceWriter | None = None) -> None:
        self.traces: list[dict[str, Any]] = []
        self._inner = inner

    def write(self, trace: dict[str, Any]) -> None:
        self.traces.append(trace)
        if self._inner is not None:
            self._inner.write(trace)


class RecentTraceWriter:
    """Bounded in-memory index of recent traces (for ``GET /traces/{id}`` and the eval)."""

    def __init__(self, inner: TraceWriter, max_traces: int = 500) -> None:
        self._inner = inner
        self._max = max_traces
        self._by_id: dict[str, dict[str, Any]] = {}

    def write(self, trace: dict[str, Any]) -> None:
        self._by_id[str(trace["trace_id"])] = trace
        while len(self._by_id) > self._max:
            self._by_id.pop(next(iter(self._by_id)))
        self._inner.write(trace)

    def get(self, trace_id: str) -> dict[str, Any] | None:
        return self._by_id.get(trace_id)
