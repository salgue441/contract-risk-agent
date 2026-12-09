import json
from pathlib import Path

from riskagent.context.builder import DropRecord
from riskagent.domain.models import Chunk, DocKind
from riskagent.llm.base import LLMResponse
from riskagent.obs.tracer import CollectingTraceWriter, JsonlTraceWriter, TraceBuilder
from riskagent.retrieval.fusion import RetrievalHit
from riskagent.tools.registry import ToolResult


def _trace() -> TraceBuilder:
    return TraceBuilder(question="¿q?", thread_id="t1", prompt_version="v1")


def test_spans_record_name_duration_and_attributes_in_order() -> None:
    trace = _trace()
    with trace.span("route") as attrs:
        attrs["intent"] = "review"
    with trace.span("retrieve"):
        pass
    done = trace.finish()
    assert [s["name"] for s in done["spans"]] == ["route", "retrieve"]
    assert done["spans"][0]["intent"] == "review"
    assert done["spans"][0]["duration_ms"] >= 0


def test_a_failing_span_is_still_recorded_with_the_error() -> None:
    trace = _trace()
    try:
        with trace.span("judge"):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert trace.finish()["spans"][0]["error"] == "boom"


def test_usage_totals_and_cost() -> None:
    trace = _trace()
    trace.add_usage("judge:C-01", LLMResponse("x", "m", 100, 20), cost=0.5)
    trace.add_usage("policy_qa", LLMResponse("x", "m", 50, 10, fallback_used=True), cost=0.25)
    totals = trace.finish()["totals"]
    assert totals == {"input_tokens": 150, "output_tokens": 30, "cost_usd": 0.75, "llm_calls": 2}


def test_cost_is_unknown_when_any_call_is_unpriced() -> None:
    trace = _trace()
    trace.add_usage("a", LLMResponse("x", "m", 1, 1), cost=0.1)
    trace.add_usage("b", LLMResponse("x", "m", 1, 1), cost=None)
    assert trace.finish()["totals"]["cost_usd"] is None


def test_retrieval_records_ids_scores_and_ranks_but_not_text() -> None:
    chunk = Chunk(
        chunk_id="POL-02/v2/2.2", doc_id="POL-02", kind=DocKind.POLICY, clause="2.2", text="secreto"
    )
    hit = RetrievalHit(
        chunk, score=0.03, vector_rank=1, vector_score=0.9, text_rank=2, text_score=1.2
    )
    trace = _trace()
    trace.add_retrieval("C-01/7", [hit])
    entry = trace.finish()["retrieval"][0]
    assert entry["query"] == "C-01/7"
    assert entry["hits"][0] == {
        "chunk_id": "POL-02/v2/2.2",
        "score": 0.03,
        "vector_rank": 1,
        "vector_score": 0.9,
        "text_rank": 2,
        "text_score": 1.2,
    }
    assert "secreto" not in json.dumps(trace.finish())


def test_drop_log_and_tool_calls_are_recorded() -> None:
    trace = _trace()
    trace.add_drops([DropRecord("C-03/14 bis", "contract", 40, "injection_suspect")])
    trace.add_tool_call(
        "consultar_proveedor",
        {"rfc": "DAN210101ZZ9"},
        ToolResult("consultar_proveedor", ok=False, error_code="timeout", duration_ms=51.0),
    )
    done = trace.finish()
    assert done["drop_log"] == [
        {
            "item_id": "C-03/14 bis",
            "section": "contract",
            "tokens": 40,
            "reason": "injection_suspect",
        }
    ]
    call = done["tool_calls"][0]
    assert (call["name"], call["args"], call["ok"], call["error_code"]) == (
        "consultar_proveedor",
        {"rfc": "DAN210101ZZ9"},
        False,
        "timeout",
    )


def test_guard_counters_and_extra_attributes() -> None:
    trace = _trace()
    trace.note_citations_rejected(2)
    trace.note_retry()
    trace.note_injection(["C-03/14 bis"])
    trace.set(intent="review", model="claude-x")
    done = trace.finish()
    assert done["guards"] == {
        "citations_rejected": 2,
        "retries": 1,
        "injection_flagged": ["C-03/14 bis"],
    }
    assert done["intent"] == "review"
    assert done["model"] == "claude-x"
    json.dumps(done)  # must be serializable


def test_jsonl_writer_appends_one_line_per_trace(tmp_path: Path) -> None:
    writer = JsonlTraceWriter(tmp_path / "traces")
    writer.write(_trace().finish())
    writer.write(_trace().finish())
    lines = (tmp_path / "traces" / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["thread_id"] == "t1"


def test_collecting_writer_keeps_traces_and_forwards(tmp_path: Path) -> None:
    inner = JsonlTraceWriter(tmp_path)
    collector = CollectingTraceWriter(inner)
    collector.write(_trace().finish())
    assert len(collector.traces) == 1
    assert (tmp_path / "traces.jsonl").exists()
