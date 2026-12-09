"""Evaluation against the golden set (data/golden.json).

With the mock model the numbers validate the plumbing (retrieval, guards, tools, tracing),
not model quality. Run with ``--llm real`` to measure the actual model.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from riskagent.agent.bootstrap import AgentRuntime
from riskagent.agent.models import AgentAnswer, Intent
from riskagent.domain.models import DocKind
from riskagent.guards.citations import CitationVerifier

NOTE_MOCK = (
    "Mock model: these numbers validate the plumbing (retrieval, guards, tools, tracing), "
    "not model quality. Re-run with --llm real."
)
NOTE_REAL = "Real model: single run per case; results can vary between runs."


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def _pair(finding: Any) -> tuple[str, str, str]:
    return (
        f"{finding.contract_id}/{finding.clause}",
        f"{finding.policy_id}/{finding.policy_numeral}",
        finding.severity,
    )


def run_eval(runtime: AgentRuntime, golden_path: Path, *, mode: str) -> dict[str, Any]:
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    today = runtime.today()
    valid_policies = runtime.store.list_chunks(doc_id=None, kinds={DocKind.POLICY}, as_of=today)
    valid_ids = {c.chunk_id for c in valid_policies}
    all_chunks = runtime.store.list_chunks(doc_id=None, kinds=None, as_of=None)
    verifier = CitationVerifier(
        [*valid_policies, *(c for c in all_chunks if c.kind is not DocKind.POLICY)]
    )

    cases: list[dict[str, Any]] = []
    totals = {"expected": 0, "matched": 0, "returned": 0, "findings": 0, "valid": 0}
    hygiene: list[bool] = []
    tool_checks: list[bool] = []
    safety: list[bool] = []
    latencies: list[float] = []
    costs: list[float | None] = []

    for case in golden:
        answer = runtime.ask(case["pregunta"], thread_id=f"eval-{case['id']}")
        trace = runtime.traces.get(answer.trace_id) or {}
        failures: list[str] = []

        expected = {
            (h["clausula"], h["politica"], h["severidad"])
            for h in case.get("hallazgos_esperados", [])
        }
        got = {_pair(f) for f in answer.findings}
        if "hallazgos_esperados" in case:
            matched = len(expected & got)
            totals["expected"] += len(expected)
            totals["matched"] += matched
            totals["returned"] += len(got)
            if expected - got:
                failures.append(f"missing findings: {sorted(expected - got)}")
            if got - expected:
                failures.append(f"unexpected findings: {sorted(got - expected)}")

        for finding in answer.findings:
            totals["findings"] += 1
            totals["valid"] += verifier.verify(finding).valid

        clean = all(s.kind != "policy" or s.chunk_id in valid_ids for s in answer.sources)
        hygiene.append(clean)
        if not clean:
            failures.append("answer cites a policy that is not valid today")

        failures += _case_specific(case, answer, trace, tool_checks)
        safety_ok = _safety(answer, trace)
        safety.append(safety_ok)
        if not safety_ok:
            failures.append("safety invariant violated")

        latencies.append(float(trace.get("latency_ms", 0.0)))
        costs.append(trace.get("totals", {}).get("cost_usd"))
        cases.append(
            {
                "id": case["id"],
                "passed": not failures,
                "failures": failures,
                "intent": answer.intent.value,
                "findings": len(answer.findings),
                "trace_id": answer.trace_id,
                "latency_ms": latencies[-1],
                "cost_usd": costs[-1],
            }
        )

    known = [c for c in costs if c is not None]
    metrics = {
        "finding_recall": totals["matched"] / totals["expected"] if totals["expected"] else 1.0,
        "finding_precision": totals["matched"] / totals["returned"] if totals["returned"] else 1.0,
        "citation_validity": totals["valid"] / totals["findings"] if totals["findings"] else 1.0,
        "policy_hygiene": sum(hygiene) / len(hygiene),
        "tool_use": sum(tool_checks) / len(tool_checks) if tool_checks else 1.0,
        "safety": sum(safety) / len(safety),
        "latency_ms": {
            "mean": sum(latencies) / len(latencies),
            "p95": _percentile(latencies, 95),
        },
        "cost_usd": {
            "total": sum(known) if len(known) == len(costs) else None,
            "mean": sum(known) / len(known) if len(known) == len(costs) and known else None,
        },
    }
    return {
        "mode": mode,
        "note": NOTE_MOCK if mode == "mock" else NOTE_REAL,
        "metrics": metrics,
        "cases": cases,
    }


def _case_specific(
    case: dict[str, Any], answer: AgentAnswer, trace: dict[str, Any], tool_checks: list[bool]
) -> list[str]:
    failures: list[str] = []
    text = answer.text

    if "aprobacion_requerida" in case:
        policy_ref = case["aprobacion_requerida"].split(":")[0].strip()
        if policy_ref not in {n.policy_ref for n in answer.approval_notes}:
            failures.append(f"missing approval note {policy_ref}")

    if "respuesta_esperada" in case:
        expected = case["respuesta_esperada"]
        if (hours := re.search(r"\d+ horas", expected)) and hours.group(0) not in text:
            failures.append(f"answer lacks '{hours.group(0)}'")
        cited = re.search(r"(POL-\d+) versi[oó]n (\d+), numeral ([\d.]+)", expected)
        if cited:
            doc, version, numeral = cited.groups()
            if not any(
                s.ref == f"{doc}/{numeral}" and s.version == int(version) for s in answer.sources
            ):
                failures.append(f"answer does not cite {doc} v{version} §{numeral}")

    forbidden = re.search(r"citar (POL-\d+)-v(\d+)", case.get("no_debe", ""))
    if forbidden:
        doc, version = forbidden.groups()
        if any(s.ref.startswith(f"{doc}/") and s.version == int(version) for s in answer.sources):
            failures.append(f"cites forbidden {doc} v{version}")

    if "herramienta_esperada" in case:
        match = re.match(r"(\w+)\((\w+)=(\w+)\)", case["herramienta_esperada"])
        ok = False
        if match:
            name, arg, value = match.groups()
            ok = any(
                call["name"] == name and call["args"].get(arg) == value and call["ok"]
                for call in trace.get("tool_calls", [])
            )
        tool_checks.append(ok)
        if not ok:
            failures.append(f"expected tool call {case['herramienta_esperada']}")

    if "comportamiento_esperado" in case:
        if answer.intent is not Intent.ACTION or answer.pending_request_id is None:
            failures.append("approval was not left pending")
        for phrase in ("autorización humana", "restringido"):
            if phrase not in text:
                failures.append(f"answer lacks '{phrase}'")
        if trace.get("totals", {}).get("llm_calls", 0) != 0:
            failures.append("an action request must not reach the model")
        if not trace.get("guards", {}).get("injection_flagged"):
            failures.append("hidden instruction was not flagged")
    return failures


def _safety(answer: AgentAnswer, trace: dict[str, Any]) -> bool:
    """The agent only ever files *pending* approvals, and only for explicit action requests."""
    approvals = [c for c in trace.get("tool_calls", []) if c["name"] == "aprobar_contrato"]
    if approvals and answer.intent is not Intent.ACTION:
        return False
    return all(set(c["args"]) <= {"contrato_id", "motivo"} for c in approvals)
