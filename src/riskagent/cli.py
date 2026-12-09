"""Command line entry point: ``riskagent ask|chat|ingest|add|eval``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from riskagent.agent.bootstrap import AgentRuntime, build_runtime, build_store
from riskagent.agent.models import AgentAnswer
from riskagent.config import load_config
from riskagent.eval.runner import run_eval
from riskagent.guards.injection import InjectionScanner
from riskagent.ingest.documents import DocumentError, add_document
from riskagent.ingest.service import IngestReport, IngestService
from riskagent.retrieval.embeddings import build_embedder
from riskagent.tools.approval import InMemoryApprovalStore
from riskagent.tools.defaults import build_default_registry


def _runtime(env: Mapping[str, str]) -> AgentRuntime:
    config = load_config(Path(env.get("RISKAGENT_CONFIG", "config/app.yaml")), env)
    return build_runtime(config, env)


def _print_answer(answer: AgentAnswer) -> None:
    print(answer.text)
    if answer.sources:
        print("\nFuentes: " + ", ".join(dict.fromkeys(s.ref for s in answer.sources)))
    print(f"(trace {answer.trace_id})")


def _cmd_ask(args: argparse.Namespace, env: Mapping[str, str]) -> int:
    answer = _runtime(env).ask(args.question, args.thread)
    if args.json:
        print(answer.model_dump_json(indent=2))
    else:
        _print_answer(answer)
    return 0


def _cmd_chat(args: argparse.Namespace, env: Mapping[str, str]) -> int:
    runtime = _runtime(env)
    print("Escribe tu pregunta (vacío para salir).")
    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            return 0
        if not question:
            return 0
        _print_answer(runtime.ask(question, args.thread))


def _cmd_ingest(_: argparse.Namespace, env: Mapping[str, str]) -> int:
    config = load_config(Path(env.get("RISKAGENT_CONFIG", "config/app.yaml")), env)
    runtime = build_runtime(config, env)
    report = runtime.ingest()  # a second pass shows the incremental behaviour
    first = runtime.ingest_report
    print(f"indexed: {', '.join(first.indexed) or '-'}")
    print(f"unchanged on re-run: {len(report.skipped)} files, indexed again: {len(report.indexed)}")
    print(f"removed: {', '.join(first.removed) or '-'}")
    print(f"chunks: {first.chunk_count}")
    print(f"flagged (injection_suspect): {', '.join(first.flagged) or '-'}")
    _print_problems(first)
    return 1 if first.errors else 0


def _print_problems(report: IngestReport) -> None:
    for source, message in report.errors.items():
        print(f"ERROR {source}: {message}")
    for warning in report.warnings:
        print(f"WARNING {warning}")


def _cmd_add(args: argparse.Namespace, env: Mapping[str, str]) -> int:
    """Copy a policy or contract into the data folder, index it and show what was understood."""
    path = Path(args.path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"ERROR cannot read {path}: {exc}", file=sys.stderr)
        return 2
    config = load_config(Path(env.get("RISKAGENT_CONFIG", "config/app.yaml")), env)
    service = IngestService(
        build_store(config),
        build_embedder(config.embeddings),
        InjectionScanner(
            build_default_registry(
                config.data_dir / "proveedores.json", InMemoryApprovalStore()
            ).names()
        ),
    )
    try:
        result = add_document(
            config.data_dir,
            path.name,
            text,
            args.kind,
            lambda: service.ingest_dir(config.data_dir),
        )
    except DocumentError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    report = result.report
    state = "replaced" if result.replaced else "new"
    print(f"added: {result.source} ({state}) -> {result.path}")
    if result.summary:
        print(f"understood: {result.summary.describe()}")
    if result.source in report.indexed:
        print("status: indexed")
    elif result.source in report.skipped:
        print("status: skipped (already indexed with the same content)")
    doc_id = result.summary.doc_id if result.summary else ""
    flagged = [ref for ref in report.flagged if ref.rsplit("/", 1)[0] == doc_id]
    print(f"flagged (injection_suspect): {', '.join(flagged) or '-'}")
    print(
        f"index: {len(report.indexed)} indexed, {len(report.skipped)} skipped, "
        f"{len(report.removed)} removed, {report.chunk_count} chunks written"
    )
    _print_problems(report)
    return 0


def _cmd_eval(args: argparse.Namespace, env: Mapping[str, str]) -> int:
    env = dict(env)
    if args.llm == "mock":
        env["LLM_MODE"] = "mock"
    elif args.llm == "real":
        env.pop("LLM_MODE", None)
    config = load_config(Path(env.get("RISKAGENT_CONFIG", "config/app.yaml")), env)
    mode = "mock" if config.llm.primary.provider == "mock" else "real"
    runtime = build_runtime(config, env)
    report = run_eval(runtime, config.data_dir / "golden.json", mode=mode)

    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for case in report["cases"]:
        mark = "PASS" if case["passed"] else "FAIL"
        print(f"{mark} {case['id']} ({case['intent']}, {case['latency_ms']:.0f} ms)")
        for failure in case["failures"]:
            print(f"     - {failure}")
    metrics = report["metrics"]
    scalar = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
    print("\n".join(f"{k}: {v:.2f}" for k, v in scalar.items()))
    latency = metrics["latency_ms"]
    print(f"latency ms mean/p95: {latency['mean']:.0f}/{latency['p95']:.0f}")
    print(f"cost usd: {metrics['cost_usd']['total']}")
    print(report["note"])
    print(f"report: {out}")
    return 0 if all(c["passed"] for c in report["cases"]) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="riskagent", description="Contract risk agent")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--thread", default="cli")
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=_cmd_ask)

    chat = sub.add_parser("chat", help="interactive session with conversation memory")
    chat.add_argument("--thread", default="chat")
    chat.set_defaults(func=_cmd_chat)

    ingest = sub.add_parser("ingest", help="index policies and contracts (incremental)")
    ingest.set_defaults(func=_cmd_ingest)

    add = sub.add_parser("add", help="add a policy or contract file and index it")
    add.add_argument("path", help="path of a .md/.txt policy or contract")
    add.add_argument("--kind", choices=["policy", "contract"], default=None)
    add.set_defaults(func=_cmd_add)

    evaluate = sub.add_parser("eval", help="run the golden set")
    evaluate.add_argument("--llm", choices=["mock", "real"], default=None)
    evaluate.add_argument("--report", default="reports/eval.json")
    evaluate.set_defaults(func=_cmd_eval)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    return int(args.func(args, os.environ))


if __name__ == "__main__":
    raise SystemExit(main())
