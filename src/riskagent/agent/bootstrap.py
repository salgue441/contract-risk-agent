"""Composition root: wires configuration into a ready-to-use agent."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from riskagent.agent.entities import EntityResolver
from riskagent.agent.graph import build_graph
from riskagent.agent.judge import ContractJudge, PolicyQAService
from riskagent.agent.models import AgentAnswer
from riskagent.agent.nodes import AgentDeps, AgentNodes
from riskagent.agent.router import RuleIntentRouter
from riskagent.agent.service import RiskAgent
from riskagent.config import AppConfig
from riskagent.context.builder import ApproxTokenCounter
from riskagent.guards.injection import InjectionScanner
from riskagent.ingest.service import IngestReport, IngestService
from riskagent.llm.base import LLMClient, LLMResponse
from riskagent.llm.factory import build_llm
from riskagent.llm.mock import MOCK_DEFAULTS, MockLLM
from riskagent.llm.pricing import estimate_cost
from riskagent.llm.prompts import PromptLoader
from riskagent.obs.tracer import JsonlTraceWriter, RecentTraceWriter, TraceWriter
from riskagent.retrieval.embeddings import Embedder, build_embedder
from riskagent.retrieval.hybrid import HybridRetriever
from riskagent.retrieval.memory_store import InMemoryChunkStore
from riskagent.retrieval.store import ChunkStore
from riskagent.tools.approval import ApprovalStore, InMemoryApprovalStore
from riskagent.tools.defaults import build_default_registry


def build_store(config: AppConfig) -> ChunkStore:
    if config.store.kind == "pgvector":
        from riskagent.retrieval.pg_store import PgChunkStore

        if not config.store.database_url:
            raise ValueError("DATABASE_URL is required for the pgvector store")
        return PgChunkStore(config.store.database_url, config.embeddings.dimensions)
    return InMemoryChunkStore()


def _cost_function(config: AppConfig) -> Callable[[LLMResponse], float | None]:
    specs = {config.llm.primary.model: config.llm.primary}
    if config.llm.fallback:
        specs[config.llm.fallback.model] = config.llm.fallback

    def cost_of(response: LLMResponse) -> float | None:
        spec = specs.get(response.model)
        if spec is None:
            return None
        return estimate_cost(
            response.input_tokens,
            response.output_tokens,
            input_price=spec.input_price_per_mtok,
            output_price=spec.output_price_per_mtok,
        )

    return cost_of


class AgentRuntime:
    """The agent plus the collaborators other entry points (API, CLI, eval) need."""

    def __init__(
        self,
        agent: RiskAgent,
        store: ChunkStore,
        embedder: Embedder,
        ingest: Callable[[], IngestReport],
        approvals: ApprovalStore,
        ingest_report: IngestReport,
        traces: RecentTraceWriter,
        today: Callable[[], date],
        data_dir: Path | None = None,
    ) -> None:
        self.agent = agent
        self.store = store
        self.embedder = embedder
        self.ingest = ingest
        self.approvals = approvals
        self.ingest_report = ingest_report
        self.traces = traces
        self.today = today
        self.data_dir = data_dir

    def ask(self, question: str, thread_id: str = "default") -> AgentAnswer:
        return self.agent.ask(question, thread_id)


def build_runtime(
    config: AppConfig,
    env: Mapping[str, str],
    *,
    llm: LLMClient | None = None,
    approvals: ApprovalStore | None = None,
    writer: TraceWriter | None = None,
    today: Callable[[], date] | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    store: ChunkStore | None = None,
    embedder: Embedder | None = None,
) -> AgentRuntime:
    embedder = embedder or build_embedder(config.embeddings, config.ollama)
    store = store or build_store(config)
    approvals = approvals or InMemoryApprovalStore()
    registry = build_default_registry(config.data_dir / "proveedores.json", approvals)
    scanner = InjectionScanner(registry.names())

    service = IngestService(store, embedder, scanner)
    ingest_report = service.ingest_dir(config.data_dir)

    if llm is None:
        mock = None
        if config.llm.primary.provider == "mock":
            mock = MockLLM(
                json.loads(_mock_path(config).read_text(encoding="utf-8")),
                defaults=MOCK_DEFAULTS,
            )
        llm = build_llm(config.llm, env, mock, config.ollama)

    prompts = PromptLoader(config.prompts_dir, config.prompts_version)
    counter = ApproxTokenCounter()
    budget = config.context.budget_tokens
    deps = AgentDeps(
        retriever=HybridRetriever(
            store, embedder, rrf_k=config.retrieval.rrf_k, candidate_k=config.retrieval.candidate_k
        ),
        router=RuleIntentRouter(),
        resolver=EntityResolver(store),
        judge=ContractJudge(
            llm,
            prompts,
            budget,
            counter,
            config.llm.max_output_tokens,
            confirm_findings=config.review.confirm_findings,
        ),
        qa=PolicyQAService(llm, prompts, budget, counter, config.llm.max_output_tokens),
        registry=registry,
        cost_of=_cost_function(config),
        top_k_policies=config.retrieval.top_k_policies,
        review_mode=config.review.mode,
    )
    graph = build_graph(AgentNodes(deps), checkpointer or MemorySaver())
    clock = today or date.today
    traces = RecentTraceWriter(writer or JsonlTraceWriter(config.traces_dir))
    agent = RiskAgent(graph, traces, prompts.version, clock)
    return AgentRuntime(
        agent,
        store,
        embedder,
        lambda: service.ingest_dir(config.data_dir),
        approvals,
        ingest_report,
        traces,
        clock,
        config.data_dir,
    )


def build_agent(config: AppConfig, env: Mapping[str, str], **kwargs: Any) -> RiskAgent:
    return build_runtime(config, env, **kwargs).agent


def _mock_path(config: AppConfig) -> Path:
    return config.data_dir / "mock" / "llm_responses.json"
