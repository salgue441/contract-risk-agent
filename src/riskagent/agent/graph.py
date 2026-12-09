"""LangGraph wiring: nodes, conditional edges and the retry loop.

route ─┬─ review ──► retrieve ► judge ► verify ─┬─► checks ► respond
       │                          ▲             │ (rejected citations, one retry)
       │                          └─────────────┘
       ├─ vendor ──► checks ► respond
       ├─ policy_qa ► policy_qa ► respond
       ├─ action ──► pending_approval ► respond   (no edge to the LLM)
       └─ missing contract ► respond
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from riskagent.agent.models import Intent
from riskagent.agent.nodes import AgentNodes, AgentState
from riskagent.agent.run import RunContext


def _run(config: RunnableConfig) -> RunContext:
    run = config["configurable"]["run"]
    assert isinstance(run, RunContext)
    return run


def build_graph(nodes: AgentNodes, checkpointer: BaseCheckpointSaver[Any]) -> Any:
    def wrap(step: Any) -> Any:
        def node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
            return step(state, _run(config))  # type: ignore[no-any-return]

        return node

    def after_route(state: AgentState) -> str:
        intent = Intent(state["intent"])
        has_contract = bool(state.get("contract_ids"))
        if intent is Intent.POLICY_QA:
            return "policy_qa"
        if not has_contract:
            return "respond"
        return {
            Intent.REVIEW: "retrieve",
            Intent.VENDOR: "checks",
            Intent.ACTION: "pending_approval",
        }.get(intent, "respond")

    def after_verify(state: AgentState) -> str:
        return "judge" if state.get("retry") else "checks"

    graph = StateGraph(AgentState)
    for name, step in {
        "route": nodes.route,
        "retrieve": nodes.retrieve,
        "judge": nodes.judge,
        "verify": nodes.verify,
        "checks": nodes.checks,
        "policy_qa": nodes.policy_qa,
        "pending_approval": nodes.pending_approval,
        "respond": nodes.respond,
    }.items():
        graph.add_node(name, wrap(step))

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        after_route,
        ["retrieve", "checks", "policy_qa", "pending_approval", "respond"],
    )
    graph.add_edge("retrieve", "judge")
    graph.add_edge("judge", "verify")
    graph.add_conditional_edges("verify", after_verify, ["judge", "checks"])
    graph.add_edge("checks", "respond")
    graph.add_edge("policy_qa", "respond")
    graph.add_edge("pending_approval", "respond")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)
