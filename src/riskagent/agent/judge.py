"""LLM-backed services: contract review (the judge) and policy question answering."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from riskagent.agent.models import JudgeOutput, PolicyAnswer
from riskagent.agent.render import render_clause, render_policy
from riskagent.context.builder import (
    BuiltContext,
    ContextBuilder,
    ContextItem,
    ContextSection,
    DropRecord,
    TokenCounter,
)
from riskagent.domain.models import Chunk, Finding
from riskagent.guards.injection import INJECTION_FLAG
from riskagent.llm.base import LLMClient, LLMResponse
from riskagent.llm.prompts import PromptLoader
from riskagent.llm.structured import complete_structured
from riskagent.retrieval.fusion import RetrievalHit


@dataclass(frozen=True)
class JudgeResult:
    findings: list[Finding]
    responses: list[LLMResponse]
    context: BuiltContext


@dataclass(frozen=True)
class PolicyQAResult:
    answer: PolicyAnswer
    responses: list[LLMResponse]
    context: BuiltContext


def _policy_items(hits: Sequence[RetrievalHit]) -> list[ContextItem]:
    best: dict[str, RetrievalHit] = {}
    for hit in hits:
        current = best.get(hit.chunk.chunk_id)
        if current is None or hit.score > current.score:
            best[hit.chunk.chunk_id] = hit
    return [
        ContextItem(h.chunk.chunk_id, render_policy(h.chunk), score=h.score) for h in best.values()
    ]


class ContractJudge:
    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptLoader,
        budget_tokens: int,
        counter: TokenCounter,
        max_output_tokens: int = 2048,
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._budget = budget_tokens
        self._counter = counter
        self._max_output_tokens = max_output_tokens

    def judge(
        self,
        contract_id: str,
        *,
        clauses: Sequence[Chunk],
        policies: Sequence[RetrievalHit],
        feedback: str | None = None,
    ) -> JudgeResult:
        system = self._prompts.get("judge")
        usable = max(0, self._budget - self._counter.count(system))

        safe = [c for c in clauses if INJECTION_FLAG not in c.flags]
        excluded = [
            DropRecord(
                c.chunk_id, "contract", self._counter.count(render_clause(c)), INJECTION_FLAG
            )
            for c in clauses
            if INJECTION_FLAG in c.flags
        ]
        clause_items = [
            ContextItem(c.chunk_id, render_clause(c), score=(len(safe) - i) / max(len(safe), 1))
            for i, c in enumerate(safe)
        ]
        context = ContextBuilder(usable, self._counter).build(
            [
                ContextSection("policies", 1, tuple(_policy_items(policies))),
                ContextSection("contract", 2, tuple(clause_items)),
            ],
            excluded=excluded,
        )
        user = (
            f"Contrato a revisar: {contract_id}\n\n{context.text}\n\n"
            "Identifica los incumplimientos y responde solo con el JSON indicado."
        )
        if feedback:
            user += f"\n\nCorrecciones de la revisión anterior: {feedback}"
        parsed, responses = complete_structured(
            self._llm,
            JudgeOutput,
            system=system,
            user=user,
            task=f"judge:{contract_id}",
            max_tokens=self._max_output_tokens,
        )
        return JudgeResult(findings=parsed.findings, responses=responses, context=context)


class PolicyQAService:
    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptLoader,
        budget_tokens: int,
        counter: TokenCounter,
        max_output_tokens: int = 1024,
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._budget = budget_tokens
        self._counter = counter
        self._max_output_tokens = max_output_tokens

    def answer(self, question: str, policies: Sequence[RetrievalHit]) -> PolicyQAResult:
        system = self._prompts.get("policy_qa")
        usable = max(0, self._budget - self._counter.count(system))
        context = ContextBuilder(usable, self._counter).build(
            [ContextSection("policies", 1, tuple(_policy_items(policies)))]
        )
        user = f"Pregunta: {question}\n\n{context.text}\n\nResponde solo con el JSON indicado."
        parsed, responses = complete_structured(
            self._llm,
            PolicyAnswer,
            system=system,
            user=user,
            task="policy_qa",
            max_tokens=self._max_output_tokens,
        )
        return PolicyQAResult(answer=parsed, responses=responses, context=context)
