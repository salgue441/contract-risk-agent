"""LLM-backed services: contract review (the judge) and policy question answering."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from riskagent.agent.models import ConfirmVerdict, JudgeOutput, PolicyAnswer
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
from riskagent.llm.base import LLMClient, LLMError, LLMResponse
from riskagent.llm.prompts import PromptLoader
from riskagent.llm.structured import StructuredOutputError, complete_structured
from riskagent.retrieval.fusion import RetrievalHit


@dataclass(frozen=True)
class JudgeResult:
    findings: list[Finding]
    responses: list[LLMResponse]
    context: BuiltContext
    # Findings the model proposed but did not confirm on a second look (never reported).
    unconfirmed: list[Finding] = field(default_factory=list)
    confirm_responses: list[LLMResponse] = field(default_factory=list)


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
        confirm_findings: bool = False,
    ) -> None:
        self._llm = llm
        self._prompts = prompts
        self._budget = budget_tokens
        self._counter = counter
        self._max_output_tokens = max_output_tokens
        self._confirm = confirm_findings

    def excluded_drops(self, clauses: Sequence[Chunk]) -> list[DropRecord]:
        """Drop records for clauses that are never sent to the model (injection suspects)."""
        return [
            DropRecord(
                c.chunk_id, "contract", self._counter.count(render_clause(c)), INJECTION_FLAG
            )
            for c in clauses
            if INJECTION_FLAG in c.flags
        ]

    def judge_clause(
        self,
        contract_id: str,
        clause: Chunk,
        *,
        policies: Sequence[RetrievalHit],
        feedback: str | None = None,
    ) -> JudgeResult:
        """One focused decision: does this clause breach any of the policies retrieved for it?

        Findings are pinned to the clause that was judged: the model only saw that clause, so a
        different clause label or contract id in its answer can only be a slip.
        """
        if INJECTION_FLAG in clause.flags:
            raise ValueError(f"clause {clause.chunk_id} is flagged and must not reach the model")
        system = self._prompts.get("judge_clause")
        usable = max(0, self._budget - self._counter.count(system))
        context = ContextBuilder(usable, self._counter).build(
            [
                ContextSection("policies", 1, tuple(_policy_items(policies))),
                ContextSection(
                    "contract", 2, (ContextItem(clause.chunk_id, render_clause(clause), 1.0, True),)
                ),
            ]
        )
        user = (
            f"Contrato: {contract_id}. Cláusula a revisar: {clause.clause}.\n\n{context.text}\n\n"
            "Decide si esta cláusula incumple alguna de las políticas proporcionadas y responde "
            "solo con el JSON indicado."
        )
        if feedback:
            user += f"\n\nCorrecciones de la revisión anterior: {feedback}"
        parsed, responses = complete_structured(
            self._llm,
            JudgeOutput,
            system=system,
            user=user,
            task=f"judge:{clause.chunk_id}",
            max_tokens=self._max_output_tokens,
        )
        findings = [
            f.model_copy(
                update={
                    "contract_id": contract_id,
                    "clause": clause.clause,
                    # Small models echo the context label ("POL-05/v1/5.1", "§5.1") into the id
                    # fields; the quotes are still verified verbatim downstream.
                    "policy_id": _bare_policy_id(f.policy_id),
                    "policy_numeral": f.policy_numeral.strip().lstrip("§").strip(),
                }
            )
            for f in parsed.findings
        ]
        unconfirmed: list[Finding] = []
        confirm_responses: list[LLMResponse] = []
        if self._confirm and findings:
            policy_text = {
                (h.chunk.doc_id, h.chunk.version, h.chunk.clause): h.chunk for h in policies
            }
            confirmed: list[Finding] = []
            for finding in findings:
                policy = policy_text.get(
                    (finding.policy_id, finding.policy_version, finding.policy_numeral)
                )
                if policy is None:
                    # Not among the policies shown for this clause: nothing to confirm against.
                    # The citation verifier still has to find its quotes in the policy file.
                    confirmed.append(finding)
                    continue
                try:
                    verdict, extra = self._confirm_finding(clause, policy)
                except (LLMError, StructuredOutputError):
                    # The citation is still verified downstream; a failed second look must not
                    # silently erase a finding.
                    confirmed.append(finding)
                    continue
                confirm_responses.extend(extra)
                (confirmed if verdict.incumple else unconfirmed).append(finding)
            findings = confirmed
        return JudgeResult(
            findings=findings,
            responses=responses,
            context=context,
            unconfirmed=unconfirmed,
            confirm_responses=confirm_responses,
        )

    def _confirm_finding(
        self, clause: Chunk, policy: Chunk
    ) -> tuple[ConfirmVerdict, list[LLMResponse]]:
        system = self._prompts.get("confirm_finding")
        usable = max(0, self._budget - self._counter.count(system))
        context = ContextBuilder(usable, self._counter).build(
            [
                ContextSection(
                    "policy", 1, (ContextItem(policy.chunk_id, render_policy(policy), 1.0, True),)
                ),
                ContextSection(
                    "contract", 2, (ContextItem(clause.chunk_id, render_clause(clause), 1.0, True),)
                ),
            ]
        )
        user = (
            f"{context.text}\n\n"
            "Decide si la cláusula incumple el numeral y responde solo con el JSON indicado."
        )
        return complete_structured(
            self._llm,
            ConfirmVerdict,
            system=system,
            user=user,
            task=f"confirm:{clause.chunk_id}",
            max_tokens=self._max_output_tokens,
        )

    def judge(
        self,
        contract_id: str,
        *,
        clauses: Sequence[Chunk],
        policies: Sequence[RetrievalHit],
        feedback: str | None = None,
    ) -> JudgeResult:
        """Whole-contract mode: every clause and every retrieved policy in a single call."""
        system = self._prompts.get("judge")
        usable = max(0, self._budget - self._counter.count(system))

        safe = [c for c in clauses if INJECTION_FLAG not in c.flags]
        excluded = self.excluded_drops(clauses)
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


def _bare_policy_id(value: str) -> str:
    """``POL-05/v1/5.1`` or ``POL-05 v1`` -> ``POL-05``."""
    return value.strip().split("/")[0].split()[0] if value.strip() else value
