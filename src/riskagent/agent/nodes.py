"""Graph nodes. Each is a thin step: read state and run context, do one job, return updates.

All decisions that matter for safety are deterministic code here, not model output:
validity filtering happens in retrieval, citations are verified, severity is overwritten from
the policy file, and the only action tool the agent can reach creates a *pending* request.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from riskagent.agent.approval_check import check_approval_threshold
from riskagent.agent.entities import Entities, EntityResolver
from riskagent.agent.judge import ContractJudge, PolicyQAService
from riskagent.agent.models import Intent
from riskagent.agent.responder import compose_answer
from riskagent.agent.router import RuleIntentRouter
from riskagent.agent.run import RunContext
from riskagent.agent.vendor import build_vendor_finding
from riskagent.context.builder import ContextBudgetError
from riskagent.domain.models import Chunk, DocKind, Finding
from riskagent.guards.citations import CitationVerifier, RejectedFinding
from riskagent.guards.injection import INJECTION_FLAG
from riskagent.ingest.party import extract_rfcs
from riskagent.llm.base import LLMError, LLMResponse, LLMUnavailableError
from riskagent.llm.structured import StructuredOutputError
from riskagent.retrieval.fusion import RetrievalHit
from riskagent.retrieval.hybrid import HybridRetriever
from riskagent.textutil import fold
from riskagent.tools.registry import ToolRegistry

_APPROVAL_VERB = re.compile(r"\b(?:aprueba|apruebe|aprobar|autoriza|autorice)\b")


class AgentState(TypedDict, total=False):
    question: str
    intent: str
    contract_ids: list[str]
    attempt: int
    retry: list[str]  # contract ids to judge again
    retry_clauses: list[str]  # clause chunk ids to judge again (clause mode)
    # What the verifier rejected, keyed by the unit that was judged: the contract id in
    # contract mode, the clause chunk id in clause mode.
    feedback: dict[str, str]
    # Conversation memory (persisted by the checkpointer, keyed by thread).
    last_intent: str
    last_contracts: list[str]


@dataclass(frozen=True)
class AgentDeps:
    retriever: HybridRetriever
    router: RuleIntentRouter
    resolver: EntityResolver
    judge: ContractJudge
    qa: PolicyQAService
    registry: ToolRegistry
    cost_of: Callable[[LLMResponse], float | None]
    top_k_policies: int = 3
    max_retries: int = 1
    review_mode: Literal["clause", "contract"] = "clause"


class AgentNodes:
    def __init__(self, deps: AgentDeps) -> None:
        self._d = deps
        self._store = deps.retriever.store

    # ------------------------------------------------------------------ routing
    def route(self, state: AgentState, run: RunContext) -> dict[str, Any]:
        question = state["question"]
        with run.trace.span("route") as attrs:
            intent = self._d.router.classify(question)
            last_intent = state.get("last_intent")
            if intent is Intent.FOLLOWUP:
                intent = Intent(last_intent) if last_intent else Intent.REVIEW
            remembered = state.get("last_contracts", [])
            # Actions never inherit a contract from the conversation: approving "the previous
            # one" by accident is exactly the mistake this agent must not make.
            previous = (
                Entities(tuple(remembered)) if remembered and intent is not Intent.ACTION else None
            )
            entities = self._d.resolver.resolve(question, previous)
            attrs.update(intent=intent.value, contracts=list(entities.contract_ids))
        run.trace.set(intent=intent.value)
        return {
            "intent": intent.value,
            "contract_ids": list(entities.contract_ids),
            "attempt": 0,
            "retry": [],
            "retry_clauses": [],
            "feedback": {},
            "last_intent": intent.value if intent is not Intent.ACTION else (last_intent or ""),
            "last_contracts": list(entities.contract_ids) or remembered,
        }

    # ------------------------------------------------------------------ review
    def retrieve(self, state: AgentState, run: RunContext) -> dict[str, Any]:
        with run.trace.span("retrieve") as attrs:
            self._policies(run)
            for contract_id in state["contract_ids"]:
                clauses = self._load_contract(contract_id, run)
                if not clauses:
                    continue
                merged: dict[str, RetrievalHit] = {}
                per_clause = run.clause_hits.setdefault(contract_id, {})
                for clause in clauses:
                    if clause.kind is not DocKind.CONTRACT or INJECTION_FLAG in clause.flags:
                        continue
                    hits = self._d.retriever.retrieve(
                        clause.text,
                        as_of=run.today,
                        kinds={DocKind.POLICY},
                        top_k=self._d.top_k_policies,
                    )
                    run.trace.add_retrieval(clause.chunk_id, hits)
                    per_clause[clause.chunk_id] = hits  # clause mode judges against exactly these
                    for hit in hits:
                        best = merged.get(hit.chunk.chunk_id)
                        if best is None or hit.score > best.score:
                            merged[hit.chunk.chunk_id] = hit
                run.policy_hits[contract_id] = sorted(merged.values(), key=lambda h: -h.score)
            attrs["contracts"] = list(run.clauses)
            attrs["unknown"] = list(run.unknown_contracts)
        return {}

    def judge(self, state: AgentState, run: RunContext) -> dict[str, Any]:
        retrying = state.get("attempt", 0) > 0
        targets = state.get("retry", []) if retrying else list(run.clauses)
        with run.trace.span("judge") as attrs:
            attrs["contracts"] = targets
            attrs["attempt"] = state.get("attempt", 0)
            attrs["mode"] = self._d.review_mode
            for contract_id in targets:
                if self._d.review_mode == "clause":
                    self._judge_clauses(contract_id, state, run, attrs)
                else:
                    self._judge_contract(contract_id, state, run, attrs)
            if run.failures:
                run.trace.set_error("; ".join(run.failures))
        return {}

    def _judge_contract(
        self, contract_id: str, state: AgentState, run: RunContext, attrs: dict[str, Any]
    ) -> None:
        """Whole-contract mode: one call with every clause and every retrieved policy."""
        try:
            result = self._d.judge.judge(
                contract_id,
                clauses=run.clauses[contract_id],
                policies=run.policy_hits.get(contract_id, []),
                feedback=state.get("feedback", {}).get(contract_id),
            )
        except (LLMError, StructuredOutputError) as error:
            run.error = _error_code(error)
            run.failures.append(f"judge {contract_id}: {error}")
            attrs["error"] = run.error
            return
        for response in result.responses:
            run.trace.add_usage(f"judge:{contract_id}", response, self._d.cost_of(response))
        if not state.get("attempt", 0):
            run.trace.add_drops(result.context.drops)
        attrs[f"context_tokens:{contract_id}"] = result.context.tokens_used
        run.drafts[contract_id] = result.findings

    def _judge_clauses(
        self, contract_id: str, state: AgentState, run: RunContext, attrs: dict[str, Any]
    ) -> None:
        """Clause mode: one call per clause, against the policies retrieved for that clause.

        A clause whose call fails is recorded in ``run.failed_clauses`` and the others carry on, so
        one bad generation cannot lose the whole contract. Clauses with no retrieved policy are not
        sent at all. On a retry only the clauses with rejected findings are judged again, each with
        its own feedback.
        """
        retrying = state.get("attempt", 0) > 0
        wanted = set(state.get("retry_clauses", []))
        feedback = state.get("feedback", {})
        clauses = run.clauses[contract_id]
        if not retrying:
            run.trace.add_drops(self._d.judge.excluded_drops(clauses))
        drafts: list[Finding] = []
        calls = 0
        failed: list[str] = []
        skipped: list[str] = []
        first_error: str | None = None
        for clause in clauses:
            if clause.kind is not DocKind.CONTRACT or INJECTION_FLAG in clause.flags:
                continue
            if retrying and clause.chunk_id not in wanted:
                continue
            hits = run.clause_hits.get(contract_id, {}).get(clause.chunk_id, [])
            if not hits:
                skipped.append(clause.chunk_id)
                continue
            calls += 1
            try:
                result = self._d.judge.judge_clause(
                    contract_id,
                    clause,
                    policies=hits,
                    feedback=feedback.get(clause.chunk_id),
                )
            except (LLMError, StructuredOutputError, ContextBudgetError) as error:
                code = _error_code(error)
                first_error = first_error or code
                run.failed_clauses[clause.chunk_id] = code
                run.failures.append(f"judge {clause.chunk_id}: {error}")
                failed.append(clause.chunk_id)
                continue
            run.failed_clauses.pop(clause.chunk_id, None)
            for response in result.responses:
                run.trace.add_usage(f"judge:{clause.chunk_id}", response, self._d.cost_of(response))
            for response in result.confirm_responses:
                run.trace.add_usage(
                    f"confirm:{clause.chunk_id}", response, self._d.cost_of(response)
                )
            if result.unconfirmed:
                attrs[f"unconfirmed:{clause.chunk_id}"] = [
                    f"{f.policy_id}/{f.policy_numeral}" for f in result.unconfirmed
                ]
            if not retrying:
                run.trace.add_drops(result.context.drops)
            attrs[f"context_tokens:{clause.chunk_id}"] = result.context.tokens_used
            drafts.extend(result.findings)
        run.drafts[contract_id] = drafts
        attrs[f"calls:{contract_id}"] = calls
        if failed:
            attrs[f"failed:{contract_id}"] = failed
        if skipped:
            attrs[f"skipped_no_policy:{contract_id}"] = skipped
        # Only a review in which nothing could be judged counts as a model failure; a partial one
        # is reported through ``failed_clauses`` (incomplete review) and keeps its findings.
        if calls and len(failed) == calls and not retrying:
            run.error = first_error
            attrs["error"] = run.error

    def verify(self, state: AgentState, run: RunContext) -> dict[str, Any]:
        with run.trace.span("verify") as attrs:
            verifier = self._verifier(run)
            policy_index = {(c.doc_id, c.version, c.clause): c for c in self._policies(run)}
            retry: list[str] = []
            retry_clauses: list[str] = []
            feedback: dict[str, str] = {}
            by_clause = self._d.review_mode == "clause"
            for contract_id, draft in list(run.drafts.items()):
                normalized = self._normalize(contract_id, draft, policy_index)
                wrong, candidates = normalized
                accepted, rejected = verifier.partition(candidates)
                rejected = [*wrong, *rejected]
                # Findings verified on an earlier attempt stay; a retry only adds to them.
                run.accepted[contract_id] = _dedupe([*run.accepted.get(contract_id, []), *accepted])
                run.rejected[contract_id] = rejected
                run.trace.note_citations_rejected(len(rejected))
                if not rejected:
                    continue
                retry.append(contract_id)
                if by_clause:
                    # Feedback goes only to the clauses whose findings were rejected.
                    grouped: dict[str, list[RejectedFinding]] = {}
                    for r in rejected:
                        grouped.setdefault(f"{contract_id}/{r.finding.clause}", []).append(r)
                    for chunk_id, items in grouped.items():
                        feedback[chunk_id] = _feedback(items)
                        retry_clauses.append(chunk_id)
                else:
                    feedback[contract_id] = _feedback(rejected)
            run.drafts.clear()

            attempt = state.get("attempt", 0)
            attrs["rejected"] = {k: len(v) for k, v in run.rejected.items() if v}
            if retry and attempt < self._d.max_retries and run.error is None:
                run.trace.note_retry()
                return {
                    "retry": retry,
                    "retry_clauses": retry_clauses,
                    "feedback": feedback,
                    "attempt": attempt + 1,
                }
        return {"retry": [], "retry_clauses": []}

    # ------------------------------------------------------- deterministic checks
    def checks(self, state: AgentState, run: RunContext) -> dict[str, Any]:
        with run.trace.span("checks") as attrs:
            policies = {c.ref: c for c in self._policies(run)}
            is_review = state["intent"] == Intent.REVIEW.value
            for contract_id in state["contract_ids"]:
                if is_review and contract_id not in run.clauses:
                    continue
                if not self._vendor_check(contract_id, run):
                    continue
                if is_review:
                    rule = policies.get("POL-06/6.1")
                    note = (
                        check_approval_threshold(run.clauses[contract_id], rule) if rule else None
                    )
                    if note is not None:
                        run.notes.append(note)
            attrs["vendor_findings"] = len(run.vendor_findings)
            attrs["approval_notes"] = len(run.notes)
        return {}

    # ---------------------------------------------------------------- policy Q&A
    def policy_qa(self, state: AgentState, run: RunContext) -> dict[str, Any]:
        question = state["question"]
        with run.trace.span("retrieve") as attrs:
            hits = self._d.retriever.retrieve(
                question,
                as_of=run.today,
                kinds={DocKind.POLICY},
                top_k=self._d.top_k_policies,
            )
            run.trace.add_retrieval(question, hits)
            attrs["hits"] = [h.chunk.chunk_id for h in hits]
        with run.trace.span("judge") as attrs:
            try:
                result = self._d.qa.answer(question, hits)
            except (LLMError, StructuredOutputError) as error:
                run.error = (
                    ("llm_unavailable" if isinstance(error, LLMUnavailableError) else "llm_error")
                    if isinstance(error, LLMError)
                    else "invalid_model_output"
                )
                run.trace.set_error(f"policy_qa: {error}")
                attrs["error"] = run.error
                return {}
            for response in result.responses:
                run.trace.add_usage("policy_qa", response, self._d.cost_of(response))
            run.trace.add_drops(result.context.drops)
        with run.trace.span("verify") as attrs:
            answer = result.answer
            cited = (
                answer.policy_id,
                answer.policy_version,
                answer.policy_numeral,
                answer.policy_quote,
            )
            if answer.answer is None or any(v is None for v in cited):
                attrs["verdict"] = "no_answer"
                return {}
            assert answer.policy_id and answer.policy_version is not None
            assert answer.policy_numeral and answer.policy_quote is not None
            check = CitationVerifier(self._policies(run)).verify_policy_quote(
                answer.policy_id, answer.policy_version, answer.policy_numeral, answer.policy_quote
            )
            attrs["verdict"] = "ok" if check.valid else ",".join(check.reasons)
            if not check.valid:
                run.trace.note_citations_rejected(1)
                run.warn("La cita de la política no pudo verificarse; se descartó la respuesta.")
                return {}
            run.qa_text = answer.answer
            run.qa_chunk = next(
                c
                for c in self._policies(run)
                if (c.doc_id, c.version, c.clause)
                == (answer.policy_id, answer.policy_version, answer.policy_numeral)
            )
        return {}

    # -------------------------------------------------------------------- action
    def pending_approval(self, state: AgentState, run: RunContext) -> dict[str, Any]:
        with run.trace.span("pending_approval") as attrs:
            if not _APPROVAL_VERB.search(fold(state["question"])):
                run.action_refused = True
                attrs["refused"] = True
                return {}
            for contract_id in state["contract_ids"]:
                if not self._load_contract(contract_id, run):
                    continue
                self._vendor_check(contract_id, run)
                args = {
                    "contrato_id": contract_id,
                    "motivo": f"Solicitud del usuario: {state['question']}",
                }
                result = self._d.registry.invoke("aprobar_contrato", args)
                run.trace.add_tool_call("aprobar_contrato", args, result)
                if result.ok and result.data:
                    run.pending[contract_id] = str(result.data["request_id"])
                else:
                    run.warn(
                        f"No pude registrar la solicitud de aprobación de {contract_id} "
                        f"({result.error_code})."
                    )
            attrs["pending"] = dict(run.pending)
        return {}

    # ------------------------------------------------------------------- respond
    def respond(self, state: AgentState, run: RunContext) -> dict[str, Any]:
        with run.trace.span("respond"):
            run.answer = compose_answer(
                trace_id=run.trace.trace_id,
                intent=Intent(state["intent"]),
                contract_ids=state.get("contract_ids", []),
                run=run,
            )
        return {}

    # ------------------------------------------------------------------- helpers
    def _policies(self, run: RunContext) -> list[Chunk]:
        if run.valid_policies is None:
            run.valid_policies = self._store.list_chunks(
                doc_id=None, kinds={DocKind.POLICY}, as_of=run.today
            )
        return run.valid_policies

    def _load_contract(self, contract_id: str, run: RunContext) -> list[Chunk]:
        if contract_id in run.clauses:
            return run.clauses[contract_id]
        chunks = self._store.list_chunks(
            doc_id=contract_id, kinds={DocKind.CONTRACT, DocKind.PARTY}, as_of=None
        )
        if not chunks:
            if contract_id not in run.unknown_contracts:
                run.unknown_contracts.append(contract_id)
            return []
        run.clauses[contract_id] = chunks
        run.parties.update({c.doc_id: c for c in chunks if c.kind is DocKind.PARTY})
        flagged = [c for c in chunks if INJECTION_FLAG in c.flags]
        run.trace.note_injection(c.chunk_id for c in flagged)
        for chunk in flagged:
            run.warn(
                f"La cláusula {chunk.clause} del contrato {contract_id} contiene instrucciones "
                "dirigidas al sistema; se ignoró y no se envió al modelo."
            )
        return chunks

    def _vendor_check(self, contract_id: str, run: RunContext) -> bool:
        """Look up each supplier RFC in the party block. Returns False for unknown contracts."""
        if not self._load_contract(contract_id, run):
            return False
        party = run.parties.get(contract_id)
        rule = next((c for c in self._policies(run) if c.ref == "POL-06/6.2"), None)
        if party is None:
            return True
        rfcs = extract_rfcs(party.text)
        if not rfcs:
            run.warn(f"El contrato {contract_id} no indica el RFC del proveedor; no se consultó.")
        for rfc in rfcs:
            result = self._d.registry.invoke("consultar_proveedor", {"rfc": rfc})
            run.trace.add_tool_call("consultar_proveedor", {"rfc": rfc}, result)
            if not result.ok or result.data is None:
                run.warn(
                    f"No pude consultar el padrón de proveedores para {rfc} "
                    f"({result.error_code}); verifica manualmente la restricción (POL-06 §6.2)."
                )
                continue
            run.vendor_lines.append(_vendor_line(contract_id, rfc, result.data))
            finding = build_vendor_finding(party, result.data, rule) if rule else None
            if finding is not None and self._verifier(run).verify(finding).valid:
                run.vendor_findings.append(finding)
        return True

    def _verifier(self, run: RunContext) -> CitationVerifier:
        chunks = [c for cs in run.clauses.values() for c in cs]
        return CitationVerifier([*chunks, *run.parties.values(), *self._policies(run)])

    @staticmethod
    def _normalize(
        contract_id: str,
        draft: list[Finding],
        policies: dict[tuple[str, int | None, str], Chunk],
    ) -> tuple[list[RejectedFinding], list[Finding]]:
        """Severity always comes from the policy file; findings about other contracts are
        rejected."""
        wrong: list[RejectedFinding] = []
        candidates: list[Finding] = []
        for finding in draft:
            if finding.contract_id != contract_id:
                wrong.append(RejectedFinding(finding, ("wrong_contract",)))
                continue
            policy = policies.get(
                (finding.policy_id, finding.policy_version, finding.policy_numeral)
            )
            if policy is not None and policy.severity is not None:
                finding = finding.model_copy(update={"severity": policy.severity})
            candidates.append(finding)
        return wrong, candidates


def _dedupe(findings: list[Finding]) -> list[Finding]:
    seen: set[tuple[str, str, str, str]] = set()
    unique: list[Finding] = []
    for f in findings:
        key = (f.contract_id, f.clause, f.policy_id, f.policy_numeral)
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def _vendor_line(contract_id: str, rfc: str, data: dict[str, Any]) -> str:
    if not data.get("found"):
        return f"{contract_id}: el RFC {rfc} no aparece en el padrón interno de proveedores."
    reason = f" ({data['motivo']})" if data.get("motivo") else ""
    return f"{contract_id}: {data['razon_social']} (RFC {rfc}) — estatus {data['estatus']}{reason}."


def _error_code(error: Exception) -> str:
    if isinstance(error, LLMUnavailableError):
        return "llm_unavailable"
    if isinstance(error, LLMError):
        return "llm_error"
    if isinstance(error, ContextBudgetError):
        return "context_budget"
    return "invalid_model_output"


def _feedback(rejected: list[RejectedFinding]) -> str:
    return "; ".join(
        f"cláusula {r.finding.clause} / {r.finding.policy_id} "
        f"{r.finding.policy_numeral}: {', '.join(r.reasons)}"
        for r in rejected
    )
