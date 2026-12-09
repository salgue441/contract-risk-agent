"""Compose the final user-facing answer (Spanish) from the deterministic run results."""

from __future__ import annotations

from collections.abc import Sequence

from riskagent.agent.models import AgentAnswer, Intent, SourceRef
from riskagent.agent.run import RunContext
from riskagent.domain.models import Chunk, Finding

_SEVERITY_ORDER = {"alta": 0, "media": 1, "baja": 2}
_HUMAN_NOTE = (
    "Nota: esta revisión es informativa. No apruebo ni firmo contratos; cualquier aprobación "
    "requiere autorización humana."
)
_ASK_CONTRACT = (
    "¿A qué contrato te refieres? Indícame su identificador (por ejemplo, C-01) o el nombre de "
    "la contraparte."
)
_ERRORS = {
    "llm_unavailable": "el servicio del modelo no está disponible",
    "llm_error": "el modelo devolvió un error",
    "invalid_model_output": "el modelo no devolvió una respuesta válida",
}


def _sorted(findings: Sequence[Finding]) -> list[Finding]:
    return sorted(findings, key=lambda f: (_SEVERITY_ORDER[f.severity], f.contract_id, f.clause))


def _clause_label(clause: str) -> str:
    return "Partes" if clause == "partes" else f"Cláusula {clause}"


def _finding_line(finding: Finding) -> str:
    return (
        f"- [{finding.severity.upper()}] {_clause_label(finding.clause)}: "
        f"{finding.recommendation} (Política {finding.policy_id} v{finding.policy_version} "
        f"§{finding.policy_numeral})\n"
        f"    Contrato: «{finding.contract_quote}»\n"
        f"    Política: «{finding.policy_quote}»"
    )


def _findings(run: RunContext) -> list[Finding]:
    accepted = [f for fs in run.accepted.values() for f in fs]
    return _sorted([*accepted, *run.vendor_findings])


def _sources(run: RunContext, findings: Sequence[Finding]) -> list[SourceRef]:
    contract = {(c.doc_id, c.clause): c for cs in run.clauses.values() for c in cs}
    contract.update({(c.doc_id, c.clause): c for c in run.parties.values()})
    policy = {(c.doc_id, c.version, c.clause): c for c in run.valid_policies or []}
    chunks: dict[str, Chunk] = {}

    def add(chunk: Chunk | None) -> None:
        if chunk is not None:
            chunks.setdefault(chunk.chunk_id, chunk)

    for f in findings:
        add(contract.get((f.contract_id, f.clause)))
        add(policy.get((f.policy_id, f.policy_version, f.policy_numeral)))
    for note in run.notes:
        add(contract.get((note.contract_id, note.clause)))
        doc_id, _, numeral = note.policy_ref.partition("/")
        add(policy.get((doc_id, note.policy_version, numeral)))
    add(run.qa_chunk)
    return [
        SourceRef(ref=c.ref, chunk_id=c.chunk_id, kind=c.kind.value, version=c.version)
        for c in chunks.values()
    ]


def compose_answer(
    *, trace_id: str, intent: Intent, contract_ids: Sequence[str], run: RunContext
) -> AgentAnswer:
    findings = _findings(run)
    lines: list[str] = []
    rejected = sum(len(v) for v in run.rejected.values())

    if intent is Intent.POLICY_QA:
        lines += _policy_lines(run)
    elif not contract_ids:
        lines.append(_ASK_CONTRACT)
    else:
        if run.unknown_contracts:
            lines.append("No encontré en el repositorio: " + ", ".join(run.unknown_contracts) + ".")
        if run.action_refused:
            lines.append(
                "No puedo ejecutar esa acción. Solo analizo contratos y creo solicitudes de "
                "aprobación pendientes; la firma o modificación la realiza una persona."
            )
        lines += _contract_lines(intent, contract_ids, findings, run)

    if run.error:
        lines.insert(
            0,
            f"No pude completar el análisis con el modelo ({_ERRORS.get(run.error, run.error)}). "
            "Lo siguiente proviene solo de verificaciones deterministas.",
        )
    elif run.failed_clauses:
        lines.insert(0, _incomplete_notice(run))
    if rejected:
        run.warn(
            f"{rejected} hallazgo(s) se descartaron porque sus citas no pudieron verificarse "
            "contra los textos fuente."
        )
    if run.warnings:
        lines.append("Advertencias:")
        lines += [f"- {w}" for w in run.warnings]
    if intent in (Intent.REVIEW, Intent.ACTION, Intent.VENDOR) and contract_ids:
        lines.append(_HUMAN_NOTE)

    return AgentAnswer(
        trace_id=trace_id,
        intent=intent,
        text="\n".join(lines),
        findings=findings,
        approval_notes=list(run.notes),
        sources=_sources(run, findings),
        warnings=list(run.warnings),
        pending_request_id=next(iter(run.pending.values()), None),
        rejected_findings=rejected,
        error=run.error,
        incomplete=bool(run.failed_clauses) and run.error is None,
        failed_clauses=list(run.failed_clauses),
    )


def _incomplete_notice(run: RunContext) -> str:
    labels = ", ".join(
        f"{chunk_id.partition('/')[0]} cláusula {chunk_id.partition('/')[2]}"
        for chunk_id in run.failed_clauses
    )
    return (
        f"REVISIÓN INCOMPLETA: no pude analizar con el modelo: {labels}. Los hallazgos que siguen "
        "cubren solo el resto del contrato; la ausencia de hallazgos en esas cláusulas no "
        "significa que cumplan las políticas."
    )


def _policy_lines(run: RunContext) -> list[str]:
    if run.qa_text and run.qa_chunk:
        chunk = run.qa_chunk
        return [f"{run.qa_text}\nFuente: {chunk.doc_id} v{chunk.version} §{chunk.clause}."]
    if run.error:
        return []
    return ["No encontré sustento verificable en las políticas vigentes para responder."]


def _contract_lines(
    intent: Intent, contract_ids: Sequence[str], findings: list[Finding], run: RunContext
) -> list[str]:
    lines: list[str] = []
    known = [c for c in contract_ids if c in run.clauses or c in run.parties]
    if intent is Intent.ACTION:
        for contract_id, request_id in run.pending.items():
            lines.append(
                f"Creé la solicitud de aprobación {request_id} para {contract_id} (estado: "
                "pendiente). No aprobé ni firmé el contrato: requiere autorización humana."
            )
    if intent in (Intent.VENDOR, Intent.ACTION):
        lines += [f"Proveedor — {line}" for line in run.vendor_lines]
    for contract_id in known:
        mine = [f for f in findings if f.contract_id == contract_id]
        if intent is Intent.REVIEW:
            failed = [c for c in run.failed_clauses if c.startswith(f"{contract_id}/")]
            if not mine and failed and run.error is None:
                lines.append(
                    f"Contrato {contract_id}: no encontré incumplimientos en las cláusulas que sí "
                    "pude revisar, pero la revisión está incompleta."
                )
            elif not mine and run.error is None:
                lines.append(
                    f"Contrato {contract_id}: no encontré incumplimientos verificables de las "
                    "políticas vigentes."
                )
            elif mine:
                lines.append(f"Contrato {contract_id}: {len(mine)} hallazgo(s).")
        elif mine:
            lines.append(f"Hallazgos para {contract_id}:")
        lines += [_finding_line(f) for f in mine]
    lines += [note.message for note in run.notes]
    return lines
