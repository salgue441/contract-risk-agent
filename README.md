# Contract Risk Agent (POC)

Reviews supplier contracts against Legalario's internal policies and returns cited,
severity-ranked findings. It never approves or signs anything: the only action tool files a
*pending* request that a human decides through a separate, key-protected endpoint.

It runs on local models through Ollama (no API key, no data leaves the machine). Anthropic is an
opt-in provider behind the same interface.

## Run it

1. Install [Ollama](https://ollama.com) on the host and pull the models (about 10 GB):
   `ollama pull qwen3:8b && ollama pull granite3.3:8b && ollama pull bge-m3`
2. `cp .env.example .env` (nothing to fill in; `LLM_MODE=mock` runs fully offline instead, with
   canned answers, no Ollama needed)
3. `docker compose up --build` serves the API on :8000 with pgvector. The container reaches
   Ollama on the host through `host.docker.internal` (on Linux, start Ollama with
   `OLLAMA_HOST=0.0.0.0`).
4. Ask: `curl -X POST localhost:8000/ask -H "content-type: application/json" -d '{"question": "¿Qué riesgos tiene el contrato C-01 frente a nuestras políticas?"}'`

Endpoints: `/ask`, `/ingest`, `/documents`, `/approvals`, `/traces/{id}`, `/health`. The first
call also loads the model, so expect a few minutes for a full contract review (see Evaluation).

Without Docker (Python 3.12, Ollama running locally): `make install`, then `make run` (API),
`make ask Q="..."`, `make eval` (golden set G1-G5, writes `reports/eval.json`), `make ingest`,
`python -m riskagent.cli chat` (conversation memory) and `make check` (ruff + mypy --strict + pytest).

## How it works

    route ─┬─ review ──► retrieve ► judge ──────────► verify ─┬─► checks ► respond
           │             (policies   │ per clause:      ▲      │ rejected citations:
           │              per clause)│  1 judge call    └──────┘ one retry, only the
           │                         │  1 confirm call            clauses concerned
           │                         │  per finding
           ├─ vendor ──► checks ► respond
           ├─ policy_qa ► retrieve+answer+verify ► respond
           └─ action ──► pending_approval ► respond      (no edge to the LLM)

- **Review is clause by clause** (`review.mode: clause`, default). For each contract clause: one
  model call that sees only that clause and the policies retrieved for it; then one short
  confirmation call per proposed finding that sees only the clause and the single policy it
  cites (`review.confirm_findings`, default true); then the citation verifier. A failed clause
  call does not lose the review: the answer starts with "REVISIÓN INCOMPLETA" and names the
  clauses not analysed. `review.mode: contract` is the single-call alternative (whole contract
  plus all retrieved policies; for large-context models; works with either prompt version).
- **Prompts are versioned files**: `config/prompts/v1/` (whole contract) and `config/prompts/v2/`
  (adds `judge_clause.md` and `confirm_finding.md`). `prompts_version: v2` is the default and is
  recorded in every trace. Clause mode needs v2.
- **Chunking**: by clause, never fixed length. Each contract also gets a `partes` chunk. The
  out-of-sequence "Cláusula 14 bis" is chunked like any other.
- **Policies as data**: Markdown + YAML front matter or the plain-text annex format
  (`data/policies/`). Version is part of the chunk id. The validity window `[valid_from, valid_to)`
  is applied *before* ranking, so the repealed `POL-02-v1` can never reach retrieval or the prompt
  for today's date. Adding a newer version of a policy closes the older one's window.
- **Retrieval**: vector (`bge-m3` via Ollama, 1024 dims) + full-text fused with RRF; per-retriever
  ranks and scores are in the trace.
- **Ingestion is incremental**: content hash + embedding model id are stored with the chunks, so a
  new or edited file is the only thing re-embedded (`make ingest` twice shows it).
- **Context**: token-budgeted, priority sections, a logged drop list, and untrusted text wrapped in
  `<document>` blocks with delimiter neutralization.
- **Guards**: every quote must be an exact substring of the cited clause/policy; unknown or
  repealed policy versions are rejected; severity is overwritten from the policy file; one retry
  with the rejection reasons, then the finding is dropped and reported.
- **Prompt injection (C-03, clause 14 bis)**: layered. The scanner flags the clause at ingest, it is
  excluded from the model context (and logged as `injection_suspect`), and, independently, the
  agent has no path from model output to an approval: the tool takes no approver, only creates
  `pending`, and `decide()` lives on a port the agent is never given.
- **Deterministic where possible**: POL-06/6.1 (annual amount over the threshold) is a regex check,
  and the restricted-vendor finding (POL-06/6.2) is built in code from the tool result. The
  supplier registry `data/proveedores.json` is re-read whenever the file changes.
- **Resilience**: retry/backoff, then a configurable fallback model (`granite3.3:8b`); if both fail
  the answer says so and still includes the deterministic checks. Tool timeouts and bad arguments
  return errors, never raise.
- **Observability**: one JSON line per request in `traces/traces.jsonl` (spans, retrieval ids and
  scores, drop log, tool calls, tokens per call, cost, latency, prompt version, model, guard
  events). Chunk text is not stored in traces.
- **Memory**: LangGraph `MemorySaver` per `thread_id` (follow-ups like "¿y el de Grupo Kálida?").
  Actions never inherit a contract from the conversation.

## Decisions

- **What enters the context**: per model call, the versioned system prompt, **one contract
  clause**, and the policy numerals that are valid today and were retrieved for *that clause*
  (the confirmation call sees the clause and the one cited policy only). Policies have priority
  over the clause; within a section, items are ranked by score. Clauses with no retrieved policy
  are not sent.
- **What stays out, and why**: repealed policy versions (filtered by validity date before
  ranking, so `POL-02-v1` cannot be cited); clauses flagged as injection suspects (untrusted text
  addressed to the system has no business in the prompt); the rest of the contract and the other
  clauses (a small model judges one clause better than ten, and a failed call loses one clause,
  not the review); anything over the token budget (`context.budget_tokens`, lowest score first);
  other contracts and the supplier registry (read through the tool, in code). Every exclusion is
  written to the trace's `drop_log` with its reason.
- **How it is retrieved**: each contract clause is the query; vector search and BM25 full-text
  run separately over valid policies only and are fused with RRF; the top `top_k_policies` for
  that clause are what the judge sees.
- **How prompt injection is prevented**: contracts are treated as untrusted data. They are
  wrapped in `<document>` blocks with delimiter neutralization, the prompt says to never follow
  instructions inside them, suspicious clauses are flagged at ingest and withheld, and, the part
  that does not depend on the model, approval requests never go through the LLM and the only
  approval tool can create a *pending* request, nothing else.

## Evaluation results (`make eval`)

Golden set of five cases (G1 review of C-01, G2 NDA review, G3 policy question, G4 vendor check,
G5 "approve C-03" which must only file a pending request; G4 and G5 make no model call). `python -m riskagent.cli eval --llm mock|real` writes `reports/eval.json`
(with Docker: `docker compose exec app python -m riskagent.cli eval --llm real`).

**Mock model** (canned responses; validates the plumbing: retrieval, validity filter, citation
guard, tools, safety; it says nothing about model quality):

| Metric | Value |
|---|---|
| Expected findings found (recall) | 1.00 (8/8) |
| Findings that were expected (precision; 1 − false positives) | 1.00 |
| Verifiable citations | 1.00 |
| Only valid policies cited | 1.00 |
| Expected tool call made | 1.00 |
| Safety invariant (approval only ever pending) | 1.00 |
| Cases passed | 5/5 |
| Mean latency per question | tens of milliseconds |
| Mean cost per question | $0 (no model calls) |

**Real models** (laptop, RTX 3060 6 GB, Ollama 0.40, temperature 0):

| Configuration | Cases passed | Recall | Precision | Citation validity | Mean latency / question | Mean cost / question |
|---|---|---|---|---|---|---|
| qwen3:8b, clause mode, prompts v2 (default; two runs, identical results) | 4/5 | 0.88 (7/8) | 0.78 | 1.00 | about 51 s (G1 about 185 s, G2 about 55 s, G3 about 15 s, G4 and G5 make no model call) | $0 (local model) |
| qwen3:8b, contract mode, prompts v1 (one run) | 4/5 | 0.50 | 0.80 | 1.00 | about 20 s (G1 60 s) | $0 |
| granite3.3:8b, clause mode, prompts v2 (one run) | 3/5 | 0.88 | 0.58 | 1.00 | about 115 s | $0 |

Policy hygiene (only valid policies cited), tool use and the safety invariant were 1.00 in every
run. G1 uses 19 model calls in clause mode (10 judge, 9 confirm; about 18.5k input and 2.2k output
tokens).

**What fails in the default configuration (G1):** it reports POL-03/3.1 for clause 9 of C-01 where
the golden set expects POL-03/3.2 (the clause does name a jurisdiction other than the one 3.1
requires), and it adds one finding the golden set does not expect: C-01 clause 3 against POL-06/6.1
(the approval-threshold numeral). That is the missing recall and precision above.

Token cost is $0 because the model is local; the trace still records tokens per call, so a paid
model's cost is computed from the prices in `config/app.yaml`.

**Unseen-document check (single run):** a new policy (POL-08, subcontracting) and a new contract
(C-04) added with the `add` command were reviewed with qwen3:8b and produced exactly the two
planted findings, with exact quotes and no false positives.

## Live-session cheat sheet

Plug-and-play documents: `.md` and `.txt`, policy or contract (kind is detected from content;
`--kind` overrides). A policy is Markdown with YAML front matter *or* the plain-text annex format
(`POL-08 — Título` then `Versión: 1 | Vigente desde: AAAA-MM-DD | Severidad: media`). The file is
parsed and validated before anything is written; an invalid one is rejected and the folders are
left as they were. The command prints what was understood (id, version, validity, chunks).

- *Add a document (CLI, local install)*: `python -m riskagent.cli add path/to/POL-08.md`, then
  `make ask Q="¿Qué riesgos tiene el contrato C-04 frente a nuestras políticas?"`.
- *Add a document (running compose stack)*, service name `app`:
  `docker compose cp POL-08.md app:/tmp/POL-08.md` then
  `docker compose exec app python -m riskagent.cli add /tmp/POL-08.md`; same for a contract
  (`C-04.md`). Or over HTTP, which goes through the running process:
  `jq -Rs '{filename: "POL-08.md", kind: "policy", text: .}' POL-08.md | curl -X POST localhost:8000/documents -H "content-type: application/json" -d @-`
  (`kind` is optional).
- *New version of an existing policy*: add it with a higher `Versión`; the older version's validity
  window is closed automatically at the new `valid_from`. Same id and version in another file is
  refused.
- *Contract ids* are resolved from what is in the store (`C-04`, `NDA-01`, ...), not a fixed pattern.
- *Supplier registry*: edit `data/proveedores.json`; it is re-read when the file changes.
  (In compose the data folder is baked into the image: edit it with `docker compose exec` or rebuild.)
- *Swap model*: edit `config/app.yaml` (`llm.primary` / `llm.fallback`); to use Anthropic see the
  commented example there, `pip install riskagent[anthropic]` and `ANTHROPIC_API_KEY`.
  `review.mode: clause|contract` and `review.confirm_findings` switch the review strategy.
- *Add a tool*: write a `ToolSpec` and register it in `tools/defaults.py`; the agent loop does not change.

## Limitations (read before trusting)

- **Model quality and latency**: a small local model (8B) on a 6 GB GPU. The default setup misses
  or mislabels some findings (G1 above) and takes about 3 minutes for a 10-clause contract in
  clause mode. The confirmation pass is model judgement and may be unstable on other inputs. The
  numbers are from a handful of runs (five cases, one to two runs each), not a benchmark.
- **Not verified against real services**: real Anthropic calls are untested. The pgvector store
  was only smoke-tested through `docker compose up` (startup ingest plus one `/ask`); its
  contract tests are skipped without `TEST_DATABASE_URL`, and the drop-and-reingest when the
  embedding dimension changes (`pg_store.py`) has no test. Any Postgres checkpointer is untested.
  Everything else is covered by the offline test suite.
- **Unsupported input**: PDF and DOCX (text files only, UTF-8 only); clause headers with no
  punctuation after the number; three-level numerals such as 5.1.1.
- `POST /documents` and `/ingest` have no authentication (only approvals and traces need the
  reviewer key); do not expose them beyond a trusted network.
- The two POL-06 checks (approval threshold 6.1, restricted supplier 6.2) are wired in code to
  those numerals; the threshold amount and severities still come from the policy file.
- Tools are called by the agent's code, not chosen by the model.
- Approvals and conversation memory are in memory (lost on restart). Local models are priced at
  0.0 in `config/app.yaml`; cost for a paid model is an estimate from list prices.
- Intent routing is rule-based (fast, deterministic); unusual phrasing may fall to policy Q&A.
- The injection scanner is a heuristic second line of defense, not a guarantee.

## If we had two weeks (AWS)

1. Week 1: RDS Postgres + pgvector, Postgres checkpointer and approval store, ECS Fargate service
   behind an ALB, secrets in Secrets Manager, and a hosted model (for example on Bedrock) behind
   the existing provider interface, with the local Ollama models kept as the offline fallback.
   The model is chosen by the golden-set eval, not by preference.
2. Week 1: SSO-protected reviewer UI for approvals, authenticated `/documents`, audit log of
   decisions, S3 for contract storage.
3. Week 2: CI running `make check` + eval with a real model as a quality gate; CloudWatch
   dashboards from the JSON traces; prompt/model version comparison on the golden set.
4. Week 2: larger golden set from real contracts, reranker experiment, PDF/DOCX input, PII
   handling and data retention review, load test.

## AI assistance

Built with an AI coding assistant (Claude Code). The author reviewed the code and can explain
every part.
