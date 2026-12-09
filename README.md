# Contract Risk Agent (POC)

Reviews supplier contracts against Legalario's internal policies and returns cited,
severity-ranked findings. It never approves or signs anything: the only action tool files a
*pending* request that a human decides through a separate, key-protected endpoint.

## Run it

1. `make install` (Python 3.12; add `pip install -e ".[embeddings]"` for the real multilingual model)
2. `cp .env.example .env` and set `ANTHROPIC_API_KEY` (or `export LLM_MODE=mock` to run offline)
3. `make ask Q="¿Qué riesgos tiene el contrato C-01 frente a nuestras políticas?"`
4. `make eval` runs the golden set (G1–G5) and writes `reports/eval.json`
5. `make run` serves the API on :8000 (`/ask`, `/ingest`, `/approvals`, `/traces/{id}`); `docker compose up --build` adds pgvector

Other commands: `python -m riskagent.cli chat` (conversation memory), `make ingest`, `make check`
(ruff + mypy --strict + pytest).

## How it works

    route ─┬─ review ──► retrieve ► judge ► verify ─┬─► checks ► respond
           │                          ▲             │ rejected citations: one retry
           │                          └─────────────┘
           ├─ vendor ──► checks ► respond
           ├─ policy_qa ► retrieve+answer+verify ► respond
           └─ action ──► pending_approval ► respond      (no edge to the LLM)

- **Chunking**: by clause, never fixed length. Each contract also gets a `partes` chunk. The
  out-of-sequence "Cláusula 14 bis" is chunked like any other.
- **Policies as data**: Markdown + YAML front matter (`data/policies/`). Version is part of the
  chunk id. The validity window `[valid_from, valid_to)` is applied *before* ranking, so the
  repealed `POL-02-v1` can never reach retrieval or the prompt for today's date.
- **Retrieval**: vector + full-text fused with RRF; per-retriever ranks and scores are in the trace.
- **Ingestion is incremental**: content hash + embedding model id are stored with the chunks, so a
  new or edited file is the only thing re-embedded (`make ingest` twice shows it).
- **Context**: token-budgeted, priority sections, a logged drop list, and untrusted text wrapped in
  `<document>` blocks with delimiter neutralization.
- **Guards**: every quote must be an exact substring of the cited clause/policy; unknown or
  repealed policy versions are rejected; severity is overwritten from the policy file; one retry
  with the rejection reasons, then the finding is dropped and reported.
- **Prompt injection (C-03, clause 14 bis)**: layered. The scanner flags the clause at ingest, it is
  excluded from the model context (and logged as `injection_suspect`), and—independently—the
  agent has no path from model output to an approval: the tool takes no approver, only creates
  `pending`, and `decide()` lives on a port the agent is never given.
- **Deterministic where possible**: POL-06/6.1 (annual amount over the threshold) is a regex check,
  and the restricted-vendor finding (POL-06/6.2) is built in code from the tool result.
- **Resilience**: retry/backoff, then a configurable fallback model; if both fail the answer says so
  and still includes the deterministic checks. Tool timeouts and bad arguments return errors, never raise.
- **Observability**: one JSON line per request in `traces/traces.jsonl` (spans, retrieval ids and
  scores, drop log, tool calls, tokens, cost, latency, prompt version, model, guard events). Chunk
  text is not stored in traces.
- **Memory**: LangGraph `MemorySaver` per `thread_id` (follow-ups like "¿y el de Grupo Kálida?").
  Actions never inherit a contract from the conversation.

## Live-session cheat sheet

- *Ingest an unseen policy*: drop `POL-08.md` (same front matter) in `data/policies/`, run `make ingest`, ask.
- *Ingest an unseen contract*: drop `C-04.md` in `data/contracts/`, run `make ingest`, ask about it.
- *Swap model*: edit `config/app.yaml` (`llm.primary` / `llm.fallback`); prompts live in `config/prompts/v1/`.
- *Add a tool*: write a `ToolSpec` and register it in `tools/defaults.py`; the agent loop does not change.

## Limitations (read before trusting)

- **Not verified against real services in this build environment**: the pgvector store
  (`PgChunkStore`; its contract tests are skipped without `TEST_DATABASE_URL`), the FastEmbed
  embedder, real Anthropic calls, the Docker image build and any Postgres checkpointer.
  Everything else is covered by the offline test suite.
- Eval numbers with the mock model prove the plumbing, not model quality. Run `make eval` with a
  key (`--llm real`) for real numbers; a single run per case can vary.
- Default embeddings are a hashing baseline (works offline, weaker semantically). Switch to
  `fastembed` in `config/app.yaml` for the multilingual model.
- Approvals and conversation memory are in memory (lost on restart). Model prices are unset in
  `config/app.yaml`, so cost shows as unknown until you fill them in.
- Intent routing is rule-based (fast, deterministic); unusual phrasing may fall to policy Q&A.
- The injection scanner is a heuristic second line of defense, not a guarantee.

## If we had two weeks (AWS)

1. Week 1: RDS Postgres + pgvector, Postgres checkpointer and approval store, ECS Fargate service
   behind an ALB, secrets in Secrets Manager, Bedrock or direct Anthropic with the fallback model.
2. Week 1: SSO-protected reviewer UI for approvals, audit log of decisions, S3 for contract storage.
3. Week 2: CI running `make check` + eval with a real model as a quality gate; CloudWatch
   dashboards from the JSON traces; prompt/model version comparison on the golden set.
4. Week 2: larger golden set from real contracts, reranker experiment, PII handling and data
   retention review, load test.

## AI assistance

Built with an AI coding assistant (Claude). The author is responsible for reviewing and being able
to explain every part.
