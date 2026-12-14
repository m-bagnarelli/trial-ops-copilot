# Trial Ops Copilot — Roadmap

Chat assistant for clinical-operations teams at a CRO. It answers questions about studies,
sites and monitoring rules (RAG + Knowledge Graph through one central LangGraph flow) and
performs operational actions (schedule a monitoring visit, log a protocol deviation, assign a
CRA) **only** through an MCP Server. Built for the CraftLabs AI challenge.

Design doc: https://claude.ai/artifact/KHNm8B51jZezqZqAzfhHE8

> Demo project. Not affiliated with any sponsor or CRO. Study-level data comes from the public
> ClinicalTrials.gov registry; every person (CRA, investigator) is fictional.

## Guiding rules

- The LLM picks the route through tool-calling. No `if/else` or keyword routing anywhere in the agent.
- Informational flow (RAG + KG) never writes. The MCP Server is the only writer, and it writes only to the CTMS.
- New MCP tools appear in the agent without touching agent code.
- Every stage ends with something runnable and a test. Small increments.
- No secrets in the repo; everything through `.env`.

## Stages

Status: `[ ]` todo · `[~]` in progress · `[x]` done

### Stage 0 — Project skeleton  `[x]`
- [x] Git repo `trial-ops-copilot`, `.gitignore`, README stub with disclaimer (license: to decide)
- [x] `pyproject.toml` managed with `uv` (Python 3.12), `ruff` + `pytest` configured
- [x] Package layout: `src/trial_ops_copilot/{agent,knowledge,kg,rag,mcp_actions,ctms,data}` + `config.py`
- [x] `.env.example` (LLM provider + key, Neo4j URL, MCP URL)
- [x] `docker-compose.yml` with Neo4j (other services are added in later stages)
- [x] `Makefile` targets: `setup`, `test`, `lint`, `fmt`, `data`, `seed`, `up`, `down`
- [x] GitHub Actions: lint + tests on push

**Done when:** `make setup && make test` passes on a clean clone.

### Stage 1 — Data  `[x]`
- [x] `trial_ops_copilot.data.ctgov`: ClinicalTrials.gov API v2, GSK-sponsored respiratory studies (asthma, COPD) in Argentina, Spain, Mexico, Poland. Keeps only study, phase, status, condition, intervention, site, city, country. **No person names or contacts** (requested fields exclude them and the normalizer drops them; tested).
- [x] Run it and commit the normalized snapshot `data/trials/studies.json`: 18 studies, 317 sites (lead sponsor GSK; active, or completed since 2020). The demo never depends on the live API.
- [x] CTMS schema in SQLite (`ctms/schema.sql`): `studies`, `sites`, `cras`, `site_assignments`, `monitoring_visits`, `protocol_deviations`
- [x] `trial_ops_copilot.ctms.seed`: fictional CRAs (primary + backup per site, same country), visit history, ~15% overdue sites, a demo site always overdue (first Argentine site of an active phase 3 asthma study: `0006` with the current snapshot), a few open deviations. Deterministic.
- [x] 4 synthetic SOPs in `data/docs/sops/` (monitoring visits, deviations, site activation + CRA assignment, escalation)
- [x] `trial_ops_copilot.data.ich`: download the public ICH E6(R3) guideline (not committed)

Commands: `make data` (everything) · `make seed` (CTMS only, from the committed snapshot).

**Done when:** `make data` builds everything from scratch and a test checks counts and that no personal fields exist.

### Stage 2 — Knowledge Graph  `[x]`
- [x] Graph model (`kg/model.py`): Sponsor -SPONSORS-> Study -STUDIES-> Condition, Study -TESTS-> Intervention, Study -CONDUCTED_AT-> Site -LOCATED_IN-> Country, CRA -BASED_IN-> Country
- [x] Dynamic part from the CTMS: CRA -MONITORS {role}-> Site, and site properties `last_visit_date`, `next_visit_date`, `open_deviations`; `make kg-refresh` reloads only this part
- [x] Loader (`kg/loader.py`, `make kg`): constraints + UNWIND/MERGE, idempotent
- [x] Parametrized query library (`kg/queries.py`), Pydantic-validated, no free-form Cypher: `find_studies`, `study_sites`, `site_details`, `overdue_sites`, `backup_cras_for_site`, `cras`. `catalog()` exposes names + JSON schemas for Stage 4
- [x] Tests: pure model tests always; Neo4j integration tests opt-in via `NEO4J_TEST_URI` (`make test-kg`), and in CI with a Neo4j service

**Done when:** demo questions 1 and 3 (KG part) return correct rows from the query library; graph visible in Neo4j Browser.

### Stage 3 — RAG  `[x]`
- [x] Loaders (`rag/documents.py`): SOPs split by `## N.` sections; ICH E6(R3) PDF split with its own table of contents (110 sections, incl. appendices and glossary)
- [x] Chunking (`rag/chunking.py`): never across sections, paragraph packing up to 1200 chars with one-paragraph overlap, contextual header embedded with each chunk
- [x] Local embeddings (FastEmbed, `BAAI/bge-small-en-v1.5`, CPU, no API key, cached in `data/models/`) + Qdrant in embedded mode (`data/index/`, no server) + BM25, fused with Reciprocal Rank Fusion (`rag/retriever.py`, `make rag`, `make rag-search Q=...`)
- [x] One hit per section; optional `source` filter (`sop` | `ich`)
- [x] Every hit carries its citation (document + section); `format_context()` numbers the evidence for the Stage 4 synthesizer
- [x] Retrieval eval (`evals/rag_retrieval.jsonl`, 15 questions; `make eval-rag`): hit@1, hit@5, recall@5 and MRR for dense, BM25 and hybrid

**Done when:** demo question 2 retrieves the right SOP and ICH E6 sections (hit@5 reported in `evals/reports/rag_retrieval.md`).

**Result:** dense hit@5 1.0, MRR 0.89; hybrid 0.93 / 0.79; BM25 0.80 / 0.76. Dense is the default: our questions are paraphrases and BM25 adds noise (`evals/reports/rag_retrieval.md`). Demo question 2 as typed gets SOP-MON-001 §3 at rank 1, but the five short SOP sections crowd ICH E6 §3.11.4 out of the top 5. A standalone query per source ("How often should monitoring visits be performed at trial sites?", `source="ich"`) returns §3.11.4 at rank 1, so that becomes the Stage 4 planner's job.

### Stage 4 — Informational graph (`query_knowledge`)  `[x]`
- [x] LangGraph subgraph (`knowledge/graph.py`): plan (Claude structured output picks typed KG queries and/or doc searches), run all calls in parallel with `Send`, re-plan with the evidence (max 3 rounds) to chain calls, synthesize with [n] citations
- [x] Plan schema built from the KG query library (discriminated union, one model per query), so the LLM can only pick existing queries with valid parameters
- [x] Planner rewrites the question into standalone doc searches, one per source when it asks for both ("our SOP and ICH E6")
- [x] Exposed to the agent as a single tool `query_knowledge(question)` (`knowledge/service.py`); CLI `make ask Q="..."` prints each step
- [x] Tests run the real graph with a scripted planner/synthesizer and in-memory data; live smoke test opt-in (`make smoke`)

**Done when:** demo questions 1–3 are answered end to end through the subgraph.

**Result (live, Claude Sonnet 5.5):** Q1 took 2 planning rounds (find_studies, then study_sites for both studies in parallel) and listed 18 sites with their primary CRA. Q2 ran one search per source and cited SOP-MON-001 §3 and ICH E6 §3.11.4. Q3 combined site_details + backup_cras_for_site with the SOP rule (78 days > 8 weeks, under the 12-week escalation trigger) and named Ana Ruiz as backup.

### Stage 5 — MCP action server  `[x]`
- [x] MCP server (official `mcp` SDK, `MCPServer`, the class formerly known as FastMCP; Streamable HTTP on :8001) with `schedule_monitoring_visit`, `log_protocol_deviation`, `assign_cra`
- [x] Typed inputs (`Annotated` + Pydantic `Field`) and Pydantic outputs → MCP input and output JSON schemas; rule violations come back as tool errors citing the SOP (unknown site, date in the past, CRA not in country, double booking, primary = backup); SOP reminders as `warnings`
- [x] Business rules live in `mcp_actions/actions.py` (plain Python, tested directly); `server.py` only publishes them
- [x] Writes go only to the CTMS; after each write the dynamic part of the KG is refreshed (best effort)
- [x] Contract tests with the MCP client (`Client(server)`): list tools and schemas, call, rule errors, invalid arguments
- [x] `Dockerfile` + `mcp-actions` service in `docker-compose.yml` (profile `app`: `make up-all`); `make mcp` runs it on the host

**Done when:** MCP Inspector lists the three tools and the contract tests pass.

### Stage 6 — Agent + UI
- [x] LangGraph agent (`agent/graph.py`): tool-calling loop (agent → tools → agent); tools = `query_knowledge` + MCP tools discovered at runtime (`langchain.mcp.MCPAdapter`, the successor of `langchain-mcp-adapters`)
- [x] Conversation memory: checkpointer (provided by `langgraph dev`; `InMemorySaver` in `make chat`)
- [x] Human confirmation (`interrupt()`) before any MCP tool, regardless of its name: approve / edit / reject, Agent Inbox payload so Agent Chat UI renders it (`REQUIRE_ACTION_APPROVAL`)
- [x] `langgraph.json` + `langgraph dev` (`make agent`); UI = hosted Agent Chat UI (https://agentchat.vercel.app), no custom frontend; terminal chat `make chat`
- [x] Test that the only conditional edge is `tools_condition` (no content-based routing)
- [x] Agent added to `docker-compose.yml` (profile `app`, `make up-all`)

**Done when:** the full 5-message demo runs in Agent Chat UI.

### Stage 7 — Extensibility proof  `[x]`
- [x] `reassign_cra` added to the MCP Server only (`mcp_actions/`); restart that service and the agent uses it with zero agent changes (the agent factory re-discovers MCP tools on every run, and every MCP tool gets the same approval step)
- [x] Documented as a step of the demo; the Stage 7 commit touches no file under `agent/` or `knowledge/`

### Stage 8 — Copilot as an MCP Server (optional part of the challenge)
- [x] Second MCP server (`copilot_mcp/`, `make copilot-mcp`, :8002) exposing `ask_trial_copilot(question, conversation_id?)` that runs the whole agent; conversations persist in a checkpointer so follow-ups keep context
- [x] Human approval kept over MCP: `ask_trial_copilot` is read-only and returns write actions as `needs_approval`; `review_pending_action(conversation_id, approve|edit|reject)` (a write tool, so VS Code asks for confirmation too) resumes the paused run
- [x] `.mcp.json` (Copilot native format) and `.vscode/mcp.json` (older VS Code format) so VS Code / GitHub Copilot finds it; service in `docker-compose.yml` (profile `app`)
- [ ] Demo question 1 asked from VS Code (pending live test)

### Stage 9 — Evaluation and tracing
- [x] 27 labeled cases in `evals/copilot_cases.jsonl`: KG 8 (one follow-up with conversation history), RAG 7, mixed 3, action 6, out of scope 3; expected facts taken from the data, not from model output
- [x] `make eval` (`agent/evaluate.py`): deterministic checks, no LLM judge: route (right tools, no extra), cited source families, KG queries used, document citations, action name + arguments, answer facts; latency p50/p95 and cost from token usage of every LLM call (agent + planner + synthesizer)
- [x] Actions are proposed, never executed: approval is forced on and the eval reads the call from the interrupt, so the CTMS is untouched
- [x] Traces in LangSmith when `LANGSMITH_TRACING=true` (each case tagged with its id and category); results in `evals/results/copilot_eval.{md,json}`
- [ ] First live run on the Mac (pending, needs the API key)

### Stage 10 — Delivery
- [x] README in English: problem, architecture diagram (Mermaid), how each challenge criterion is met, setup, demo script, limitations
- [x] Architecture decisions in `docs/decisions.md`
- [ ] 3–5 minute demo video
- [ ] Tag `v1.0`

## Demo script (target)

1. "Which phase 3 asthma studies are running in Argentina, and who monitors each site?" → KG
2. "How often should those sites be visited according to our SOP and ICH E6?" → RAG
3. "Site 0006 had no visit in 10 weeks. Is that a problem, and who is the backup CRA in that country?" → KG + RAG
4. "Schedule a monitoring visit at site 0006 next Tuesday with Ana Ruiz" → MCP `schedule_monitoring_visit`
5. "Log a protocol deviation: patient visit out of window at site 0006" → MCP `log_protocol_deviation`
6. "Lucía Ferreyra goes on leave: reassign all her primary sites to Martín Sosa" → MCP `reassign_cra`, a tool added to the MCP Server only (Stage 7), used without touching the agent
