# Trial Ops Copilot

A chat assistant for clinical-operations teams at a CRO (CRAs and clinical trial managers).
It **answers questions** about studies, sites, monitors and monitoring rules by combining **RAG**
(our SOPs and the ICH E6(R3) GCP guideline) with a **Knowledge Graph** (studies, sites, CRAs,
visits, deviations) in one central LangGraph flow. It **performs actions** (schedule a monitoring
visit, log a protocol deviation, assign or reassign a CRA) **only through an MCP Server**, after a
human approves them. The LLM chooses the route through tool calling: there is no keyword or
if/else routing.

> **Disclaimer.** Demo project built for the CraftLabs AI challenge. It is not affiliated with,
> endorsed by, or based on confidential data from any sponsor or CRO. Study-level data comes from
> the public [ClinicalTrials.gov](https://clinicaltrials.gov) registry; every person in the data
> (CRAs, investigators) is fictional, and so are the SOPs and the CTMS records.

**Status:** stages 0–9 built, CI green. Pending: the live demo in Agent Chat UI and VS Code, the
first full `make eval` run, the demo video and the `v1.0` tag. See [docs/ROADMAP.md](docs/ROADMAP.md).

## The problem

A CRA preparing a monitoring trip has to look in three places: the CTMS (which sites, who
monitors them, when they were last visited), the SOPs and ICH E6 (how often a site must be
visited, what to do with a deviation), and then act in the CTMS again (book the visit, log the
deviation). The copilot answers in one place, cites where each fact comes from, and turns a
request into a CTMS action that a human approves before it runs.

## Architecture

```mermaid
flowchart LR
    UI["Agent Chat UI<br/>(hosted, passive)"] -- LangGraph API :2024 --> AG
    VS["VS Code / GitHub Copilot"] -- MCP :8002 --> CM["Copilot MCP server<br/>ask_trial_copilot<br/>review_pending_action"]
    CM --> AG

    subgraph AG["Copilot agent (LangGraph)"]
        A["agent<br/>Claude + tools"] -- tool calls --> T["tools"]
        T -- results --> A
        T -. "write action?<br/>interrupt(): approve / edit / reject" .-> H(("human"))
    end

    T -- query_knowledge --> KS
    T -- "MCP tools, discovered at runtime" --> MA

    subgraph KS["Knowledge subgraph (read only)"]
        P["plan<br/>(structured output)"] -- Send fan-out --> KG["run_kg<br/>6 parametrized Cypher queries"]
        P -- Send fan-out --> RD["search_docs<br/>dense retrieval"]
        KG --> RP{"re-plan?<br/>max 3 rounds"}
        RD --> RP
        RP -- more evidence --> P
        RP -- enough --> SY["synthesize<br/>answer with [n] citations"]
    end

    KG --- N4J[("Neo4j<br/>Knowledge Graph")]
    RD --- QD[("Qdrant embedded<br/>SOPs + ICH E6(R3)")]

    MA["MCP action server :8001<br/>schedule_monitoring_visit<br/>log_protocol_deviation<br/>assign_cra · reassign_cra<br/>(SOP rules enforced here)"] -- "the only writer" --> CT[("CTMS<br/>SQLite")]
    MA -- refresh after each write --> N4J
    CT -. "make kg" .-> N4J
    CTG["ClinicalTrials.gov<br/>public snapshot"] -. "make kg" .-> N4J
```

- **Agent** (`agent/graph.py`): a tool-calling loop over two kinds of tools: `query_knowledge`
  and every tool the MCP action server publishes. The only branch is "did the LLM ask for a
  tool?" (`tools_condition`, checked by a test). Any MCP tool, whatever its name, pauses at
  `interrupt()` for the human's approve / edit / reject.
- **Knowledge subgraph** (`knowledge/`): Claude writes a plan as structured output (a typed union
  of the KG query library plus document searches with a source filter); the calls run in
  parallel (`Send`), the planner may ask for more (up to 3 rounds), and the synthesizer answers
  only from the numbered evidence, with `[n]` citations and a Sources list.
- **Knowledge Graph** (`kg/`): Neo4j loaded from the ClinicalTrials.gov snapshot plus the CTMS.
  The LLM never writes Cypher: it picks one of 6 Pydantic-validated queries.
- **RAG** (`rag/`): section-aware chunks of the 4 SOPs and the ICH E6(R3) PDF, local embeddings
  (FastEmbed `bge-small-en-v1.5`) in embedded Qdrant. Dense retrieval won our retrieval eval.
- **MCP action server** (`mcp_actions/`): official MCP Python SDK, Streamable HTTP. Each tool
  checks the SOP rules (no past dates, CRA in the site's country, no double booking...) and
  returns SOP warnings; it is the only code that writes to the CTMS.
- **Copilot MCP server** (`copilot_mcp/`): the whole agent as two MCP tools for VS Code.

Architecture decisions and the alternatives we rejected: [docs/decisions.md](docs/decisions.md).

## How the challenge criteria are met

| Criterion | How | Where to check |
|---|---|---|
| RAG + Knowledge Graph in one central LangGraph flow | The `query_knowledge` subgraph plans KG queries and document searches together and answers from both with citations | `knowledge/graph.py`, demo message 3 |
| The agent decides the route, no keyword / if-else routing | Routing is tool calling; the planner picks queries via structured output. A test asserts the only conditional edge is `tools_condition` | `tests/test_agent.py::test_routing_is_structural_only`, route accuracy in `make eval` |
| Actions only through an MCP Server | The agent has no CTMS access; writes are MCP tools discovered at runtime, and the rules live in the server | `mcp_actions/`, MCP Inspector |
| Extensible actions | `reassign_cra` was added to the MCP server only; the agent uses it with no code change | Stage 7 commit `564324b` touches nothing under `agent/` |
| Passive UI | Hosted Agent Chat UI on the LangGraph API: no frontend code, no logic in the UI | `make agent` |
| Human in the loop | `interrupt()` before every write; approve / edit / reject in the UI, in the terminal and over MCP | `tests/test_agent.py`, `tests/test_copilot_mcp.py` |
| Optional: expose the copilot over MCP | `ask_trial_copilot` + `review_pending_action`, registered for VS Code in `.mcp.json` | `make copilot-mcp` |
| Public or synthetic data only | ClinicalTrials.gov study and site fields only (no names or contacts, tested); fictional CRAs and SOPs | `tests/test_ctgov.py::test_no_person_level_fields_survive` |
| Quality measured | Retrieval eval (hit@k, MRR per mode) and an end-to-end eval of 27 labeled cases (route, citations, action arguments, answers, latency, cost) | `evals/reports/`, `evals/results/` |

## Setup

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker, an Anthropic API key.

```bash
cp .env.example .env      # set ANTHROPIC_API_KEY (never commit .env)
make setup                # uv sync
make test                 # unit tests (no services, no API calls)
make data                 # fetch the public study snapshot, seed the CTMS, download ICH E6
make up                   # Neo4j at http://localhost:7474
make kg                   # load the Knowledge Graph
make rag                  # build the RAG index (downloads the embedding model once, ~70 MB)
```

`data/trials/studies.json` is committed, so `make seed` rebuilds the CTMS without the network.

### Run it

| What | Command |
|---|---|
| MCP action server (needed for actions) | `make mcp` → http://localhost:8001/mcp |
| Agent for Agent Chat UI | `make agent` → open https://agentchat.vercel.app, URL `http://localhost:2024`, graph id `copilot` |
| Terminal chat | `make chat` |
| Copilot as an MCP server for VS Code | `make copilot-mcp` → http://localhost:8002/mcp |
| Everything in Docker (Neo4j, both MCP servers, agent) | `make up-all` |
| Ask the knowledge subgraph only | `make ask Q="Who is the backup CRA of site 0006?"` |
| Live smoke test of the subgraph | `make smoke` |
| Retrieval eval | `make eval-rag` → `evals/reports/rag_retrieval.md` |
| End-to-end eval (about 100 API calls) | `make eval` → `evals/results/copilot_eval.md` |
| Neo4j integration tests (wipes the graph) | `make test-kg` |

Inspect the action server with the [MCP Inspector](https://github.com/modelcontextprotocol/inspector):
`npx @modelcontextprotocol/inspector`, transport "Streamable HTTP", URL `http://localhost:8001/mcp`.

Tracing: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to see every run
(and every eval case, tagged) in LangSmith.

### VS Code (GitHub Copilot agent mode)

With `make mcp` and `make copilot-mcp` running, open this folder in VS Code. `.mcp.json` (and
`.vscode/mcp.json` for older versions) registers `trial-ops-copilot`. Start it from the MCP
servers view and ask in Copilot Chat, agent mode, e.g. "Ask the trial copilot which phase 3 asthma
studies are running in Argentina and who monitors each site".

- `ask_trial_copilot(question, conversation_id?)` runs the full agent. It never writes: a
  requested action comes back as `needs_approval` with the pending call.
- `review_pending_action(conversation_id, approve | edit | reject)` resumes it. It is a write
  tool, so VS Code also asks you to confirm.

## Demo script

One conversation in Agent Chat UI:

1. "Which phase 3 asthma studies are running in Argentina, and who monitors each site?"
   → Knowledge Graph (`find_studies`, `study_sites`): sites with their primary CRA.
2. "How often should those sites be visited according to our SOP and ICH E6?"
   → RAG, one search per source: SOP-MON-001 §3 (every 6–8 weeks) and ICH E6(R3) §3.11.4.
3. "Site 0006 had no visit in 10 weeks. Is that a problem, and who is the backup CRA in that
   country?" → KG + RAG: overdue under SOP-MON-001, below the 12-week escalation threshold, and
   the backup is Ana Ruiz.
4. "Schedule a monitoring visit at site 0006 next Tuesday with Ana Ruiz."
   → MCP `schedule_monitoring_visit`; the run pauses, approve it, the visit is written and any
   SOP warning comes back (e.g. less than 5 business days of notice). Ask about site 0006 again
   to see the new visit in the graph.
5. "Log a protocol deviation: patient visit out of window at site 0006."
   → MCP `log_protocol_deviation`; change the severity in the approval card to show "edit".
6. "Lucía Ferreyra goes on leave: reassign all her primary sites to Martín Sosa."
   → MCP `reassign_cra`, the tool added to the MCP server only (Stage 7). Reject it once to show
   that nothing is written, then ask again and approve.

Then ask question 1 from VS Code through the copilot MCP server.

## Limitations

- **Demo data.** The CTMS is a seeded SQLite file and the SOPs are synthetic. Visit dates are
  generated relative to the day of `make seed`, so overdue counts drift as days pass (run
  `make seed && make kg` before a demo).
- **Not production hardened.** No authentication on either MCP server (they bind to localhost),
  `langgraph dev` is a development server, and the copilot MCP server keeps conversations in
  memory (lost on restart, one process).
- **One LLM provider wired.** Claude (Sonnet 5.5 by default) through `langchain-anthropic`;
  `LLM_PROVIDER=openai` is a placeholder.
- **Fixed KG questions.** Anything outside the 6 parametrized queries cannot be answered from
  the graph; that is the price of not letting the LLM write Cypher. Adding a query is one entry
  in `kg/queries.py`.
- **Small eval.** 27 hand-labeled cases with string checks: good for regressions and routing,
  not a statistically strong accuracy estimate. Results vary a little between runs.
- **English only** for documents, prompts and evals.

## Layout

```
src/trial_ops_copilot/
  agent/        main agent: tool-calling loop + human approval; evaluate.py = end-to-end eval
  knowledge/    query_knowledge subgraph: plan -> KG + RAG in parallel -> cited answer
  kg/           graph model, Neo4j loader, parametrized query library
  rag/          loaders, chunking, embeddings, retrieval, retrieval eval
  mcp_actions/  MCP action server, the only writer: actions.py (SOP rules) + server.py
  copilot_mcp/  the whole copilot as an MCP server for VS Code / Copilot
  ctms/         simulated CTMS on SQLite
  data/         ClinicalTrials.gov + ICH E6 downloaders
  config.py     settings from .env;  llm.py: chat model factory
data/trials/     public study snapshot (committed)
data/docs/sops/  synthetic SOPs
evals/           datasets, reports (retrieval) and results (end to end)
tests/           unit tests + opt-in Neo4j and live tests
docs/            ROADMAP.md, decisions.md
```
