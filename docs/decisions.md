# Architecture decisions

Short records of the choices that shape the copilot: what we chose, why, and what we gave up.
Each one points to the code and, where there is one, to the measurement behind it.

## 1. Domain and data: public registry + synthetic CTMS

**Decision.** Model a CRO's clinical-operations work on real public study data: GSK-sponsored
respiratory studies from ClinicalTrials.gov (18 studies, 317 sites in Argentina, Spain, Mexico
and Poland), plus a seeded CTMS (fictional CRAs, assignments, visits, deviations) and four
synthetic SOPs. The ICH E6(R3) guideline is the public regulatory document.

**Why.** The challenge forbids confidential client data, but a demo on invented studies would
not convince a pharma audience. Real study and site records make questions realistic; the CTMS
part, which in real life holds personal data, is fictional by construction.

**Trade-offs.** Only study-level and site-level fields are kept (no investigator names or
contacts; a test enforces it). The CTMS is deterministic but dated relative to the seed day.

## 2. Knowledge Graph with a parametrized query library, not text-to-Cypher

**Decision.** Neo4j holds studies, sites, countries, conditions, CRAs and their assignments.
The LLM picks one of 6 named queries (`kg/queries.py`) and fills typed parameters validated by
Pydantic; the Cypher itself is fixed.

**Why.** Generated Cypher is the usual failure point of graph RAG: wrong labels, unbounded
scans, and a write clause would break the "only the MCP server writes" rule. A query library is
safe (read-only by construction), testable, and the planner sees each query's description and
JSON schema, which is enough for the questions a CRA asks.

**Trade-offs.** A question outside the library cannot be answered from the graph. Adding a query
is cheap (one entry) and the planner discovers it automatically.

## 3. RAG: local embeddings, embedded Qdrant, dense retrieval

**Decision.** Chunk by document section (SOP `##` sections; ICH E6 split with its own table of
contents), embed locally with FastEmbed `BAAI/bge-small-en-v1.5`, store in Qdrant's embedded
mode. Dense retrieval is the default; BM25 and RRF hybrid remain available.

**Why.** No embedding API key, no extra server, reproducible. The mode was chosen by measurement,
not by habit: on 15 labeled questions dense got hit@5 1.0 and MRR 0.89, hybrid 0.93 / 0.79,
BM25 0.80 / 0.76 (`evals/reports/rag_retrieval.md`). Our questions are paraphrases of the text,
where keyword matching adds noise.

**Trade-offs.** One result per section and a `source` filter (`sop` / `ich`) were added because
the short SOP sections crowded ICH E6 out of the top 5; the planner now searches each source
separately when a question needs both.

## 4. Knowledge subgraph: plan, fan out, re-plan, cite

**Decision.** `query_knowledge` is a LangGraph subgraph: a planner returns a typed plan
(structured output over a discriminated union of KG calls and document searches), the calls run
in parallel with `Send`, the planner may ask for more evidence (at most 3 rounds), and a
synthesizer answers only from the numbered evidence with `[n]` citations.

**Why.** One question often needs both sources ("is site 0006 overdue per our SOP, and who is
the backup?"). Planning both at once is faster than a ReAct loop that discovers them one by one,
and the citations make every fact checkable. The plan is data, so tests can assert it.

**Trade-offs.** Two LLM calls minimum per question (plan + synthesis). A plan that only repeats
earlier calls ends the loop, which prevents spinning.

## 5. One agent, routing by tool calling only

**Decision.** The top-level agent is a small custom `StateGraph`: `agent → tools → agent`, with
`tools_condition` as the only conditional edge. Its tools are `query_knowledge` and every tool
the MCP action server publishes.

**Why.** The challenge forbids keyword or if/else routing; tool calling makes the LLM the router
and the graph stays structural (a test checks this). We wrote the loop instead of using a
prebuilt agent so the tools node can gate every MCP tool by origin, not by name.

**Trade-offs.** A few more lines than a prebuilt agent, in exchange for a guarantee that a newly
added MCP tool is gated too (Stage 7 proved it).

## 6. Actions only through an MCP server that enforces the SOPs

**Decision.** `mcp_actions/` is the only component that writes to the CTMS. It is built with the
official MCP Python SDK (`MCPServer`) over Streamable HTTP. Each tool validates the SOP rules
(no past date, CRA based in the site's country, no double booking, primary ≠ backup...) and fails
with a clear `ToolError`; softer rules come back as `warnings`. After each write the dynamic part
of the Knowledge Graph is refreshed.

**Why.** Rules in the server hold for every client (the agent, VS Code, the MCP Inspector); a
prompt can be ignored, a server check cannot. The refresh makes the next question see the change.

**Trade-offs.** SQLite and a single process: fine for a demo, not for concurrent users.

## 7. Discover MCP tools at runtime

**Decision.** The agent factory (`agent/app.py:make_graph`) lists the MCP server's tools on every
run with `langchain.mcp.MCPAdapter`.

**Why.** "Add a tool to the MCP server and the agent uses it" without restarting or editing the
agent. `langchain-mcp-adapters` does not support version 2 of the MCP SDK, so we use its successor
in `langchain`.

**Trade-offs.** One extra round trip per run; if the server is down the copilot still answers
questions, without actions.

## 8. Human approval with `interrupt()`, UI by Agent Chat UI

**Decision.** Before any MCP tool runs, the tools node calls `interrupt()` with an Agent Inbox
payload (`action_requests`, `review_configs`); the run resumes with approve, edit (new arguments)
or reject. The UI is the hosted Agent Chat UI on `langgraph dev`.

**Why.** Writes to a clinical system need a human decision, and `interrupt()` persists the paused
run in the checkpointer, so approval can come minutes later. Agent Chat UI renders the payload
natively, which keeps the UI passive: no frontend code of ours.

**Trade-offs.** Approval can be turned off (`REQUIRE_ACTION_APPROVAL=false`) for scripted demos;
the eval always forces it on.

## 9. The copilot itself as an MCP server

**Decision.** `copilot_mcp/` publishes two tools: `ask_trial_copilot` (read-only, runs the whole
agent and returns pending actions instead of running them) and `review_pending_action` (a write
tool that resumes the paused run with the human's decision). Conversations persist per
`conversation_id` in a checkpointer.

**Why.** A single "ask" tool that could write would bypass the human gate inside VS Code. Splitting
read and write keeps the gate, and the write annotation makes VS Code ask for confirmation too.

**Trade-offs.** Conversations live in memory and are lost on restart.

## 10. Evaluation with deterministic checks

**Decision.** Two evals. Retrieval: hit@1, hit@5, recall@5 and MRR per retrieval mode. End to
end (`make eval`): 27 labeled cases scored by code, with no LLM judge: right tools, cited source
families, KG queries used, document citations, action name and arguments, expected facts in the
answer, plus latency and cost from the token usage of every LLM call. Actions are only proposed.

**Why.** Deterministic checks are cheap, repeatable and explainable; expected values come from the
data, not from model output. Forcing approval on lets the eval check actions without writing.

**Trade-offs.** String checks can miss a correct answer phrased differently; the set is small.

## 11. LLM: Claude Sonnet 5.5 through LangChain

**Decision.** `langchain-anthropic` with `claude-sonnet-5-5` for the planner, synthesizer and
agent. Structured output uses `method="json_schema"`; no `temperature` is sent.

**Why.** Good tool use and structured output at a moderate price ($2 / $10 per million tokens).
Sonnet 5.5 rejects `temperature` and forced tool choice, hence the JSON-schema method.

**Trade-offs.** Only one provider is wired; the factory in `llm.py` is the single place to add
another.
