"""`query_knowledge`: the informational subgraph (LangGraph, classes 9 to 11).

    START -> plan --(Send, in parallel)--> run_kg ......-> plan -> ... -> synthesize -> END
                                       \\-> search_docs -/

1. plan: the LLM returns typed calls (plan.py). No keyword or if/else routing: which sources
   to use, and how many calls, is the model's decision.
2. run_kg / search_docs: one task per call, all in parallel (LangGraph `Send`, map-reduce).
   Their results are appended to `evidence` by a reducer (operator.add).
3. Back to plan with the evidence: it may ask for follow-up calls (e.g. the sites of the
   studies it just found) or return an empty plan. Capped at `max_rounds`.
4. synthesize: the LLM answers from the numbered evidence only, citing [n].

The LLM steps (planner, synthesizer) and the data access (kg_runner, retriever) are injected,
so tests run the real graph with fakes and no API key, Neo4j or embedding model.
"""

from __future__ import annotations

import json
import operator
import re
from collections.abc import Callable
from datetime import date
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import ValidationError

from trial_ops_copilot.knowledge.plan import Plan, Planner
from trial_ops_copilot.knowledge.synthesize import Synthesizer
from trial_ops_copilot.rag.retriever import Retriever

KGRunner = Callable[[str, dict[str, Any]], list[dict[str, Any]]]

MAX_ROUNDS = 3
DOCS_PER_SEARCH = 4
MAX_KG_ROWS = 40


class Evidence(TypedDict):
    key: str  # identifies the call, to avoid running it twice
    kind: str  # "kg" | "doc"
    label: str  # shown to the LLM and in the sources list
    content: str


class KnowledgeState(TypedDict, total=False):
    question: str
    today: str  # ISO date
    round: int
    pending: list[dict[str, Any]]  # calls planned in the current round
    evidence: Annotated[list[Evidence], operator.add]
    answer: str
    sources: list[str]


def _kg_key(name: str, params: dict[str, Any]) -> str:
    return f"kg:{name}:{json.dumps(params, sort_keys=True, default=str)}"


def _doc_key(query: str, source: str | None) -> str:
    return f"doc:{source or 'all'}:{query.strip().lower()}"


def plan_to_calls(plan: Plan) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for c in plan.kg_calls:
        params = c.params.model_dump(exclude_none=True)
        calls.append(
            {"kind": "kg", "name": c.query, "params": params, "key": _kg_key(c.query, params)}
        )
    for s in plan.doc_searches:
        calls.append(
            {
                "kind": "doc",
                "query": s.query,
                "source": s.source,
                "key": _doc_key(s.query, s.source),
            }
        )
    return calls


def _call_label(call: dict[str, Any]) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in call["params"].items())
    return f"Knowledge Graph: {call['name']}({args})"


def summarize_evidence(evidence: list[Evidence], max_chars: int = 1500) -> str:
    """What the planner sees on a follow-up round."""
    lines = []
    for e in evidence:
        body = e["content"] if len(e["content"]) <= max_chars else e["content"][:max_chars] + "…"
        lines.append(f"- {e['label']}\n  {body}")
    return "\n".join(lines)


def number_evidence(evidence: list[Evidence]) -> str:
    return "\n\n".join(f"[{n}] {e['label']}\n{e['content']}" for n, e in enumerate(evidence, 1))


def cited_numbers(answer: str) -> list[int]:
    nums: list[int] = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        for n in group.split(","):
            if int(n) not in nums:
                nums.append(int(n))
    return nums


def build_knowledge_graph(
    planner: Planner,
    synthesizer: Synthesizer,
    kg_runner: KGRunner,
    retriever: Retriever,
    max_rounds: int = MAX_ROUNDS,
    docs_per_search: int = DOCS_PER_SEARCH,
):
    def today_of(state: KnowledgeState) -> date:
        return date.fromisoformat(state["today"]) if state.get("today") else date.today()

    def plan(state: KnowledgeState) -> dict[str, Any]:
        rnd = state.get("round", 0)
        if rnd >= max_rounds:
            return {"pending": []}
        evidence = state.get("evidence", [])
        result = planner(state["question"], summarize_evidence(evidence), today_of(state))
        done = {e["key"] for e in evidence}
        calls, seen = [], set()
        for call in plan_to_calls(result):
            if call["key"] not in done and call["key"] not in seen:
                seen.add(call["key"])
                calls.append(call)
        return {"pending": calls, "round": rnd + 1}

    def route(state: KnowledgeState) -> list[Send] | str:
        pending = state.get("pending", [])
        if not pending:
            return "synthesize"
        return [
            Send("run_kg" if c["kind"] == "kg" else "search_docs", {"call": c}) for c in pending
        ]

    def run_kg(payload: dict[str, Any]) -> dict[str, Any]:
        call = payload["call"]
        try:
            rows = kg_runner(call["name"], call["params"])
            shown = rows[:MAX_KG_ROWS]
            content = json.dumps(shown, default=str, ensure_ascii=False)
            if not rows:
                content = "No rows."
            elif len(rows) > len(shown):
                content += f"\n({len(rows) - len(shown)} more rows not shown)"
        except (ValidationError, ValueError, KeyError) as exc:  # bad call: report it as evidence
            content = f"ERROR: {exc}"
        ev: Evidence = {
            "key": call["key"],
            "kind": "kg",
            "label": _call_label(call),
            "content": content,
        }
        return {"evidence": [ev]}

    def search_docs(payload: dict[str, Any]) -> dict[str, Any]:
        call = payload["call"]
        hits = retriever.search(call["query"], k=docs_per_search, source=call["source"])
        evidence: list[Evidence] = [
            {
                "key": call["key"] if i == 0 else f"{call['key']}#{i}",
                "kind": "doc",
                "label": h.citation,
                "content": h.chunk.text,
            }
            for i, h in enumerate(hits)
        ]
        if not evidence:
            evidence = [
                {
                    "key": call["key"],
                    "kind": "doc",
                    "label": f"Search: {call['query']}",
                    "content": "No matching passages.",
                }
            ]
        return {"evidence": evidence}

    def synthesize(state: KnowledgeState) -> dict[str, Any]:
        evidence = _dedupe_docs(state.get("evidence", []))
        if not evidence:
            return {
                "answer": "I could not find information in the knowledge base to answer this.",
                "sources": [],
            }
        answer = synthesizer(state["question"], number_evidence(evidence), today_of(state))
        cited = [n for n in cited_numbers(answer) if 1 <= n <= len(evidence)]
        sources = [f"[{n}] {evidence[n - 1]['label']}" for n in sorted(cited)]
        return {"answer": answer, "sources": sources}

    g = StateGraph(KnowledgeState)
    g.add_node("plan", plan)
    g.add_node("run_kg", run_kg)
    g.add_node("search_docs", search_docs)
    g.add_node("synthesize", synthesize)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route, ["run_kg", "search_docs", "synthesize"])
    g.add_edge("run_kg", "plan")
    g.add_edge("search_docs", "plan")
    g.add_edge("synthesize", END)
    return g.compile(name="query_knowledge")


def _dedupe_docs(evidence: list[Evidence]) -> list[Evidence]:
    """Two searches can return the same passage: keep its first occurrence only."""
    out, seen = [], set()
    for e in evidence:
        sig = (e["label"], e["content"]) if e["kind"] == "doc" else (e["key"],)
        if sig not in seen:
            seen.add(sig)
            out.append(e)
    return out


def format_answer(result: dict[str, Any]) -> str:
    """Answer + its sources, as returned to the agent by the `query_knowledge` tool."""
    text = result["answer"]
    if result.get("sources"):
        text += "\n\nSources:\n" + "\n".join(result["sources"])
    return text
