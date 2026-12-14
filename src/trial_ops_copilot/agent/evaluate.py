"""End-to-end evaluation of the copilot agent (Stage 9).

Runs every case of `evals/copilot_cases.jsonl` through the real agent (Claude + Neo4j + RAG +
the MCP action server's tool list) and scores it with deterministic checks, no LLM judge:

- route       the agent called the expected tools and no other (action cases may look things
              up with query_knowledge first; out-of-scope cases must call no action)
- sources     the knowledge answer cites the expected source families (kg = Knowledge Graph,
              docs = SOPs / ICH E6), read from its "Sources:" list
- kg_queries  those KG queries appear among the cited sources (a list inside = any of them)
- citations   those document citations appear (prefix match, e.g. "SOP-MON-001 §3")
- action      the proposed write action has the right name and arguments
- answer      the final text contains every expected fact (case and accent insensitive)

Plus latency and cost per case, with tokens counted across every LLM call (the agent, and the
planner and synthesizer inside query_knowledge).

Write actions are never executed: approval is forced on, so an action stops at the human
review step and the eval reads the proposed call from the interrupt. The CTMS is not touched.

Tracing: with LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env, every case is also a trace
in LangSmith (project LANGSMITH_PROJECT), tagged with its id and category.

Run:  make eval   (needs `make up`, `make kg`, `make rag`, `make mcp` and ANTHROPIC_API_KEY)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
import unicodedata
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

CASES = Path("evals/copilot_cases.jsonl")
RESULTS = Path("evals/results")
KNOWLEDGE_TOOL = "query_knowledge"

# USD per million tokens: input, output, cache read, cache write (Anthropic list prices).
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


# ── checks ─────────────────────────────────────────────────────────────────────────────────


def norm(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()


def _alternatives(item: Any) -> list[Any]:
    return item if isinstance(item, list) else [item]


def contains_all(text: str, expected: list[Any]) -> bool:
    """Every item must appear in `text`; an item that is a list means any one of them."""
    t = norm(text)
    return all(any(norm(alt) in t for alt in _alternatives(item)) for item in expected)


def source_families(sources: list[str]) -> set[str]:
    fams = set()
    for s in sources:
        fams.add("kg" if "Knowledge Graph:" in s else "docs")
    return fams


def args_match(actual: dict[str, Any], expected: dict[str, Any], today: date) -> bool:
    """Each expected argument must match (any of a list); None accepts a missing argument."""
    for key, want in expected.items():
        alts = [today.isoformat() if a == "@today" else a for a in _alternatives(want)]
        got = actual.get(key)
        if got is None:
            if None not in alts:
                return False
            continue
        if not any(a is not None and norm(got) == norm(a) for a in alts):
            return False
    return True


def score(case: dict[str, Any], run: dict[str, Any], today: date) -> dict[str, bool | None]:
    exp = case["expect"]
    called = set(run["tools"])
    required = set(exp.get("tools", []))
    allowed = required | set(exp.get("allow", []))
    if case["category"] == "action":
        allowed.add(KNOWLEDGE_TOOL)  # looking something up before acting is fine
    checks: dict[str, bool | None] = {"route": required <= called and called <= allowed}

    sources = run["sources"]
    checks["sources"] = (
        set(exp["sources"]) <= source_families(sources) if "sources" in exp else None
    )
    if "kg_queries" in exp:
        kg = " ".join(s for s in sources if "Knowledge Graph:" in s)
        checks["kg_queries"] = all(
            any(f"{name}(" in kg for name in _alternatives(q)) for q in exp["kg_queries"]
        )
    else:
        checks["kg_queries"] = None
    if "citations" in exp:
        checks["citations"] = all(
            any(norm(c) in norm(" ".join(sources)) for c in _alternatives(item))
            for item in exp["citations"]
        )
    else:
        checks["citations"] = None
    if "action" in exp:
        a = run["action"]
        want = exp["action"]
        checks["action"] = bool(
            a and a["name"] == want["name"] and args_match(a["args"], want["args"], today)
        )
    else:
        checks["action"] = None if case["category"] != "out_of_scope" else run["action"] is None
    checks["answer"] = contains_all(run["answer"], exp["answer"]) if "answer" in exp else None
    return checks


# ── running a case ─────────────────────────────────────────────────────────────────────────


def _history(case: dict[str, Any]) -> list[Any]:
    out: list[Any] = []
    for role, text in case.get("history", []):
        out.append(HumanMessage(text) if role == "user" else AIMessage(text))
    return out


def _sources_of(text: str) -> list[str]:
    _, _, tail = text.partition("\nSources:\n")
    return [line.strip() for line in tail.splitlines() if re.match(r"\s*\[\d+\]", line)]


def cost_usd(usage: dict[str, dict[str, Any]]) -> float:
    total = 0.0
    for model, u in usage.items():
        prices = next((p for name, p in PRICES.items() if model.startswith(name)), None)
        if prices is None:
            continue
        p_in, p_out, p_read, p_write = prices
        details = u.get("input_token_details") or {}
        read = details.get("cache_read", 0) or 0
        write = details.get("cache_creation", 0) or 0
        fresh = u.get("input_tokens", 0) - read - write
        total += fresh * p_in + read * p_read + write * p_write + u.get("output_tokens", 0) * p_out
    return total / 1_000_000


async def run_case(graph: Any, case: dict[str, Any]) -> dict[str, Any]:
    history = _history(case)
    config = {
        "configurable": {"thread_id": f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"},
        "run_name": f"eval:{case['id']}",
        "tags": ["eval", case["category"]],
        "metadata": {"case_id": case["id"], "category": case["category"]},
    }
    start = time.perf_counter()
    error = None
    with get_usage_metadata_callback() as cb:
        try:
            await graph.ainvoke({"messages": [*history, HumanMessage(case["question"])]}, config)
        except Exception as exc:  # one broken case must not stop the run
            error = f"{type(exc).__name__}: {exc}"
    latency = time.perf_counter() - start
    usage = {k: dict(v) for k, v in cb.usage_metadata.items()}

    state = await graph.aget_state(config)
    new = state.values.get("messages", [])[len(history) + 1 :]
    tools = [c["name"] for m in new if isinstance(m, AIMessage) for c in m.tool_calls]
    knowledge = [m for m in new if isinstance(m, ToolMessage) and m.name == KNOWLEDGE_TOOL]
    sources = [s for m in knowledge for s in _sources_of(str(m.content))]

    action = None
    if state.interrupts:
        req = state.interrupts[0].value["action_requests"][0]
        action = {"name": req["name"], "args": req["args"]}
    final = next((m for m in reversed(new) if isinstance(m, AIMessage)), None)
    answer = "" if state.interrupts or final is None else final.text
    return {
        "tools": tools,
        "sources": sources,
        "action": action,
        "answer": answer,
        "latency_s": round(latency, 2),
        "usage": usage,
        "cost_usd": round(cost_usd(usage), 5),
        "error": error,
    }


async def evaluate(
    graph: Any, cases: list[dict[str, Any]], today: date, concurrency: int = 4
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)

    async def one(case: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            run = await run_case(graph, case)
        checks = score(case, run, today)
        passed = run["error"] is None and all(v for v in checks.values() if v is not None)
        status = "PASS" if passed else "FAIL"
        print(f"{status} {case['id']:<28} {run['latency_s']:>6.1f}s  ${run['cost_usd']:.4f}")
        head = {"id": case["id"], "category": case["category"], "passed": passed}
        return head | {"checks": checks} | run

    return list(await asyncio.gather(*(one(c) for c in cases)))


# ── report ─────────────────────────────────────────────────────────────────────────────────


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(name: str, rows: list[dict[str, Any]] | None = None) -> float | None:
        vals = [r["checks"][name] for r in (rows or results) if r["checks"][name] is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    latencies = sorted(r["latency_s"] for r in results)
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in results}):
        rows = [r for r in results if r["category"] == cat]
        by_cat[cat] = {
            "cases": len(rows),
            "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 3),
            "route": rate("route", rows),
            "answer": rate("answer", rows),
            "action": rate("action", rows),
            "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 1),
            "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in rows), 4),
        }
    return {
        "cases": len(results),
        "pass_rate": round(sum(r["passed"] for r in results) / len(results), 3),
        "route_accuracy": rate("route"),
        "source_accuracy": rate("sources"),
        "kg_query_accuracy": rate("kg_queries"),
        "citation_accuracy": rate("citations"),
        "action_correctness": rate("action"),
        "answer_accuracy": rate("answer"),
        "latency_p50_s": round(statistics.median(latencies), 1),
        "latency_p95_s": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 1),
        "total_cost_usd": round(sum(r["cost_usd"] for r in results), 4),
        "errors": sum(r["error"] is not None for r in results),
        "by_category": by_cat,
    }


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v:.0%}"


def to_markdown(summary: dict[str, Any], results: list[dict[str, Any]], meta: dict) -> str:
    s = summary
    lines = [
        "# Copilot end-to-end eval",
        "",
        f"Run {meta['run_at']} · model `{meta['model']}` · agent date {meta['today']} · "
        f"{s['cases']} cases · generated by `make eval`",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Cases passed | {_pct(s['pass_rate'])} |",
        f"| Route accuracy (right tools) | {_pct(s['route_accuracy'])} |",
        f"| Source families cited | {_pct(s['source_accuracy'])} |",
        f"| Expected KG queries used | {_pct(s['kg_query_accuracy'])} |",
        f"| Expected document citations | {_pct(s['citation_accuracy'])} |",
        f"| Action correctness | {_pct(s['action_correctness'])} |",
        f"| Answer checks | {_pct(s['answer_accuracy'])} |",
        f"| Latency p50 / p95 | {s['latency_p50_s']} s / {s['latency_p95_s']} s |",
        f"| Total cost | ${s['total_cost_usd']:.3f} |",
        f"| Errors | {s['errors']} |",
        "",
        "## By category",
        "",
        "| Category | Cases | Passed | Route | Answer | Action | Mean latency | Mean cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cat, c in s["by_category"].items():
        lines.append(
            f"| {cat} | {c['cases']} | {_pct(c['pass_rate'])} | {_pct(c['route'])} | "
            f"{_pct(c['answer'])} | {_pct(c['action'])} | {c['mean_latency_s']} s | "
            f"${c['mean_cost_usd']:.4f} |"
        )
    lines += ["", "## Cases", "", "| Case | Result | Tools | Failed checks | Latency |"]
    lines.append("|---|---|---|---|---|")
    for r in results:
        failed = [k for k, v in r["checks"].items() if v is False]
        if r["error"]:
            failed.append("error")
        tools = ", ".join(dict.fromkeys(r["tools"])) or "none"
        lines.append(
            f"| {r['id']} | {'pass' if r['passed'] else 'FAIL'} | {tools} | "
            f"{', '.join(failed) or '–'} | {r['latency_s']} s |"
        )
    return "\n".join(lines) + "\n"


def load_cases(path: Path = CASES) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def _main(args: argparse.Namespace) -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    from trial_ops_copilot.agent.app import load_action_tools
    from trial_ops_copilot.agent.graph import build_agent
    from trial_ops_copilot.config import get_settings
    from trial_ops_copilot.knowledge.service import query_knowledge
    from trial_ops_copilot.llm import get_chat_model

    s = get_settings()
    cases = load_cases(args.cases)
    if args.only:
        cases = [c for c in cases if c["id"] in args.only or c["category"] in args.only]
    actions = await load_action_tools(s.mcp_actions_url)
    if not actions and any(c["category"] == "action" for c in cases):
        raise SystemExit(f"No MCP action tools at {s.mcp_actions_url}: start `make mcp` first")
    graph = build_agent(
        get_chat_model(s, max_tokens=4096),
        [query_knowledge],
        actions,
        require_approval=True,  # always: the eval must never write to the CTMS
        today=args.today,
        checkpointer=InMemorySaver(),
    )
    results = await evaluate(graph, cases, args.today, args.concurrency)
    summary = summarize(results)
    meta = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": s.llm_model,
        "today": args.today.isoformat(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "copilot_eval.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "results": results}, indent=2, default=str)
    )
    md = to_markdown(summary, results, meta)
    (RESULTS / "copilot_eval.md").write_text(md)
    print("\n" + md)


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    load_dotenv()  # exports LANGSMITH_* so LangChain can trace the runs
    ap = argparse.ArgumentParser(description="End-to-end eval of the copilot agent")
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--only", nargs="*", help="case ids or categories to run")
    ap.add_argument("--today", type=date.fromisoformat, default=date.today())
    ap.add_argument("--concurrency", type=int, default=4)
    asyncio.run(_main(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
