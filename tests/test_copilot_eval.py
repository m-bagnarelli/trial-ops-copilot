"""Stage 9: the end-to-end eval harness, run against a scripted agent (no API calls)."""

from datetime import date

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from test_agent import CALLS, ScriptedModel, call, schedule_monitoring_visit

from trial_ops_copilot.agent.evaluate import (
    args_match,
    contains_all,
    cost_usd,
    evaluate,
    load_cases,
    summarize,
    to_markdown,
)
from trial_ops_copilot.agent.graph import build_agent

TODAY = date(2026, 12, 14)
USAGE = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}


def msg(text: str = "", **kw) -> AIMessage:
    """A scripted reply that reports token usage like ChatAnthropic does."""
    return AIMessage(
        text, usage_metadata=USAGE, response_metadata={"model_name": "claude-sonnet-5-5"}, **kw
    )


INNER = ScriptedModel(script=[], seen=[])  # stands in for the planner/synthesizer LLM


@tool
def query_knowledge(question: str) -> str:
    """Answer from the knowledge base (fake, but calls an LLM so nested usage is counted)."""
    INNER.invoke(question)
    return (
        "Ana Ruiz is the backup CRA [1]; visit every 6 to 8 weeks [2].\n\nSources:\n"
        "[1] Knowledge Graph: site_details(site_code='0006')\n"
        "[2] SOP-MON-001 §3 Visit frequency"
    )


@pytest.fixture(autouse=True)
def _reset():
    CALLS.clear()


def test_dataset_is_well_formed():
    cases = load_cases()
    assert len(cases) >= 25
    assert len({c["id"] for c in cases}) == len(cases)
    cats = {c["category"] for c in cases}
    assert cats == {"kg", "rag", "mixed", "action", "out_of_scope"}
    for c in cases:
        assert "tools" in c["expect"], c["id"]
        if c["category"] == "action":
            assert c["expect"]["action"]["name"] in c["expect"]["tools"]


def test_answer_and_argument_matching():
    assert contains_all("La CRA es Lucia Ferreyra.", ["Lucía Ferreyra"])
    assert contains_all("every 8 weeks", [["central", "8 weeks"]])
    assert not contains_all("Ana Ruiz", ["Ana Ruiz", "0006"])
    want = {"cra": ["Ana Ruiz", "CRA-01"], "identified_on": ["@today", None], "notes": [None]}
    assert args_match({"cra": "CRA-01"}, want, TODAY)
    assert args_match({"cra": "ana ruiz", "identified_on": "2026-12-14"}, want, TODAY)
    assert not args_match({"cra": "Ana Ruiz", "identified_on": "2026-12-15"}, want, TODAY)
    assert not args_match({"cra": "Ana Ruiz", "notes": "x"}, want, TODAY)
    assert not args_match({}, {"site_code": "0006"}, TODAY)


def test_cost_uses_list_prices_and_cache_discounts():
    usage = {
        "claude-sonnet-5-5": {
            "input_tokens": 1_000_000,
            "output_tokens": 100_000,
            "input_token_details": {"cache_read": 500_000},
        }
    }
    assert cost_usd(usage) == pytest.approx(0.5 * 2 + 0.5 * 0.10 + 0.1 * 10)
    assert cost_usd({"unknown-model": USAGE}) == 0


@pytest.mark.anyio
async def test_eval_scores_cases_without_running_actions():
    cases = [
        {
            "id": "kg",
            "category": "mixed",
            "question": "Backup of 0006 and visit frequency?",
            "expect": {
                "tools": ["query_knowledge"],
                "sources": ["kg", "docs"],
                "kg_queries": [["site_details", "backup_cras_for_site"]],
                "citations": ["SOP-MON-001 §3"],
                "answer": ["Ana Ruiz", "8 weeks"],
            },
        },
        {
            "id": "act",
            "category": "action",
            "question": "Schedule it",
            "expect": {
                "tools": ["schedule_monitoring_visit"],
                "action": {
                    "name": "schedule_monitoring_visit",
                    "args": {"site_code": "0006", "cra": ["Ana Ruiz", "CRA-01"]},
                },
            },
        },
        {
            "id": "oos",
            "category": "out_of_scope",
            "question": "Weather?",
            "expect": {"tools": []},
        },
        {
            "id": "wrong",
            "category": "kg",
            "question": "Who?",
            "expect": {"tools": ["query_knowledge"], "answer": ["Ana Ruiz"]},
        },
    ]
    visit = {"site_code": "0006", "cra": "Ana Ruiz", "visit_date": "2027-01-12"}
    model = ScriptedModel(
        script=[
            msg(tool_calls=call("query_knowledge", {"question": "q"}).tool_calls),
            msg("Ana Ruiz [1]; every 6 to 8 weeks [2]."),
            msg(tool_calls=call("schedule_monitoring_visit", visit).tool_calls),
            msg("I can only help with clinical operations."),
            msg("I don't know."),  # no tool call and no answer: fails route and answer
        ],
        seen=[],
    )
    INNER.script = [msg("plan")]
    graph = build_agent(
        model,
        [query_knowledge],
        [schedule_monitoring_visit],
        today=TODAY,
        checkpointer=InMemorySaver(),
    )

    results = {r["id"]: r for r in await evaluate(graph, cases, TODAY, concurrency=1)}

    kg = results["kg"]
    assert kg["passed"], kg["checks"]
    assert kg["usage"]["claude-sonnet-5-5"]["input_tokens"] == 3000  # 2 agent + 1 nested call
    assert kg["cost_usd"] == pytest.approx(3 * (1000 * 2 + 100 * 10) / 1e6)

    act = results["act"]
    assert act["passed"], act["checks"]
    assert act["action"] == {"name": "schedule_monitoring_visit", "args": visit}
    assert CALLS == []  # proposed, never executed

    assert results["oos"]["passed"]
    assert results["wrong"]["checks"]["route"] is False
    assert results["wrong"]["checks"]["answer"] is False

    summary = summarize(list(results.values()))
    assert summary["pass_rate"] == 0.75
    assert summary["action_correctness"] == 1.0
    md = to_markdown(summary, list(results.values()), {"run_at": "x", "model": "m", "today": "d"})
    assert "| wrong | FAIL | none | route, answer |" in md


@pytest.fixture
def anyio_backend():
    return "asyncio"
