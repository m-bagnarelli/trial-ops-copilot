"""The agent loop with a scripted chat model: routing, human approval, and graph structure."""

from datetime import date
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import tools_condition
from langgraph.types import Command

from trial_ops_copilot.agent.graph import build_agent


class ScriptedModel(BaseChatModel):
    """Returns the next scripted AIMessage on each call; records what it was sent."""

    script: list[AIMessage]
    seen: list[list[Any]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def call(name: str, args: dict, id_: str = "c1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id_}])


CALLS: list[tuple[str, dict]] = []


@tool
def query_knowledge(question: str) -> str:
    """Answer a question from the knowledge base."""
    CALLS.append(("query_knowledge", {"question": question}))
    return "Ana Ruiz is the backup CRA [1].\n\nSources:\n[1] Knowledge Graph: site_details"


@tool
def schedule_monitoring_visit(site_code: str, cra: str, visit_date: str) -> str:
    """Schedule a monitoring visit (stands in for the MCP tool)."""
    CALLS.append(("schedule_monitoring_visit", {"site_code": site_code, "cra": cra}))
    return '{"visit_id": 1, "status": "scheduled", "warnings": []}'


@tool
def failing_action(site_code: str) -> str:
    """An action that breaks a rule."""
    raise ValueError("SOP-MON-001 §5.2: the CRA must be based in the site's country")


@pytest.fixture(autouse=True)
def _reset():
    CALLS.clear()


def make(script, **kw):
    model = ScriptedModel(script=script, seen=[])
    graph = build_agent(
        model,
        [query_knowledge],
        [schedule_monitoring_visit, failing_action],
        today=date(2026, 12, 14),
        checkpointer=InMemorySaver(),
        **kw,
    )
    return graph, model


CFG = {"configurable": {"thread_id": "t1"}}
USER = {"messages": [{"role": "user", "content": "hi"}]}
VISIT = {"site_code": "0006", "cra": "Ana Ruiz", "visit_date": "2026-12-22"}


@pytest.mark.anyio
async def test_question_goes_to_query_knowledge_without_approval():
    graph, model = make(
        [call("query_knowledge", {"question": "Backup of 0006?"}), AIMessage("Ana Ruiz [1].")]
    )
    out = await graph.ainvoke(USER, CFG)
    assert CALLS == [("query_knowledge", {"question": "Backup of 0006?"})]
    assert out["messages"][-1].content == "Ana Ruiz [1]."
    assert "Today is 2026-12-14 (Monday)" in model.seen[0][0].content


@pytest.mark.anyio
async def test_action_pauses_for_approval_then_runs():
    graph, _ = make([call("schedule_monitoring_visit", VISIT), AIMessage("Scheduled.")])
    await graph.ainvoke(USER, CFG)
    state = await graph.aget_state(CFG)
    request = state.interrupts[0].value
    assert request["action_requests"][0] == {
        **request["action_requests"][0],
        "name": "schedule_monitoring_visit",
        "args": VISIT,
    }
    assert request["review_configs"][0]["allowed_decisions"] == ["approve", "edit", "reject"]
    assert CALLS == []  # nothing written before the human decides

    out = await graph.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), CFG)
    assert CALLS == [("schedule_monitoring_visit", {"site_code": "0006", "cra": "Ana Ruiz"})]
    assert out["messages"][-1].content == "Scheduled."


@pytest.mark.anyio
async def test_rejected_action_is_not_run_and_the_llm_is_told():
    graph, model = make([call("schedule_monitoring_visit", VISIT), AIMessage("OK, not done.")])
    await graph.ainvoke(USER, CFG)
    reject = {"decisions": [{"type": "reject", "message": "wrong date"}]}
    await graph.ainvoke(Command(resume=reject), CFG)
    assert CALLS == []
    tool_msg = model.seen[-1][-1]
    assert isinstance(tool_msg, ToolMessage) and "rejected" in tool_msg.content
    assert "wrong date" in tool_msg.content


@pytest.mark.anyio
async def test_edited_action_runs_with_the_new_arguments():
    graph, _ = make([call("schedule_monitoring_visit", VISIT), AIMessage("Done.")])
    await graph.ainvoke(USER, CFG)
    edited = {**VISIT, "cra": "Martín Sosa"}
    decision = {
        "type": "edit",
        "edited_action": {"name": "schedule_monitoring_visit", "args": edited},
    }
    await graph.ainvoke(Command(resume={"decisions": [decision]}), CFG)
    assert CALLS == [("schedule_monitoring_visit", {"site_code": "0006", "cra": "Martín Sosa"})]


@pytest.mark.anyio
async def test_tool_errors_go_back_to_the_llm():
    graph, model = make(
        [call("failing_action", {"site_code": "0006"}), AIMessage("Can't.")], require_approval=False
    )
    await graph.ainvoke(USER, CFG)
    tool_msg = model.seen[-1][-1]
    assert tool_msg.status == "error" and "SOP-MON-001" in tool_msg.content


@pytest.mark.anyio
async def test_mixed_turn_only_actions_need_approval():
    both = AIMessage(
        "",
        tool_calls=[
            {"name": "query_knowledge", "args": {"question": "q"}, "id": "a"},
            {"name": "schedule_monitoring_visit", "args": VISIT, "id": "b"},
        ],
    )
    graph, _ = make([both, AIMessage("ok")])
    await graph.ainvoke(USER, CFG)
    request = (await graph.aget_state(CFG)).interrupts[0].value
    assert [a["name"] for a in request["action_requests"]] == ["schedule_monitoring_visit"]


@pytest.mark.anyio
async def test_a_new_action_tool_is_used_and_gated_with_no_agent_change():
    """Stage 7: any tool handed over as an action tool gets the same approval step."""

    @tool
    def reassign_cra(from_cra: str, to_cra: str) -> str:
        """Hand over a CRA's sites to another CRA."""
        CALLS.append(("reassign_cra", {"from_cra": from_cra, "to_cra": to_cra}))
        return '{"reassigned_sites": ["0006"]}'

    model = ScriptedModel(
        script=[call("reassign_cra", {"from_cra": "Lucía", "to_cra": "Ana"}), AIMessage("Done.")],
        seen=[],
    )
    graph = build_agent(model, [query_knowledge], [reassign_cra], checkpointer=InMemorySaver())
    await graph.ainvoke(USER, CFG)
    assert (await graph.aget_state(CFG)).interrupts[0].value["action_requests"][0]["name"] == (
        "reassign_cra"
    )
    await graph.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), CFG)
    assert CALLS == [("reassign_cra", {"from_cra": "Lucía", "to_cra": "Ana"})]


def test_routing_is_structural_only():
    """No keyword routing: the only branch is tools_condition (did the LLM ask for tools?)."""
    graph, _ = make([])
    branches = graph.builder.branches
    assert list(branches) == ["agent"]
    (branch,) = branches["agent"].values()
    assert branch.path.func is tools_condition


@pytest.fixture
def anyio_backend():
    return "asyncio"
