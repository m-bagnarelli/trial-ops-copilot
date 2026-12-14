"""Stage 8: the copilot as an MCP server, driven by an MCP client with a scripted agent."""

from datetime import date

import pytest
from langchain_core.messages import AIMessage
from mcp import Client
from test_agent import (
    CALLS,
    VISIT,
    ScriptedModel,
    call,
    query_knowledge,
    schedule_monitoring_visit,
)

from trial_ops_copilot.agent.graph import build_agent
from trial_ops_copilot.copilot_mcp.server import build_server


@pytest.fixture(autouse=True)
def _reset():
    CALLS.clear()


def server_with(script: list[AIMessage]):
    model = ScriptedModel(script=script, seen=[])

    async def factory(checkpointer):
        return build_agent(
            model,
            [query_knowledge],
            [schedule_monitoring_visit],
            today=date(2026, 12, 14),
            checkpointer=checkpointer,
        )

    return build_server(factory), model


@pytest.mark.anyio
async def test_lists_two_tools_and_only_the_review_tool_writes():
    server, _ = server_with([])
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"ask_trial_copilot", "review_pending_action"}
    assert tools["ask_trial_copilot"].annotations.read_only_hint is True
    assert tools["review_pending_action"].annotations.read_only_hint is False
    assert tools["ask_trial_copilot"].input_schema["required"] == ["question"]


@pytest.mark.anyio
async def test_question_is_answered_with_citations():
    server, _ = server_with(
        [call("query_knowledge", {"question": "Backup of 0006?"}), AIMessage("Ana Ruiz [1].")]
    )
    async with Client(server) as client:
        res = await client.call_tool("ask_trial_copilot", {"question": "Backup CRA of 0006?"})
    out = res.structured_content
    assert out["status"] == "answered"
    assert out["answer"] == "Ana Ruiz [1]."
    assert out["conversation_id"]
    assert CALLS == [("query_knowledge", {"question": "Backup of 0006?"})]


@pytest.mark.anyio
async def test_follow_up_keeps_the_conversation():
    server, model = server_with([AIMessage("First."), AIMessage("Second.")])
    async with Client(server) as client:
        first = await client.call_tool("ask_trial_copilot", {"question": "one"})
        cid = first.structured_content["conversation_id"]
        await client.call_tool("ask_trial_copilot", {"question": "two", "conversation_id": cid})
    contents = [m.content for m in model.seen[1]]
    assert contents[1:] == ["one", "First.", "two"]  # [0] is the system prompt


@pytest.mark.anyio
async def test_action_is_not_run_until_approved():
    server, _ = server_with(
        [call("schedule_monitoring_visit", VISIT), AIMessage("Visit 1 scheduled.")]
    )
    async with Client(server) as client:
        res = await client.call_tool("ask_trial_copilot", {"question": "Schedule it"})
        out = res.structured_content
        assert out["status"] == "needs_approval"
        assert out["pending_actions"] == [{"name": "schedule_monitoring_visit", "args": VISIT}]
        assert "Nothing has been written yet" in out["answer"]
        assert CALLS == []

        # a new question in the same conversation is refused while the action waits
        blocked = await client.call_tool(
            "ask_trial_copilot", {"question": "x", "conversation_id": out["conversation_id"]}
        )
        assert blocked.is_error

        done = await client.call_tool(
            "review_pending_action",
            {"conversation_id": out["conversation_id"], "decision": "approve"},
        )
    assert done.structured_content["status"] == "answered"
    assert done.structured_content["answer"] == "Visit 1 scheduled."
    assert CALLS == [("schedule_monitoring_visit", {"site_code": "0006", "cra": "Ana Ruiz"})]


@pytest.mark.anyio
async def test_rejected_and_edited_actions():
    server, model = server_with(
        [
            call("schedule_monitoring_visit", VISIT),
            AIMessage("OK, not scheduled."),
            call("schedule_monitoring_visit", VISIT, id_="c2"),
            AIMessage("Scheduled with Pablo."),
        ]
    )
    async with Client(server) as client:
        out = (await client.call_tool("ask_trial_copilot", {"question": "a"})).structured_content
        cid = out["conversation_id"]
        rej = await client.call_tool(
            "review_pending_action",
            {"conversation_id": cid, "decision": "reject", "reason": "wrong week"},
        )
        assert rej.structured_content["answer"] == "OK, not scheduled."
        assert CALLS == []
        assert "wrong week" in model.seen[1][-1].content

        await client.call_tool("ask_trial_copilot", {"question": "b", "conversation_id": cid})
        edited = {**VISIT, "cra": "Pablo Díaz"}
        await client.call_tool(
            "review_pending_action",
            {"conversation_id": cid, "decision": "edit", "edited_args": edited},
        )
    assert CALLS == [("schedule_monitoring_visit", {"site_code": "0006", "cra": "Pablo Díaz"})]


@pytest.mark.anyio
async def test_review_without_pending_action_is_an_error():
    server, _ = server_with([])
    async with Client(server) as client:
        res = await client.call_tool(
            "review_pending_action", {"conversation_id": "nope", "decision": "approve"}
        )
    assert res.is_error
    assert "No action is waiting" in res.content[0].text


@pytest.fixture
def anyio_backend():
    return "asyncio"
