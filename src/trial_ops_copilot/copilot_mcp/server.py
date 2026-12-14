"""The whole copilot published as an MCP server (Stage 8, class 13).

The action server (Stage 5) exposes low-level writes to the CTMS. This second server sits one
level up: it exposes the *agent itself*, so any MCP client (VS Code with GitHub Copilot, Claude
Desktop, the MCP Inspector) can ask the copilot a question in plain English and get the same
cited answer as in Agent Chat UI.

    VS Code / Copilot --MCP--> copilot server --> LangGraph agent --> query_knowledge (KG + RAG)
                                                                  \\-> MCP action server (writes)

Two tools:

- `ask_trial_copilot(question, conversation_id?)`: runs the agent. Read-only from the caller's
  point of view: if the agent decides to run a write action, the run pauses at the agent's
  `interrupt()` and the tool returns the pending action instead of executing it.
- `review_pending_action(conversation_id, decision, ...)`: the human's decision on that pending
  action (approve / edit / reject). It is marked as a write tool, so VS Code also asks the user
  to confirm before calling it: the approval gate of Stage 6 survives the change of client.

A checkpointer keeps each conversation (and its paused run) between calls, keyed by
`conversation_id`, so follow-up questions ("and who is her backup?") keep their context.

Run:  uv run python -m trial_ops_copilot.copilot_mcp      (http://localhost:8002/mcp)
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

GraphFactory = Callable[[Any], Awaitable[Any]]  # checkpointer -> compiled agent graph

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


class PendingAction(BaseModel):
    name: str = Field(description="MCP action tool the copilot wants to run")
    args: dict[str, Any] = Field(description="Arguments it would run with")


class CopilotReply(BaseModel):
    status: Literal["answered", "needs_approval"]
    answer: str = Field(description="The copilot's answer, with [n] citations and sources")
    conversation_id: str = Field(description="Pass it back to continue this conversation")
    pending_actions: list[PendingAction] = Field(
        default_factory=list,
        description="Write actions waiting for review_pending_action (status needs_approval)",
    )


async def _default_factory(checkpointer: Any) -> Any:
    from trial_ops_copilot.agent.app import build_copilot

    return await build_copilot(checkpointer)


def build_server(graph_factory: GraphFactory = _default_factory) -> MCPServer:
    mcp = MCPServer(
        "trial-ops-copilot",
        instructions=(
            "Trial Ops Copilot for clinical operations (studies, sites, CRAs, monitoring visits, "
            "deviations, SOPs, ICH E6). Ask it in plain English with ask_trial_copilot and show "
            "the answer with its citations. If it returns needs_approval, show the pending "
            "action to the user and call review_pending_action only with the user's decision."
        ),
    )
    checkpointer = InMemorySaver()

    async def run(graph: Any, conversation_id: str, payload: Any) -> CopilotReply:
        config = _config(conversation_id)
        try:
            await graph.ainvoke(payload, config)
        except Exception as exc:  # e.g. bad API key, Neo4j down: tell the client why
            raise ToolError(f"The copilot failed: {type(exc).__name__}: {exc}") from exc
        state = await graph.aget_state(config)

        last_ai = next(
            (m for m in reversed(state.values.get("messages", [])) if isinstance(m, AIMessage)),
            None,
        )
        text = last_ai.text.strip() if last_ai else ""
        if state.interrupts:
            requests = state.interrupts[0].value.get("action_requests", [])
            pending = [PendingAction(name=r["name"], args=r["args"]) for r in requests]
            lines = [f"- {p.name}({p.args})" for p in pending]
            note = "The copilot wants to run these actions on the CTMS:\n" + "\n".join(lines)
            note += "\nNothing has been written yet. Approve, edit or reject them."
            return CopilotReply(
                status="needs_approval",
                answer=f"{text}\n\n{note}".strip(),
                conversation_id=conversation_id,
                pending_actions=pending,
            )
        return CopilotReply(status="answered", answer=text, conversation_id=conversation_id)

    @mcp.tool(annotations=READ)
    async def ask_trial_copilot(
        question: Annotated[str, Field(description="The question or request, in plain English")],
        conversation_id: Annotated[
            str | None,
            Field(description="From a previous reply, to continue that conversation"),
        ] = None,
    ) -> CopilotReply:
        """Ask the Trial Ops Copilot about trials, sites, CRAs, visits, deviations, SOPs or ICH
        E6, or ask it to do something (schedule a visit, log a deviation, assign a CRA).
        Answers cite their sources. Write actions are never run here: they come back as
        pending actions for review_pending_action."""
        cid = conversation_id or uuid.uuid4().hex[:12]
        graph = await graph_factory(checkpointer)
        if (await graph.aget_state(_config(cid))).interrupts:
            raise ToolError(
                "This conversation has an action waiting for review: call review_pending_action "
                "first (or start a new conversation)."
            )
        return await run(graph, cid, {"messages": [HumanMessage(question)]})

    @mcp.tool(annotations=WRITE)
    async def review_pending_action(
        conversation_id: Annotated[str, Field(description="The conversation with the action")],
        decision: Annotated[
            Literal["approve", "edit", "reject"],
            Field(description="The human's decision; it applies to every pending action"),
        ],
        edited_args: Annotated[
            dict[str, Any] | None,
            Field(description="For 'edit': the corrected arguments (single pending action)"),
        ] = None,
        reason: Annotated[str | None, Field(description="For 'reject': why")] = None,
    ) -> CopilotReply:
        """Approve, edit or reject the write action(s) the copilot proposed. Call it ONLY with
        the user's explicit decision. Approved actions run on the CTMS through the MCP action
        server, which still enforces every SOP rule."""
        graph = await graph_factory(checkpointer)
        state = await graph.aget_state(_config(conversation_id))
        if not state.interrupts:
            raise ToolError(f"No action is waiting for review in conversation {conversation_id}.")
        requests = state.interrupts[0].value.get("action_requests", [])
        if decision == "edit":
            if edited_args is None or len(requests) != 1:
                raise ToolError("'edit' needs edited_args and exactly one pending action.")
            decisions = [
                {
                    "type": "edit",
                    "edited_action": {"name": requests[0]["name"], "args": edited_args},
                }
            ]
        elif decision == "reject":
            decisions = [{"type": "reject", "message": reason or ""} for _ in requests]
        else:
            decisions = [{"type": "approve"} for _ in requests]
        return await run(graph, conversation_id, Command(resume={"decisions": decisions}))

    return mcp


def _config(conversation_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": conversation_id}}
