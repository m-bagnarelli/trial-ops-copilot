"""The copilot agent: one tool-calling loop over two kinds of tools (classes 9, 11 and 13).

    START -> agent --(the LLM asked for tools?)--> tools -> agent -> ... -> END

- `query_knowledge`: the informational subgraph (Stage 4: KG + RAG with citations).
- Every tool published by the MCP action server, discovered at runtime (Stage 5). The agent
  has no list of action names: a tool added to the MCP server shows up here on the next run.

Routing is the LLM's decision: the only branch in this graph is "did the last AI message ask
for tool calls?" (`tools_condition`), never a check on what the user wrote.

Human in the loop: before running any MCP tool (any tool that writes), the `tools` node calls
`interrupt()` with the pending action(s). The run pauses and is persisted by the checkpointer;
it resumes with the human's decision for each one: approve, edit the arguments, or reject.
The payload follows the Agent Inbox schema, so Agent Chat UI shows approve/edit/reject buttons.
"""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.types import interrupt

SYSTEM_PROMPT = """\
You are Trial Ops Copilot, an assistant for clinical-operations teams (CRAs, CTMs) at a CRO.
Today is {today} ({weekday}).

You have two kinds of tools:
- query_knowledge: answers questions about studies, sites, CRAs, monitoring visits,
  deviations, our SOPs and ICH E6, with sources. Use it for anything you need to know.
  Pass a complete, self-contained question (resolve "that site", "she" from the conversation).
- Action tools (they write to the CTMS): use them only when the user asks you to do something.
  Resolve relative dates ("next Tuesday") to YYYY-MM-DD yourself. If an id or name is
  ambiguous, look it up with query_knowledge first or ask the user.

Rules:
- Never claim an action happened unless the tool returned success. If a tool returns an
  error, explain it in plain words and suggest how to fix it.
- Relay every warning an action returns; they come from our SOPs.
- Keep the citations ([n] and the Sources list) that query_knowledge returns.
- A human may approve, edit or reject each action before it runs; if rejected, do not retry
  it unless the user asks again.
- Stay in scope: clinical-operations work on our studies. For anything else (weather, medical
  advice about a patient, general chat) or an action no tool provides (e.g. deleting records),
  say so briefly and say what you can do instead. Never pretend an action exists.
"""

DECISIONS = ["approve", "edit", "reject"]


def build_agent(
    llm: Any,
    knowledge_tools: list[BaseTool],
    action_tools: list[BaseTool],
    *,
    require_approval: bool = True,
    today: date | None = None,
    checkpointer: Any = None,
):
    tools = {t.name: t for t in [*knowledge_tools, *action_tools]}
    action_names = {t.name for t in action_tools}
    model = llm.bind_tools(list(tools.values()))

    async def agent(state: MessagesState) -> dict[str, Any]:
        d = today or date.today()
        system = SystemMessage(SYSTEM_PROMPT.format(today=d.isoformat(), weekday=d.strftime("%A")))
        response = await model.ainvoke([system, *state["messages"]])
        return {"messages": [response]}

    async def run_tools(state: MessagesState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        calls = list(last.tool_calls)

        # 1. Ask the human about every write action in this turn, all at once.
        decisions: dict[str, dict[str, Any]] = {}
        to_review = [c for c in calls if c["name"] in action_names]
        if require_approval and to_review:
            answer = interrupt(
                {
                    "action_requests": [
                        {
                            "name": c["name"],
                            "args": c["args"],
                            "description": f"Run `{c['name']}` on the CTMS with these arguments?",
                        }
                        for c in to_review
                    ],
                    "review_configs": [
                        {"action_name": c["name"], "allowed_decisions": DECISIONS}
                        for c in to_review
                    ],
                }
            )
            given = (answer or {}).get("decisions", []) if isinstance(answer, dict) else answer
            for i, c in enumerate(to_review):
                decisions[c["id"]] = given[i] if i < len(given) else {"type": "reject"}

        # 2. Run what may run (in parallel); rejected actions become a message to the LLM.
        async def execute(call: dict[str, Any]) -> ToolMessage:
            decision = decisions.get(call["id"], {"type": "approve"})
            args = call["args"]
            if decision.get("type") == "reject":
                why = decision.get("message") or "no reason given"
                return ToolMessage(
                    f"The user rejected this action ({why}). It was NOT executed.",
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                )
            if decision.get("type") == "edit":
                args = decision.get("edited_action", {}).get("args", args)
            tool = tools.get(call["name"])
            if tool is None:
                return ToolMessage(
                    f"Unknown tool {call['name']}", tool_call_id=call["id"], status="error"
                )
            try:
                output = await tool.ainvoke(args)
                status = "success"
            except Exception as exc:  # tool errors go back to the LLM, they don't crash the run
                output, status = f"Error: {exc}", "error"
            content = output if isinstance(output, str) else _as_text(output)
            return ToolMessage(content, tool_call_id=call["id"], name=call["name"], status=status)

        results = await asyncio.gather(*(execute(c) for c in calls))
        return {"messages": list(results)}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", run_tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer, name="trial_ops_copilot")


def _as_text(output: Any) -> str:
    if hasattr(output, "content"):
        output = output.content
    if isinstance(output, list):
        parts = [p.get("text", str(p)) if isinstance(p, dict) else str(p) for p in output]
        return "\n".join(parts)
    return str(output)
