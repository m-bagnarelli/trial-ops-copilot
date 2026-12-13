"""Terminal chat with the copilot (same agent as the web UI), human approval included.

make chat        # needs ANTHROPIC_API_KEY, Neo4j + KG, the RAG index and `make mcp`
"""

from __future__ import annotations

import asyncio
import json
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from trial_ops_copilot.agent.app import load_action_tools
from trial_ops_copilot.agent.graph import _as_text, build_agent
from trial_ops_copilot.config import get_settings
from trial_ops_copilot.knowledge.service import query_knowledge
from trial_ops_copilot.llm import get_chat_model


def ask_human(request: dict) -> dict:
    decisions = []
    for action in request["action_requests"]:
        print(f"\n⚠️  The agent wants to run {action['name']}:")
        print(json.dumps(action["args"], indent=2, ensure_ascii=False))
        choice = input("   [a]pprove / [e]dit / [r]eject? ").strip().lower()[:1]
        if choice == "e":
            raw = input("   New arguments as JSON: ")
            decisions.append(
                {"type": "edit", "edited_action": {"name": action["name"], "args": json.loads(raw)}}
            )
        elif choice == "r":
            decisions.append({"type": "reject", "message": input("   Reason: ") or None})
        else:
            decisions.append({"type": "approve"})
    return {"decisions": decisions}


async def main() -> None:
    s = get_settings()
    actions = await load_action_tools(s.mcp_actions_url)
    graph = build_agent(
        get_chat_model(s, max_tokens=4096),
        [query_knowledge],
        actions,
        require_approval=s.require_action_approval,
        checkpointer=InMemorySaver(),  # conversation memory for this session
    )
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print(f"Trial Ops Copilot. Action tools: {[t.name for t in actions] or 'none'}. Ctrl+C exits.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not text:
            continue
        payload: object = {"messages": [{"role": "user", "content": text}]}
        while True:
            pending = None
            async for update in graph.astream(payload, config, stream_mode="updates"):
                for node, delta in update.items():
                    if node == "__interrupt__":
                        pending = delta[0].value
                    elif node == "tools":
                        for m in delta["messages"]:
                            print(f"   · {m.name}: {m.status}")
            if pending is None:
                break
            payload = Command(resume=ask_human(pending))
        print(f"\ncopilot> {_as_text(graph.get_state(config).values['messages'][-1])}")


if __name__ == "__main__":
    asyncio.run(main())
