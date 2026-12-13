"""Wiring: Claude + query_knowledge + the MCP action server's tools.

`make_graph` is the factory `langgraph dev` calls for each run (see langgraph.json), so the
MCP tool list is discovered again every time: restart only the MCP server to add a tool.
"""

from __future__ import annotations

import logging

from langchain.mcp import MCPAdapter
from langchain_core.tools import BaseTool

from trial_ops_copilot.agent.graph import build_agent
from trial_ops_copilot.config import get_settings
from trial_ops_copilot.knowledge.service import query_knowledge
from trial_ops_copilot.llm import get_chat_model

log = logging.getLogger(__name__)


async def load_action_tools(url: str | None = None) -> list[BaseTool]:
    """Discover the tools of the MCP action server. They stay callable after discovery."""
    url = url or get_settings().mcp_actions_url
    try:
        async with MCPAdapter(url) as adapter:
            return list(await adapter.list_tools())
    except Exception as exc:  # the copilot still answers questions without the action server
        log.warning("MCP action server not reachable at %s (%s): actions disabled", url, exc)
        return []


async def make_graph():
    s = get_settings()
    return build_agent(
        get_chat_model(s, max_tokens=4096),
        [query_knowledge],
        await load_action_tools(s.mcp_actions_url),
        require_approval=s.require_action_approval,
    )
