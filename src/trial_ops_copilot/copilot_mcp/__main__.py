"""Start the copilot MCP server over Streamable HTTP (default http://127.0.0.1:8002/mcp).

Needs Neo4j, the RAG index, ANTHROPIC_API_KEY and (for actions) `make mcp` running.
"""

from __future__ import annotations

import argparse
import logging

from trial_ops_copilot.config import get_settings
from trial_ops_copilot.copilot_mcp.server import build_server


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=s.mcp_host)
    ap.add_argument("--port", type=int, default=s.copilot_mcp_port)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    print(f"Copilot MCP server on http://{args.host}:{args.port}/mcp")
    build_server().run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
