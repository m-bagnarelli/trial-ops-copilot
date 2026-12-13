"""Start the MCP action server over Streamable HTTP (default http://127.0.0.1:8001/mcp)."""

from __future__ import annotations

import argparse
import logging

from trial_ops_copilot.config import get_settings
from trial_ops_copilot.mcp_actions.server import build_server, refresh_knowledge_graph


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=s.mcp_host)
    ap.add_argument("--port", type=int, default=s.mcp_port)
    ap.add_argument("--no-kg-refresh", action="store_true", help="do not update Neo4j on writes")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    if not s.ctms_db_path.exists():
        raise SystemExit(f"{s.ctms_db_path} not found: run `make seed` first")

    on_write = None if args.no_kg_refresh else refresh_knowledge_graph
    server = build_server(s.ctms_db_path, on_write=on_write)
    print(f"MCP action server on http://{args.host}:{args.port}/mcp (CTMS: {s.ctms_db_path})")
    server.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
