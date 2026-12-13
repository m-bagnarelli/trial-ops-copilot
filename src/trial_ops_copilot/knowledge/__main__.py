"""Ask the knowledge subgraph from the terminal and watch each step.

    uv run python -m trial_ops_copilot.knowledge "Who is the backup CRA of site 0006?"

Needs ANTHROPIC_API_KEY in .env, Neo4j running with the graph loaded (`make up kg`) and the
RAG index (`make rag`).
"""

from __future__ import annotations

import argparse
from datetime import date

from trial_ops_copilot.knowledge.graph import format_answer
from trial_ops_copilot.knowledge.service import default_knowledge_graph


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m trial_ops_copilot.knowledge")
    ap.add_argument("question")
    ap.add_argument("--today", type=date.fromisoformat, default=date.today())
    ap.add_argument("-q", "--quiet", action="store_true", help="print only the answer")
    args = ap.parse_args(argv)

    graph = default_knowledge_graph()
    state = {"question": args.question, "today": args.today.isoformat()}
    final: dict = {}
    for update in graph.stream(state, stream_mode="updates"):
        for node, delta in update.items():
            if node == "synthesize":
                final = delta
            if args.quiet or not delta:
                continue
            if node == "plan":
                calls = delta.get("pending", [])
                print(f"── plan (round {delta.get('round', '-')}): {len(calls)} call(s)")
                for c in calls:
                    if c["kind"] == "kg":
                        print(f"   KG   {c['name']}({c['params']})")
                    else:
                        print(f"   DOCS {c['query']!r} source={c['source'] or 'all'}")
            elif node in ("run_kg", "search_docs"):
                for e in delta.get("evidence", []):
                    print(f"   ← {e['label']}")
    print("\n" + format_answer(final))


if __name__ == "__main__":
    main()
