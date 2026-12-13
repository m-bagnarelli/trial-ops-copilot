"""RAG command line.

uv run python -m trial_ops_copilot.rag build            # load, chunk, embed, index
uv run python -m trial_ops_copilot.rag search "How often should sites be visited?"
uv run python -m trial_ops_copilot.rag search "..." --mode bm25 -k 3
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

from trial_ops_copilot.config import get_settings
from trial_ops_copilot.rag.chunking import chunk_sections
from trial_ops_copilot.rag.documents import load_corpus
from trial_ops_copilot.rag.embeddings import build_embedder
from trial_ops_copilot.rag.retriever import Retriever, build_index


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m trial_ops_copilot.rag")
    ap.add_argument("--embeddings", choices=["local", "hashing"], help="override the .env setting")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="(re)build the index from data/docs")
    s = sub.add_parser("search", help="query the index")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    s.add_argument("--source", choices=["sop", "ich"], help="only our SOPs or only ICH E6")
    args = ap.parse_args(argv)

    settings = get_settings()
    embedder = build_embedder(
        args.embeddings or settings.embeddings_provider,
        settings.embeddings_model,
        str(settings.embeddings_cache_dir),
    )

    if args.cmd == "build":
        t0 = time.perf_counter()
        sections = load_corpus()
        chunks = chunk_sections(sections)
        build_index(chunks, embedder, settings.rag_index_dir).close()
        per_doc = Counter(c.doc_id for c in chunks)
        print(
            f"Indexed {len(chunks)} chunks from {len(sections)} sections with {embedder.model_name}"
        )
        for doc, n in sorted(per_doc.items()):
            print(f"  {doc}: {n} chunks")
        print(f"Index: {settings.rag_index_dir} ({time.perf_counter() - t0:.1f}s)")
        return

    retriever = Retriever.load(embedder, settings.rag_index_dir)
    for n, hit in enumerate(
        retriever.search(args.query, k=args.k, mode=args.mode, source=args.source), start=1
    ):
        ranks = f"dense #{hit.dense_rank or '-'} · bm25 #{hit.bm25_rank or '-'}"
        print(f"[{n}] {hit.citation}  (score {hit.score}, {ranks})")
        print("    " + hit.chunk.text[:220].replace("\n", " ") + "…\n")


if __name__ == "__main__":
    main()
