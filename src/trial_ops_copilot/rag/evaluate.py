"""Retrieval eval: does the right section come back for each question? (class 6 of the course)

Dataset: evals/rag_retrieval.jsonl, one question per line with the sections that answer it
("SOP-MON-001 §3", "ICH E6(R3) §3.11.4", "ICH E6(R3) Glossary"). A retrieved chunk is relevant
when its citation starts with one of them, so several chunks of the same section all count.

Metrics, per retrieval mode (dense, bm25, hybrid):
- hit@1 / hit@5: share of questions with at least one relevant chunk in the top 1 / top 5.
- recall@5: share of the expected sections found in the top 5 (a question may need both the
  SOP and ICH E6; hit@5 counts it as solved with one of them, recall@5 does not).
- MRR: mean of 1 / rank of the first relevant chunk (0 if none in the top 5).

    uv run python -m trial_ops_copilot.rag.evaluate            # writes evals/reports/
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from trial_ops_copilot.rag.retriever import DEFAULT_MODE, Hit, Mode, Retriever

DATASET = Path("evals/rag_retrieval.jsonl")
REPORT_DIR = Path("evals/reports")
MODES: tuple[Mode, ...] = ("dense", "bm25", "hybrid")


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expected: list[str]


def load_cases(path: Path = DATASET) -> list[Case]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    return [Case(**json.loads(ln)) for ln in lines]


def matches(hit: Hit, expected: str) -> bool:
    """'SOP-MON-001 §3' matches 'SOP-MON-001 §3 Visit frequency', not 'SOP-MON-001 §3.1 ...'."""
    citation = hit.citation
    return citation == expected or citation.startswith(expected + " ")


def score_case(hits: list[Hit], expected: list[str]) -> dict[str, float]:
    ranks = [n for n, h in enumerate(hits, start=1) if any(matches(h, e) for e in expected)]
    found = {e for e in expected if any(matches(h, e) for h in hits)}
    return {
        "hit@1": float(bool(ranks) and ranks[0] == 1),
        "hit@5": float(bool(ranks)),
        "recall@5": len(found) / len(expected),
        "mrr": 1.0 / ranks[0] if ranks else 0.0,
    }


def evaluate(retriever: Retriever, cases: list[Case], k: int = 5) -> dict:
    report: dict = {"k": k, "cases": len(cases), "modes": {}, "per_case": {}}
    for mode in MODES:
        rows = []
        for case in cases:
            hits = retriever.search(case.question, k=k, mode=mode)
            row = score_case(hits, case.expected)
            row["top"] = [h.citation for h in hits]
            rows.append(row)
            report["per_case"].setdefault(case.id, {})[mode] = row
        report["modes"][mode] = {
            m: round(sum(r[m] for r in rows) / len(rows), 3)
            for m in ("hit@1", "hit@5", "recall@5", "mrr")
        }
    return report


def to_markdown(report: dict, cases: list[Case], model: str) -> str:
    out = [
        "# RAG retrieval eval",
        "",
        f"Embeddings: `{model}` · questions: {report['cases']} · k = {report['k']}",
        "",
        "| Mode | hit@1 | hit@5 | recall@5 | MRR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mode, m in report["modes"].items():
        out.append(f"| {mode} | {m['hit@1']} | {m['hit@5']} | {m['recall@5']} | {m['mrr']} |")
    out += [
        "",
        f"## {DEFAULT_MODE.capitalize()} (default mode), per question",
        "",
        "| Question | Expected | hit@5 | Top 1 |",
    ]
    out.append("| --- | --- | --- | --- |")
    for case in cases:
        row = report["per_case"][case.id][DEFAULT_MODE]
        mark = "✅" if row["hit@5"] else "❌"
        top1 = row["top"][0] if row["top"] else "-"
        out.append(f"| {case.question} | {', '.join(case.expected)} | {mark} | {top1} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    from trial_ops_copilot.config import get_settings
    from trial_ops_copilot.rag.embeddings import build_embedder

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--embeddings", choices=["local", "hashing"])
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=REPORT_DIR)
    args = ap.parse_args(argv)

    settings = get_settings()
    embedder = build_embedder(
        args.embeddings or settings.embeddings_provider,
        settings.embeddings_model,
        str(settings.embeddings_cache_dir),
    )
    retriever = Retriever.load(embedder, settings.rag_index_dir)
    cases = load_cases(args.dataset)
    report = evaluate(retriever, cases)

    args.out.mkdir(parents=True, exist_ok=True)
    report["embedding_model"] = embedder.model_name
    (args.out / "rag_retrieval.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    md = to_markdown(report, cases, embedder.model_name)
    (args.out / "rag_retrieval.md").write_text(md)
    print(md.split("\n## ")[0])
    print(f"Full report: {args.out / 'rag_retrieval.md'}")


if __name__ == "__main__":
    main()
