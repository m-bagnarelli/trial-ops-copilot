"""Vector index (Qdrant, embedded mode) + BM25, fused with Reciprocal Rank Fusion.

Why hybrid (class 8 of the course):
- Dense vectors find paraphrases: "how often should sites be visited" ~ "IMV every 6 to 8 weeks".
- BM25 finds exact terms that embeddings blur: "SOP-ESC-004", "IRB/IEC", "§3.11.4".
- RRF merges both rankings by position, not by score, so the two scales never need tuning:
  score(chunk) = sum over methods of 1 / (RRF_K + rank).

Qdrant runs in-process ("local mode", a folder on disk), so there is no extra server to start.
The chunks are also saved as JSON next to it: BM25 is rebuilt from them in memory at startup.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from trial_ops_copilot.rag.chunking import Chunk
from trial_ops_copilot.rag.embeddings import Embedder

INDEX_DIR = Path("data/index")
COLLECTION = "documents"
RRF_K = 60
Mode = Literal["hybrid", "dense", "bm25"]

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in is it of on or should that the this to "
    "was what when where which who will with our their there do does".split()
)
_WORD = re.compile(r"[a-z0-9]+(?:[/-][a-z0-9]+)*")


def _stem(word: str) -> str:
    """Tiny suffix stripper so "visited", "visits" and "visit" match. Good enough for BM25."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _WORD.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None = None  # 1-based position in the dense ranking (None: not in top N)
    bm25_rank: int | None = None

    @property
    def citation(self) -> str:
        return self.chunk.citation


# --- building --------------------------------------------------------------------------


def build_index(
    chunks: list[Chunk],
    embedder: Embedder,
    index_dir: Path = INDEX_DIR,
    client: QdrantClient | None = None,
    batch_size: int = 64,
) -> QdrantClient:
    """Embed every chunk and (re)create the collection. Returns the open client."""
    index_dir.mkdir(parents=True, exist_ok=True)
    client = client or QdrantClient(path=str(index_dir / "qdrant"))
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(
            size=embedder.dimension, distance=models.Distance.COSINE
        ),
    )
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_documents([c.embed_text for c in batch])
        client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(id=start + i, vector=v, payload={"chunk_id": c.id})
                for i, (c, v) in enumerate(zip(batch, vectors, strict=True))
            ],
        )
    meta = {
        "embedding_model": embedder.model_name,
        "dimension": embedder.dimension,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "chunks": [c.to_dict() for c in chunks],
    }
    (index_dir / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return client


# --- querying --------------------------------------------------------------------------


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, client: QdrantClient):
        self.chunks = chunks
        self.embedder = embedder
        self.client = client
        self._bm25 = BM25Okapi([tokenize(c.embed_text) for c in chunks])

    @classmethod
    def load(cls, embedder: Embedder, index_dir: Path = INDEX_DIR) -> Retriever:
        meta_path = index_dir / "chunks.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found: build the index with `make rag`")
        meta = json.loads(meta_path.read_text())
        if meta["embedding_model"] != embedder.model_name:
            raise ValueError(
                f"Index built with {meta['embedding_model']!r} but queried with "
                f"{embedder.model_name!r}: rebuild it with `make rag`"
            )
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, embedder, QdrantClient(path=str(index_dir / "qdrant")))

    def dense_ranking(self, query: str, limit: int) -> list[int]:
        res = self.client.query_points(
            COLLECTION, query=self.embedder.embed_query(query), limit=limit
        )
        return [int(p.id) for p in res.points]

    def bm25_ranking(self, query: str, limit: int) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [i for i in order[:limit] if scores[i] > 0]

    def search(
        self, query: str, k: int = 5, mode: Mode = "hybrid", candidates: int = 30
    ) -> list[Hit]:
        dense = self.dense_ranking(query, candidates) if mode in ("hybrid", "dense") else []
        sparse = self.bm25_ranking(query, candidates) if mode in ("hybrid", "bm25") else []
        dense_pos = {idx: r for r, idx in enumerate(dense, start=1)}
        bm25_pos = {idx: r for r, idx in enumerate(sparse, start=1)}

        scores: dict[int, float] = {}
        for positions in (dense_pos, bm25_pos):
            for idx, rank in positions.items():
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)

        best = sorted(scores, key=lambda i: scores[i], reverse=True)[:k]
        return [
            Hit(self.chunks[i], round(scores[i], 5), dense_pos.get(i), bm25_pos.get(i))
            for i in best
        ]


def format_context(hits: list[Hit]) -> str:
    """Numbered evidence block for the LLM; the synthesizer (Stage 4) cites [1], [2]..."""
    return "\n\n".join(f"[{n}] {h.citation}\n{h.chunk.text}" for n, h in enumerate(hits, start=1))
