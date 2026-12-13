"""Embedding providers behind one small interface.

- `local` (default): FastEmbed running `BAAI/bge-small-en-v1.5` on the CPU with ONNX Runtime.
  No API key, no cost, ~70 MB downloaded once from Hugging Face into data/models/. Same idea as the
  sentence-transformers models of class 5, without installing PyTorch.
- `hashing`: deterministic bag-of-words vectors. Not semantic at all; used by the tests and as
  an offline smoke mode (like the course's `DeterministicSemanticEmbeddings`).

Rule from class 5: the index and the queries must use the same model. The index stores the
model name and the retriever refuses to query it with a different one.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

DEFAULT_LOCAL_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str = DEFAULT_LOCAL_MODEL, cache_dir: str | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self.dimension = len(self.embed_query("dimension probe"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # FastEmbed recommends query_embed for questions and passage_embed for documents:
        # some models encode them differently.
        return next(iter(self._model.query_embed(text))).tolist()


_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Feature hashing of words and word pairs into a fixed-size, L2-normalised vector."""

    def __init__(self, dimension: int = 512):
        self.model_name = f"hashing-{dimension}"
        self.dimension = dimension

    def _vector(self, text: str) -> list[float]:
        tokens = _TOKEN.findall(text.lower())
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        vec = [0.0] * self.dimension
        for f in features:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            vec[h % self.dimension] += 1.0 if (h >> 63) == 0 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def build_embedder(
    provider: str = "local", model: str | None = None, cache_dir: str | None = None
) -> Embedder:
    if provider == "local":
        return FastEmbedEmbedder(model or DEFAULT_LOCAL_MODEL, cache_dir=cache_dir)
    if provider == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown embeddings provider {provider!r} (use 'local' or 'hashing')")
