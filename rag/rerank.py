"""Second-stage reranking with a cross-encoder.

Bi-encoder vs cross-encoder (the key idea):
  - The embedding model is a *bi-encoder*: query and chunk are turned into
    vectors separately, then compared. Fast (chunk vectors are precomputed)
    but the model never sees the query and the chunk together, so it can't
    judge fine-grained relevance ("does this passage actually answer it?").
  - A *cross-encoder* takes "[query] [SEP] [chunk]" as one input and outputs
    a single relevance score. Much more accurate, but every (query, chunk)
    pair is a full forward pass, so it is only run on a short candidate list.

Model: BAAI/bge-reranker-base (~280M parameters, ~1.1 GB in memory, runs on
CPU). Loaded lazily on first use so importing this module, and running the
test suite, never pulls in torch. Override with the RERANKER_MODEL env var;
"cross-encoder/ms-marco-MiniLM-L-6-v2" is a 10x smaller, slightly weaker
alternative for tight hosts.
"""

from __future__ import annotations

import os
from typing import Callable, Sequence

from rag.store import StoredChunk

DEFAULT_MODEL = "BAAI/bge-reranker-base"
MAX_LENGTH = 512   # tokens of query+chunk the model reads; longer input is truncated

Scorer = Callable[[str, Sequence[str]], Sequence[float]]   # (query, texts) -> scores


def _chunk_text(c: StoredChunk) -> str:
    # Same framing as the embedding: the breadcrumb tells the model which
    # topic the passage belongs to, which helps when the body is terse.
    return f"{c.section}\n{c.text}" if c.section else c.text


class Reranker:
    def __init__(self, model_name: str | None = None, scorer: Scorer | None = None):
        """scorer: optional replacement for the model, used by tests. It gets
        (query, list_of_texts) and returns one score per text."""
        self.model_name = model_name or os.getenv("RERANKER_MODEL", DEFAULT_MODEL)
        self._scorer = scorer

    def _load(self) -> Scorer:
        if self._scorer is None:
            from sentence_transformers import CrossEncoder   # heavy import, deferred

            model = CrossEncoder(self.model_name, max_length=MAX_LENGTH)

            def predict(query: str, texts: Sequence[str]) -> Sequence[float]:
                return model.predict([(query, t) for t in texts], show_progress_bar=False).tolist()

            self._scorer = predict
        return self._scorer

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._load()(query, texts)]

    def rerank(self, query: str, chunks: list[StoredChunk], top_k: int) -> list[StoredChunk]:
        """Score every candidate against the query and return the best top_k,
        with `score` replaced by the reranker's score (higher is better)."""
        if not chunks:
            return []
        scores = self.score(query, [_chunk_text(c) for c in chunks])
        ranked = sorted(zip(scores, range(len(chunks))), key=lambda t: (-t[0], t[1]))
        return [StoredChunk(**{**chunks[i].__dict__, "score": s}) for s, i in ranked[:top_k]]
