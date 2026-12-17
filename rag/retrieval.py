"""Retrieval: find the few chunks most likely to answer a question.

Dense search alone (rag.store.search) has two weaknesses that showed up on
sample.pdf after Day 2:

  1. Exact terms. A query like "QLoRA" or "NDCG" is a *name*, not a meaning.
     Embeddings blur names into their topic, so the chunk that literally
     contains the word is not always first. Keyword search (BM25) nails it.
  2. Noise. The table-of-contents chunks mention every topic once, so they
     sit near every query in embedding space and crowd out real answers.

So retrieval is three stages:

    query ──> dense top-N   (Qdrant, semantic)   ─┐
          └─> BM25  top-N   (keyword, in-process) ─┴─> RRF fusion ─> rerank ─> top-k

  - Reciprocal Rank Fusion (RRF) merges two ranked lists by *rank*, not by
    score, because cosine (0.6-0.7) and BM25 (0-20) live on different scales.
  - The cross-encoder reranker (rag.rerank) then reads the query and each
    candidate *together* and scores how well the chunk answers it. It is far
    more accurate than comparing two independent vectors, but too slow to run
    over the whole collection, which is why it only sees the fused top-N.

BM25 lives in memory (an inverted index built from the store) and is rebuilt
when the document set of a session changes. For a personal collection
(hundreds of chunks) that costs milliseconds; a Qdrant sparse vector would be
the next step at scale.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from rag.embeddings import embed_query
from rag.store import StoredChunk, VectorStore

Key = tuple[str, int]   # (doc_id, chunk_index) identifies a chunk

# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

# Words made of letters/digits, allowing internal "-", "_" or "." so that
# model names survive as one token: "bge-m3", "gpt-4", "v1.2", "top_k".
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

# Tiny stopword list. BM25 already down-weights frequent words through IDF;
# dropping the very commonest ones just keeps the index smaller and stops a
# question's filler ("what is the ...") from matching anything.
STOPWORDS = frozenset("""
a an the and or of to in on for with is are was were be been being it its this
that these those as at by from how what which who whom why when where do does
did can could would should will shall may might not no into than then there
their they them we you your our i me my if about also
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


# ---------------------------------------------------------------------------
# BM25 index over one scope (a session, optionally limited to some documents)
# ---------------------------------------------------------------------------

def _fingerprint(store: VectorStore, session_id: str, doc_ids: list[str] | None) -> frozenset:
    """Cheap description of 'which chunks are in scope'. If a document is
    added, deleted or re-indexed, this changes and the BM25 index is rebuilt.
    list_documents only touches one point per document, so it is fast."""
    docs = store.list_documents(session_id)
    if doc_ids:
        docs = [d for d in docs if d["doc_id"] in doc_ids]
    return frozenset((d["doc_id"], d["chunk_count"]) for d in docs)


K1 = 1.5   # term-frequency saturation: the 5th occurrence of a word adds less than the 1st
B = 0.75   # length normalisation: 0 = ignore chunk length, 1 = fully penalise long chunks


class BM25Index:
    """BM25 over every chunk in scope, kept in memory.

    Written out rather than taken from rank-bm25 because that library's Okapi
    variant gives a *negative* IDF to a word found in more than half the
    chunks, and with one chunk in scope (a short note, or a search limited to
    one small file) every match scored below zero. This uses the Lucene /
    Elasticsearch IDF, log(1 + (N - n + 0.5) / (n + 0.5)), which is always
    positive, so "score 0" means exactly "shares no word with the query".

    What is scored is the same text that was embedded (breadcrumb + body), so
    a query naming a section ("...in hybrid search") matches it on both paths.
    """

    def __init__(self, chunks: list[StoredChunk], fingerprint: frozenset = frozenset()):
        self.chunks = chunks
        self.fingerprint = fingerprint
        docs = [tokenize(f"{c.section}\n{c.text}" if c.section else c.text) for c in chunks]
        self._len = np.array([len(d) for d in docs], dtype=np.float32)
        self._avg_len = float(self._len.mean()) if len(docs) else 1.0
        # Inverted index: term -> [(chunk position, term frequency), ...]
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self._postings.setdefault(term, []).append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for the query (0 where no word is shared)."""
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)   # how many chunks contain the term: rare terms weigh more
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            for i, tf in postings:
                norm = K1 * (1 - B + B * self._len[i] / self._avg_len)
                scores[i] += idf * tf * (K1 + 1) / (tf + norm)
        return scores

    def search(self, query: str, limit: int = 10) -> list[StoredChunk]:
        """Chunks containing the query's words, best first. Chunks that share
        no word with the query are not returned."""
        if not self.chunks:
            return []
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:limit]
        return [StoredChunk(**{**self.chunks[i].__dict__, "score": float(scores[i])})
                for i in order if scores[i] > 0]


_bm25_cache: dict[tuple[str, tuple[str, ...]], BM25Index] = {}


def bm25_index(store: VectorStore, session_id: str, doc_ids: list[str] | None = None) -> BM25Index:
    """Return the scope's BM25 index, rebuilding it only if the documents changed."""
    key = (session_id, tuple(sorted(doc_ids)) if doc_ids else ())
    fp = _fingerprint(store, session_id, doc_ids)
    index = _bm25_cache.get(key)
    if index is None or index.fingerprint != fp:
        index = BM25Index(store.get_chunks(session_id, doc_ids), fp)
        _bm25_cache[key] = index
    return index


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

RRF_K = 60   # the constant from the original paper; damps the top rank's advantage


def rrf(ranked_lists: list[list[Key]], k: int = RRF_K) -> dict[Key, float]:
    """Fuse ranked lists: score(item) = sum over lists of 1 / (k + rank).

    An item ranked 1st in one list gets 1/61 ~ 0.0164; ranked 10th, 1/70 ~
    0.0143. The curve is flat on purpose: being *present* in both lists
    (two terms summed) beats being first in only one. Ranks start at 1.
    """
    scores: dict[Key, float] = {}
    for ranked in ranked_lists:
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores


# ---------------------------------------------------------------------------
# The retrieval function
# ---------------------------------------------------------------------------

MODES = ("hybrid", "dense", "bm25")


@dataclass
class Retrieved:
    """Final chunks plus how they were found, for the UI's 'show sources' panel
    and for the evaluation step (Day 5) to compare stages."""
    chunks: list[StoredChunk]
    found_by: dict[Key, list[str]] = field(default_factory=dict)   # key -> ["dense", "bm25"]
    dense: list[Key] = field(default_factory=list)                  # candidates in order
    bm25: list[Key] = field(default_factory=list)
    fused: list[Key] = field(default_factory=list)                  # after RRF, before rerank


def _key(c: StoredChunk) -> Key:
    return (c.doc_id, c.chunk_index)


def retrieve(query: str, session_id: str, store: VectorStore, *,
             doc_ids: list[str] | None = None, k: int = 5, mode: str = "hybrid",
             candidates: int = 20, reranker=None) -> Retrieved:
    """Return the top-k chunks for the query.

    mode:        "hybrid" (dense + BM25 fused), "dense" or "bm25" only.
    candidates:  how many to take from each retriever before fusing. Larger
                 means better recall going into the reranker, at the cost of
                 reranker time (it scores every candidate).
    reranker:    a rag.rerank.Reranker; None skips reranking and returns the
                 fused order.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    n = max(candidates, k)

    lists: dict[str, list[StoredChunk]] = {}
    if mode in ("hybrid", "dense"):
        lists["dense"] = store.search(embed_query(query), session_id, doc_ids=doc_ids, limit=n)
    if mode in ("hybrid", "bm25"):
        lists["bm25"] = bm25_index(store, session_id, doc_ids).search(query, limit=n)

    by_key: dict[Key, StoredChunk] = {}
    found_by: dict[Key, list[str]] = {}
    for name, hits in lists.items():
        for c in hits:
            by_key.setdefault(_key(c), c)
            found_by.setdefault(_key(c), []).append(name)

    fused_scores = rrf([[_key(c) for c in hits] for hits in lists.values()])
    fused = sorted(fused_scores, key=lambda key: -fused_scores[key])

    if mode == "hybrid":
        # Present the RRF score; the per-retriever scores were on different scales.
        pool = [StoredChunk(**{**by_key[key].__dict__, "score": fused_scores[key]}) for key in fused]
    else:
        pool = [by_key[key] for key in fused]   # one list: RRF order == its own order

    if reranker is not None and pool:
        chunks = reranker.rerank(query, pool, top_k=k)
    else:
        chunks = pool[:k]

    return Retrieved(
        chunks=chunks,
        found_by=found_by,
        dense=[_key(c) for c in lists.get("dense", [])],
        bm25=[_key(c) for c in lists.get("bm25", [])],
        fused=fused,
    )
