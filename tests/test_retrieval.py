"""Tests for rag.retrieval (BM25, RRF, hybrid retrieve) and rag.rerank.

No network and no torch: embeddings use the same deterministic fake as
tests/test_pipeline.py (keyed on the first 12 characters of the text), and
the reranker is given a scorer function instead of a model.

Run: venv/bin/python -m pytest tests/ -q
"""

import pytest

from rag import pipeline, retrieval
from rag.rerank import Reranker
from rag.retrieval import BM25Index, rrf, tokenize
from rag.store import StoredChunk

from tests.test_pipeline import fake_api, store  # noqa: F401  (fixtures)


# ---------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------

def test_tokenize_keeps_model_names_and_drops_stopwords():
    assert tokenize("What is the BGE-M3 model?") == ["bge-m3", "model"]
    assert tokenize("Top_k and v1.2 of GPT-4") == ["top_k", "v1.2", "gpt-4"]
    assert tokenize("The and of") == []


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

def _chunk(i, text, section="", doc="d"):
    return StoredChunk(text=text, page=1, filename="f.txt", doc_id=doc, chunk_index=i, section=section)


def test_bm25_ranks_exact_term_and_omits_zero_scores():
    idx = BM25Index([
        _chunk(0, "Attention weights decide which tokens matter."),
        _chunk(1, "QLoRA quantizes the base model to 4-bit before LoRA."),
        _chunk(2, "Chunk size controls retrieval granularity."),
    ])
    hits = idx.search("what is QLoRA?")
    assert [h.chunk_index for h in hits] == [1]       # only the chunk with the word
    assert hits[0].score > 0
    assert idx.search("the") == []                    # stopwords only -> nothing
    assert BM25Index([]).search("anything") == []     # empty scope -> nothing


def test_bm25_single_chunk_scope_and_rare_term_weighting():
    # One chunk in scope must still match (rank-bm25's Okapi IDF went negative here).
    assert BM25Index([_chunk(0, "QLoRA notes")]).search("QLoRA")[0].score > 0
    # "model" is in every chunk, "qlora" in one: the rare word dominates.
    idx = BM25Index([
        _chunk(0, "model model model model"),
        _chunk(1, "qlora model"),
        _chunk(2, "model"),
    ])
    hits = idx.search("qlora model")
    assert hits[0].chunk_index == 1
    assert hits[1].chunk_index == 0 and hits[1].score < hits[0].score   # tf saturates, 4x "model" < 1x "qlora"


def test_bm25_sees_the_section_breadcrumb():
    idx = BM25Index([_chunk(0, "Scores are combined by rank.", section="Hybrid search")])
    assert idx.search("hybrid")[0].chunk_index == 0


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------

def test_rrf_rewards_presence_in_both_lists():
    scores = rrf([["a", "b", "c"], ["c", "d"]], k=60)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    ranked = sorted(scores, key=lambda x: -scores[x])
    assert ranked[0] == "c"                            # third + first beats first alone
    assert set(ranked) == {"a", "b", "c", "d"}         # union, no duplicates


# ---------------------------------------------------------------------------
# retrieve(): modes, fusion, cache invalidation, scope
# ---------------------------------------------------------------------------

@pytest.fixture
def corpus(tmp_path, fake_api, store):  # noqa: F811
    """Two files in session s1. The fake embedder keys on the first 12 chars
    of the embed_text (section + newline + body), so a query that starts with
    'Chunking\\nCh' lands on the chunking chunk by *dense* search, while
    'QLoRA' can only be found by its literal word."""
    a = tmp_path / "a.txt"
    a.write_text(
        "Chunking\n\nChunk size controls how much context each vector carries.\n\n"
        "Fine-tuning\n\nQLoRA quantizes the base model to 4-bit and trains LoRA adapters."
    )
    b = tmp_path / "b.txt"
    b.write_text("Evaluation\n\nRecall at k measures whether the gold chunk was retrieved.")
    ra = pipeline.index_file(a, "s1", store, min_chars=0)
    rb = pipeline.index_file(b, "s1", store, min_chars=0)
    retrieval._bm25_cache.clear()
    return store, ra.doc_id, rb.doc_id


def test_bm25_mode_finds_literal_word_that_dense_misses(corpus):
    store, _, _ = corpus
    dense = retrieval.retrieve("QLoRA", "s1", store, mode="dense", k=3)
    assert "QLoRA" not in dense.chunks[0].text        # fake embedding can't know the word
    sparse = retrieval.retrieve("QLoRA", "s1", store, mode="bm25", k=3)
    assert [c.section for c in sparse.chunks] == ["Fine-tuning"]
    assert sparse.found_by[(sparse.chunks[0].doc_id, sparse.chunks[0].chunk_index)] == ["bm25"]


def test_hybrid_fuses_both_lists_and_dedupes(corpus):
    store, _, _ = corpus
    # Dense lands on "Chunking" via the fake embedder's 12-char prefix;
    # BM25 matches the words "chunk" and "size" in the same chunk.
    r = retrieval.retrieve("Chunking\nChunk size", "s1", store, mode="hybrid", k=5)
    top = r.chunks[0]
    assert top.section == "Chunking"
    assert sorted(r.found_by[(top.doc_id, top.chunk_index)]) == ["bm25", "dense"]
    keys = [(c.doc_id, c.chunk_index) for c in r.chunks]
    assert len(keys) == len(set(keys))                 # each chunk once
    assert r.fused[0] == keys[0] and len(r.fused) == len(set(r.dense) | set(r.bm25))
    assert top.score == pytest.approx(1 / 61 + 1 / 61)  # first in both lists


def test_bm25_index_is_cached_and_rebuilt_when_documents_change(corpus, tmp_path):
    store, _, doc_b = corpus
    first = retrieval.bm25_index(store, "s1")
    assert retrieval.bm25_index(store, "s1") is first   # same documents -> same index

    store.delete_document("s1", doc_b)
    rebuilt = retrieval.bm25_index(store, "s1")
    assert rebuilt is not first
    assert retrieval.retrieve("recall gold", "s1", store, mode="bm25").chunks == []

    c = tmp_path / "c.txt"
    c.write_text("Vector DB\n\nHNSW builds a graph for approximate nearest neighbour search.")
    pipeline.index_file(c, "s1", store, min_chars=0)
    assert retrieval.retrieve("HNSW", "s1", store, mode="bm25").chunks[0].section == "Vector DB"


def test_retrieve_respects_session_and_doc_filter(corpus):
    store, doc_a, doc_b = corpus
    assert retrieval.retrieve("QLoRA", "other-session", store).chunks == []
    only_b = retrieval.retrieve("QLoRA chunk recall", "s1", store, mode="bm25", doc_ids=[doc_b])
    assert {c.doc_id for c in only_b.chunks} == {doc_b}


def test_retrieve_rejects_unknown_mode(corpus):
    with pytest.raises(ValueError):
        retrieval.retrieve("x", "s1", corpus[0], mode="fuzzy")


# ---------------------------------------------------------------------------
# reranker
# ---------------------------------------------------------------------------

def test_reranker_reorders_truncates_and_sets_scores():
    chunks = [_chunk(0, "irrelevant"), _chunk(1, "the answer"), _chunk(2, "close")]
    fake = Reranker(scorer=lambda q, texts: [0.1 if "answer" not in t else 0.9 for t in texts])
    out = fake.rerank("q", chunks, top_k=2)
    assert [c.chunk_index for c in out] == [1, 0]      # best first; ties keep input order
    assert out[0].score == 0.9 and out[1].score == 0.1
    assert fake.rerank("q", [], top_k=2) == []


def test_retrieve_applies_reranker_to_fused_candidates(corpus):
    store, _, _ = corpus
    seen = {}

    def scorer(q, texts):
        seen["n"] = len(texts)
        return [1.0 if "Recall" in t else 0.0 for t in texts]

    r = retrieval.retrieve("chunk recall gold model", "s1", store, mode="bm25", k=1,
                           reranker=Reranker(scorer=scorer))
    assert seen["n"] == len(r.fused)                   # every candidate was scored
    assert r.chunks[0].section == "Evaluation" and len(r.chunks) == 1
