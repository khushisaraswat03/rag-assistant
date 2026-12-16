"""Tests for rag.pipeline (ingest -> embeddings -> store) and rag.cache.

No network: the Gemini call is replaced by a deterministic fake that turns
text into a vector, and Qdrant runs in ':memory:' mode.

Run: venv/bin/python -m pytest tests/ -q
"""

import hashlib

import numpy as np
import pytest

from rag import embeddings, pipeline
from rag.cache import EmbeddingCache
from rag.embeddings import DIMENSIONS
from rag.store import VectorStore


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def fake_vector(text: str) -> np.ndarray:
    """Deterministic unit vector from the text. Texts that share a prefix
    land near each other (useful for one ranking assertion below)."""
    rng = np.random.default_rng(int(hashlib.md5(text[:12].encode()).hexdigest(), 16) % (2**32))
    v = rng.standard_normal(DIMENSIONS).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def fake_api(monkeypatch):
    """Replace the network call inside rag.embeddings and count how many
    texts reached it, so cache behaviour can be asserted."""
    sent: list[str] = []

    def _embed_batch(texts, task_type):
        sent.extend(texts)
        return [fake_vector(t).tolist() for t in texts]

    monkeypatch.setattr(embeddings, "_embed_batch", _embed_batch)
    return sent


@pytest.fixture
def store():
    return VectorStore(path=":memory:")


@pytest.fixture
def txt_file(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text(
        "Chunking\n\nChunk size controls how much context each vector carries. "
        "Smaller chunks give sharper matches.\n\n"
        "Evaluation\n\nRecall at k measures whether the gold chunk was retrieved. "
        "MRR rewards ranking it first."
    )
    return p


# ---------------------------------------------------------------------------
# doc ids
# ---------------------------------------------------------------------------

def test_doc_id_depends_on_content_not_name(tmp_path):
    a, b, c = tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt"
    a.write_text("same bytes"); b.write_text("same bytes"); c.write_text("other bytes")
    assert pipeline.doc_id_for(a) == pipeline.doc_id_for(b)
    assert pipeline.doc_id_for(a) != pipeline.doc_id_for(c)
    assert len(pipeline.doc_id_for(a)) == 16


# ---------------------------------------------------------------------------
# index_file
# ---------------------------------------------------------------------------

def test_index_stores_every_chunk_with_payload(fake_api, store, txt_file):
    r = pipeline.index_file(txt_file, "s1", store, min_chars=0)
    assert not r.skipped and r.chunks == 2
    stored = store.get_chunks("s1")
    assert [c.section for c in stored] == ["Chunking", "Evaluation"]
    assert all(c.filename == "notes.txt" and c.doc_id == r.doc_id for c in stored)
    assert [c.chunk_index for c in stored] == [0, 1]
    # What was embedded is the breadcrumb + body, not the body alone.
    assert fake_api[0].startswith("Chunking\n")


def test_reindex_is_skipped_unless_forced(fake_api, store, txt_file):
    first = pipeline.index_file(txt_file, "s1", store, min_chars=0)
    second = pipeline.index_file(txt_file, "s1", store, min_chars=0)
    assert second.skipped and second.chunks == 0
    assert len(fake_api) == 2                      # API called once per chunk, once only
    assert store.list_documents("s1")[0]["chunk_count"] == 2

    forced = pipeline.index_file(txt_file, "s1", store, force=True, min_chars=0)
    assert not forced.skipped and forced.chunks == 2
    assert len(store.get_chunks("s1")) == 2         # replaced, not duplicated
    assert first.doc_id == forced.doc_id


def test_sessions_are_isolated(fake_api, store, txt_file):
    pipeline.index_file(txt_file, "alice", store, min_chars=0)
    assert store.get_chunks("bob") == []
    assert store.list_documents("bob") == []
    assert pipeline.search("chunk size", "bob", store) == []


def test_delete_removes_only_that_document(fake_api, store, txt_file, tmp_path):
    other = tmp_path / "other.txt"
    other.write_text("Alpha\n\nSomething entirely different about tokens.")
    r1 = pipeline.index_file(txt_file, "s1", store, min_chars=0)
    r2 = pipeline.index_file(other, "s1", store, min_chars=0)
    store.delete_document("s1", r1.doc_id)
    docs = store.list_documents("s1")
    assert [d["doc_id"] for d in docs] == [r2.doc_id]
    assert not store.has_document("s1", r1.doc_id)


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

def test_search_returns_scored_chunks_with_citation(fake_api, store, txt_file):
    pipeline.index_file(txt_file, "s1", store, min_chars=0)
    # The fake embedder keys on the first 12 characters, so a query that
    # starts like the "Evaluation" chunk's embed_text lands on that chunk.
    hits = pipeline.search("Evaluation\nRecall", "s1", store, limit=2)
    assert len(hits) == 2
    assert hits[0].section == "Evaluation"
    assert hits[0].score is not None and hits[0].score >= hits[1].score
    assert hits[0].citation == "notes.txt (Evaluation)"


# ---------------------------------------------------------------------------
# embedding cache
# ---------------------------------------------------------------------------

def test_cache_avoids_repeat_api_calls(fake_api, tmp_path):
    cache = EmbeddingCache(tmp_path / "emb.sqlite")
    texts = ["one", "two", "three"]
    v1 = embeddings.embed_texts(texts, "document", cache=cache)
    assert len(fake_api) == 3 and len(cache) == 3

    v2 = embeddings.embed_texts(["two", "four", "one"], "document", cache=cache)
    assert fake_api[3:] == ["four"]                # only the unseen text went out
    assert cache.hits == 2 and cache.misses == 4   # 3 misses first call + 1 now
    np.testing.assert_allclose(v2[0], v1[1]); np.testing.assert_allclose(v2[2], v1[0])
    assert v2.shape == (3, DIMENSIONS)


def test_cache_key_separates_task_types_and_models(fake_api, tmp_path):
    cache = EmbeddingCache(tmp_path / "emb.sqlite")
    embeddings.embed_texts(["same text"], "document", cache=cache)
    embeddings.embed_texts(["same text"], "query", cache=cache)
    assert len(fake_api) == 2                      # query vector is not the document vector
    assert len(cache) == 2
    assert EmbeddingCache.key("t", "model-a", 768, "X") != EmbeddingCache.key("t", "model-b", 768, "X")


def test_cache_survives_reopen(fake_api, tmp_path):
    path = tmp_path / "emb.sqlite"
    embeddings.embed_texts(["persist me"], "document", cache=EmbeddingCache(path))
    reopened = EmbeddingCache(path)
    embeddings.embed_texts(["persist me"], "document", cache=reopened)
    assert len(fake_api) == 1 and reopened.hits == 1
