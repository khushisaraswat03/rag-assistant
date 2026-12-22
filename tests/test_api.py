"""Tests for the HTTP layer (api.app).

No network and no server process: FastAPI's TestClient drives the app in
process, Qdrant runs in ':memory:', embeddings use the deterministic fake
from tests/test_pipeline.py and the LLM is a canned function.

Run: venv/bin/python -m pytest tests/ -q
"""

import json

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from rag.generate import NO_SOURCES
from rag.store import VectorStore
from tests.test_generate import fake_llm
from tests.test_pipeline import fake_api  # noqa: F401  (fixture)

SID = {"X-Session-Id": "test-session"}
OTHER = {"X-Session-Id": "someone-else"}

NOTES = (
    "Chunking\n\nChunk size controls how much context each vector carries. "
    "Smaller chunks give sharper matches.\n\n"
    "Evaluation\n\nRecall at k measures whether the gold chunk was retrieved. "
    "MRR rewards ranking it first."
)


def reply(messages):
    """The rewriter gets the question back; the answerer cites source 1."""
    if messages[0]["content"].startswith("You rewrite"):
        return messages[-1]["content"].rsplit("Latest question:", 1)[-1].strip()
    return "Smaller chunks give sharper matches [1]."


@pytest.fixture
def client(fake_api):  # noqa: F811
    app = create_app(store=VectorStore(path=":memory:"), llm=fake_llm(reply), cache=None, rerank=False)
    with TestClient(app) as c:
        yield c


def upload(client, name="notes.txt", text=NOTES, headers=SID):
    return client.post("/documents", files={"file": (name, text.encode(), "text/plain")}, headers=headers)


def sse_events(response):
    """Parse an SSE body into (event, data) pairs."""
    out, event = [], None
    for line in response.text.splitlines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            out.append((event, json.loads(line[6:])))
    return out


# ---------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------

def test_health_needs_no_session(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert ".pdf" in r.json()["accepted_types"]


def test_session_header_is_required_and_validated(client):
    assert client.get("/documents").status_code == 422
    assert client.get("/documents", headers={"X-Session-Id": "has spaces!"}).status_code == 422
    assert client.get("/documents", headers=SID).status_code == 200


# ---------------------------------------------------------------------------
# documents
# ---------------------------------------------------------------------------

def test_upload_lists_and_deletes_a_document(client):
    r = upload(client)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["filename"] == "notes.txt" and body["chunks"] > 0 and not body["skipped"]
    doc_id = body["doc_id"]

    docs = client.get("/documents", headers=SID).json()
    assert [(d["doc_id"], d["filename"], d["chunk_count"]) for d in docs] == [(doc_id, "notes.txt", body["chunks"])]

    assert client.delete(f"/documents/{doc_id}", headers=SID).status_code == 204
    assert client.get("/documents", headers=SID).json() == []
    assert client.delete(f"/documents/{doc_id}", headers=SID).status_code == 404


def test_same_bytes_are_skipped_not_reembedded(client, fake_api):  # noqa: F811
    first = upload(client).json()
    sent = len(fake_api)
    again = upload(client, name="renamed.txt").json()
    assert again["skipped"] is True and again["doc_id"] == first["doc_id"] and again["chunks"] == 0
    assert len(fake_api) == sent                      # nothing reached the embedding API


def test_unsupported_type_is_415(client):
    r = upload(client, name="slides.pptx", text="x")
    assert r.status_code == 415 and ".pdf" in r.json()["detail"]


def test_empty_file_is_422(client):
    assert upload(client, name="blank.txt", text="").status_code == 422


def test_oversized_upload_is_413(client, monkeypatch):
    monkeypatch.setattr("api.app.UPLOAD_MAX_MB", 0.0001)   # ~100 bytes
    assert upload(client).status_code == 413


def test_sessions_are_isolated(client):
    doc_id = upload(client).json()["doc_id"]
    assert client.get("/documents", headers=OTHER).json() == []
    assert client.delete(f"/documents/{doc_id}", headers=OTHER).status_code == 404
    assert client.get("/documents", headers=SID).json()[0]["doc_id"] == doc_id


# ---------------------------------------------------------------------------
# asking
# ---------------------------------------------------------------------------

def test_ask_returns_answer_with_cited_sources(client):
    upload(client)
    r = client.post("/ask", json={"question": "how does chunk size matter?", "k": 3}, headers=SID)
    assert r.status_code == 200, r.text
    a = r.json()
    assert a["text"].endswith("[1].") and a["search_query"] == "how does chunk size matter?"
    assert a["sources"] and a["sources"][0]["cited"] is True
    assert a["sources"][0]["filename"] == "notes.txt" and "citation" in a["sources"][0]
    assert all(s["cited"] is False for s in a["sources"][1:])


def test_ask_validates_body(client):
    assert client.post("/ask", json={"question": ""}, headers=SID).status_code == 422
    assert client.post("/ask", json={"question": "q", "mode": "magic"}, headers=SID).status_code == 422
    assert client.post("/ask", json={"question": "q", "k": 0}, headers=SID).status_code == 422
    assert client.post("/ask", json={"question": "q",
                                     "history": [{"role": "system", "content": "x"}]}, headers=SID).status_code == 422


def test_ask_without_documents_says_so(client):
    a = client.post("/ask", json={"question": "anything?"}, headers=SID).json()
    assert a["text"] == NO_SOURCES and a["sources"] == []


def test_ask_can_be_restricted_to_doc_ids(client):
    upload(client)
    other = upload(client, name="other.txt", text="Deployment\n\nDocker Compose starts the API and the UI together.").json()
    a = client.post("/ask", json={"question": "chunk size?", "doc_ids": [other["doc_id"]]}, headers=SID).json()
    assert {s["filename"] for s in a["sources"]} == {"other.txt"}


def test_stream_sends_tokens_then_the_answer(client):
    upload(client)
    with client.stream("POST", "/ask/stream", json={"question": "how does chunk size matter?"}, headers=SID) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        r.read()
    events = sse_events(r)
    kinds = [e for e, _ in events]
    assert kinds[:-1] and set(kinds[:-1]) == {"token"} and kinds[-1] == "answer"
    answer = events[-1][1]
    assert "".join(d["text"] for e, d in events if e == "token") == answer["text"]
    assert answer["sources"][0]["cited"] is True


def test_stream_reports_failures_in_band(client):
    upload(client)

    def boom(messages, **kw):
        raise RuntimeError("provider down")
    client.app.state.resources.llm = fake_llm(boom)

    with client.stream("POST", "/ask/stream", json={"question": "chunk size?"}, headers=SID) as r:
        assert r.status_code == 200                   # already committed before the failure
        r.read()
    events = sse_events(r)
    assert events[-1][0] == "error" and "provider down" in events[-1][1]["message"]


def test_embedding_cache_path_from_env(fake_api, tmp_path, monkeypatch):  # noqa: F811
    """Docker points EMBED_CACHE_PATH into a volume; the default factory must
    open the cache there (and create the folder) instead of ./.cache."""
    path = tmp_path / "cache" / "embeddings.sqlite"
    monkeypatch.setenv("EMBED_CACHE_PATH", str(path))
    app = create_app(store=VectorStore(path=":memory:"), llm=fake_llm(reply), rerank=False)
    with TestClient(app) as c:
        assert upload(c).status_code == 201
    assert path.exists()
