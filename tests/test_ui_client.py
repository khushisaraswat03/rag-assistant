"""Tests for ui.client: the SSE parser and the ApiClient against the FastAPI
app in-process. FastAPI's TestClient is an httpx.Client, so it is injected as
the client's connection and no server or network is involved.

Run: venv/bin/python -m pytest tests/test_ui_client.py -q
"""

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from rag.store import VectorStore
from tests.test_api import NOTES, reply
from tests.test_generate import fake_llm
from tests.test_pipeline import fake_api  # noqa: F401  (fixture)
from ui.client import ApiClient, ApiError, ApiUnavailable, parse_sse


@pytest.fixture
def api(fake_api):  # noqa: F811
    app = create_app(store=VectorStore(path=":memory:"), llm=fake_llm(reply), cache=None, rerank=False)
    with TestClient(app) as c:
        yield ApiClient(session_id="ui-test", client=c)


# ---------------------------------------------------------------------------
# parse_sse
# ---------------------------------------------------------------------------

def test_parse_sse_dispatches_on_blank_lines_and_joins_data():
    body = [
        "event: token", 'data: {"text": "Hel"}', "",
        "event: token", 'data: {"text": "lo"}', "",
        ": a comment line, ignored",
        "event: answer", 'data: {"text": "Hello",', 'data:  "sources": []}', "",
    ]
    assert list(parse_sse(body)) == [
        ("token", {"text": "Hel"}), ("token", {"text": "lo"}),
        ("answer", {"text": "Hello", "sources": []}),
    ]


def test_parse_sse_defaults_event_name_and_flushes_at_end():
    assert list(parse_sse(['data: {"x": 1}'])) == [("message", {"x": 1})]
    assert list(parse_sse([])) == []


# ---------------------------------------------------------------------------
# ApiClient
# ---------------------------------------------------------------------------

def test_health(api):
    h = api.health()
    assert h["status"] == "ok" and ".pdf" in h["accepted_types"]


def test_document_round_trip(api):
    assert api.list_documents() == []
    out = api.upload("notes.txt", NOTES.encode())
    assert out["chunks"] > 0 and out["skipped"] is False
    docs = api.list_documents()
    assert [d["filename"] for d in docs] == ["notes.txt"]
    assert api.upload("notes.txt", NOTES.encode())["skipped"] is True     # same bytes: nothing re-embedded
    api.delete(docs[0]["doc_id"])
    assert api.list_documents() == []


def test_ask_returns_answer_with_sources(api):
    api.upload("notes.txt", NOTES.encode())
    a = api.ask("how does chunk size matter?", k=3, mode="dense", rerank=False)
    assert "[1]" in a["text"]
    assert a["sources"] and a["sources"][0]["cited"] is True
    assert a["sources"][0]["filename"] == "notes.txt"


def test_ask_stream_yields_tokens_then_answer(api):
    api.upload("notes.txt", NOTES.encode())
    events = list(api.ask_stream("how does chunk size matter?", k=3, rerank=False))
    kinds = [e for e, _ in events]
    assert kinds[-1] == "answer" and set(kinds[:-1]) == {"token"}
    assert "".join(d["text"] for e, d in events if e == "token") == events[-1][1]["text"]
    assert events[-1][1]["sources"][0]["citation"].startswith("notes.txt")


def test_error_statuses_become_api_error(api):
    with pytest.raises(ApiError) as e:
        api.upload("photo.png", b"\x89PNG")
    assert e.value.status == 415 and "unsupported" in e.value.detail
    with pytest.raises(ApiError) as e:
        api.delete("no-such-doc")
    assert e.value.status == 404
    with pytest.raises(ApiError) as e:                       # pydantic 422 is flattened to one line
        api.ask("", k=3)
    assert e.value.status == 422 and "question" in e.value.detail


def test_stream_error_status_raises_before_any_event(api):
    with pytest.raises(ApiError) as e:
        list(api.ask_stream("x" * 3000))                    # over AskIn's 2000-character limit
    assert e.value.status == 422


def test_unreachable_api_is_reported_as_unavailable():
    c = ApiClient("http://127.0.0.1:9", session_id="s")     # port 9: nothing listens there
    with pytest.raises(ApiUnavailable):
        c.health()
    with pytest.raises(ApiUnavailable):
        c.list_documents()
