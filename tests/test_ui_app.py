"""Tests for the Streamlit page (ui/app.py) with Streamlit's own AppTest.

AppTest runs the page script headlessly in-process and exposes its widgets,
so the page can be driven without a browser. The page's ApiClient is swapped
for one bound to the FastAPI app through TestClient, so there is no server
and no network: page -> ApiClient -> TestClient -> FastAPI -> fake LLM.

The file uploader cannot be driven by AppTest, so documents are uploaded
through the client directly and the page is re-run to list them.

Run: venv/bin/python -m pytest tests/test_ui_app.py -q
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import ui.client
from api.app import create_app
from rag.store import VectorStore
from tests.test_api import NOTES, reply
from tests.test_generate import fake_llm
from tests.test_pipeline import fake_api  # noqa: F401  (fixture)
from ui.client import ApiClient

PAGE = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")   # AppTest resolves relative paths against this file


@pytest.fixture
def page(fake_api, monkeypatch):  # noqa: F811
    app = create_app(store=VectorStore(path=":memory:"), llm=fake_llm(reply), cache=None, rerank=False)
    with TestClient(app) as c:
        # The page calls ApiClient(API_URL, session_id); give it the in-process one instead.
        monkeypatch.setattr(ui.client, "ApiClient",
                            lambda base_url, sid: ApiClient(session_id=sid, client=c))
        at = AppTest.from_file(PAGE, default_timeout=30)
        at.client = ApiClient(session_id="", client=c)       # for the test to upload with
        yield at


def session_of(at: AppTest) -> str:
    return at.session_state["session_id"]


def test_empty_state_asks_for_an_upload(page):
    at = page.run()
    assert not at.exception
    assert at.title[0].value == "Personal RAG assistant"
    assert any("Upload a document" in i.value for i in at.info)
    assert at.chat_input[0].disabled is True
    assert len(session_of(at)) == 16                         # a fresh id was generated


def test_documents_are_listed_and_a_question_is_answered_with_sources(page):
    at = page.run()
    at.client.session_id = session_of(at)                    # upload into the page's session
    at.client.upload("notes.txt", NOTES.encode())
    at = at.run()
    assert any("notes.txt" in c.label for c in at.sidebar.checkbox)
    assert at.chat_input[0].disabled is False

    at.chat_input[0].set_value("how does chunk size matter?").run()
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert "[1]" in at.chat_message[1].markdown[0].value
    assert any("Sources (1 cited of" in e.label for e in at.expander)
    msgs = at.session_state["messages"]
    assert msgs[-1]["role"] == "assistant" and msgs[-1]["sources"][0]["cited"] is True


def test_clear_chat_and_deselecting_every_document(page):
    at = page.run()
    at.client.session_id = session_of(at)
    at.client.upload("notes.txt", NOTES.encode())
    at = at.run()
    at.chat_input[0].set_value("what is MRR?").run()
    assert len(at.session_state["messages"]) == 2

    at.sidebar.button[-1].click().run()                      # "Clear chat" is the last sidebar button
    assert at.session_state["messages"] == []

    box = next(c for c in at.sidebar.checkbox if "notes.txt" in c.label)
    box.set_value(False).run()
    assert any("Select at least one document" in w.value for w in at.warning)
    assert at.chat_input[0].disabled is True
