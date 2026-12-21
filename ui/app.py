"""The Streamlit page: a chat over the HTTP API in api/.

Run the API first, then the page (two processes, two terminals):

    venv/bin/python -m api                       # http://127.0.0.1:8000
    venv/bin/streamlit run ui/app.py             # http://localhost:8501

The page keeps no documents and no index of its own. It holds a session id,
the chat history and the user's retrieval settings in st.session_state, and
everything else is a request to the API through ui.client.ApiClient.

How Streamlit runs this file: top to bottom, again on every interaction. So
the code is written as "render the current state", with state kept in
st.session_state (survives reruns) and the session id also in the URL query
string (survives a browser refresh, which clears st.session_state).
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import streamlit as st

# `streamlit run ui/app.py` puts ui/ on sys.path, not the repository root, so
# the package import below needs the root added by hand.
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ui.client import ApiClient, ApiError, ApiUnavailable  # noqa: E402

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
MODES = ("hybrid", "dense", "bm25")
HISTORY_TURNS = 10            # messages sent back as history (AskIn allows 20)


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------

def session_id() -> str:
    """One id per browser tab, kept in the URL (?session=...) so a refresh
    sees the same documents. The API validates it against [A-Za-z0-9_-]{1,64}."""
    sid = st.query_params.get("session") or st.session_state.get("session_id")
    if not sid:
        sid = uuid.uuid4().hex[:16]
    st.session_state.session_id = sid
    st.query_params["session"] = sid
    return sid


def client() -> ApiClient:
    if "client" not in st.session_state:
        st.session_state.client = ApiClient(API_URL, session_id())
    return st.session_state.client


def init_state() -> None:
    st.session_state.setdefault("messages", [])      # {"role", "content", "sources"?, "search_query"?}
    st.session_state.setdefault("indexed", set())     # file_ids already sent, so reruns do not re-upload
    st.session_state.setdefault("selected", None)     # doc_ids to search; None = all


def history_for_api() -> list[dict]:
    """The previous turns, as AskIn.history wants them: role and content only,
    the most recent ones, each clipped to the schema's 8000 characters."""
    msgs = st.session_state.messages[:-1]             # the question just asked is sent separately
    return [{"role": m["role"], "content": m["content"][:8000]} for m in msgs[-HISTORY_TURNS:]]


# ---------------------------------------------------------------------------
# sidebar: documents and settings
# ---------------------------------------------------------------------------

def sidebar(api: ApiClient, accepted: list[str]) -> dict:
    with st.sidebar:
        st.markdown("### Documents")
        uploaded = st.file_uploader("Add a document", type=[t.lstrip(".") for t in accepted],
                                    accept_multiple_files=True, label_visibility="collapsed")
        for f in uploaded or []:
            if f.file_id in st.session_state.indexed:
                continue                              # Streamlit re-runs; this file was already sent
            with st.spinner(f"Indexing {f.name}…"):
                try:
                    out = api.upload(f.name, f.getvalue())
                except ApiError as e:
                    st.error(f"{f.name}: {e.detail}")
                    st.session_state.indexed.add(f.file_id)   # do not retry on every rerun
                    continue
            st.session_state.indexed.add(f.file_id)
            if out["skipped"]:
                st.info(f"{f.name} was already indexed.")
            else:
                st.success(f"{f.name}: {out['chunks']} chunks in {out['seconds']:.1f} s")

        docs = api.list_documents()
        if not docs:
            st.caption("No documents yet. Upload one to start.")
        selected = []
        for d in docs:
            col1, col2 = st.columns([5, 1])
            checked = col1.checkbox(f"{d['filename']}  ·  {d['chunk_count']} chunks",
                                    value=True, key=f"sel_{d['doc_id']}")
            if checked:
                selected.append(d["doc_id"])
            if col2.button("✕", key=f"del_{d['doc_id']}", help="Delete this document"):
                api.delete(d["doc_id"])
                st.rerun()

        st.markdown("### Retrieval")
        mode = st.selectbox("Mode", MODES, index=0,
                            help="hybrid = dense + BM25 fused with RRF; dense = embeddings only; bm25 = keywords only")
        k = st.slider("Chunks sent to the model (k)", 1, 20, 5)
        rerank = st.toggle("Rerank with the cross-encoder", value=True,
                           help="Slower (~9 s on CPU) but reorders the candidates by a model that reads query and chunk together")

        st.markdown("---")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        st.caption(f"API: {API_URL}  ·  session `{st.session_state.session_id}`")

    # None means "all documents" to the API; an empty list would search nothing.
    doc_ids = selected if docs and len(selected) < len(docs) else None
    return dict(doc_ids=doc_ids, k=k, mode=mode, rerank=rerank, any_docs=bool(docs),
                none_selected=bool(docs) and not selected)


# ---------------------------------------------------------------------------
# main: chat
# ---------------------------------------------------------------------------

def render_sources(msg: dict) -> None:
    sources = msg.get("sources") or []
    if not sources:
        return
    cited = [s for s in sources if s["cited"]]
    label = f"Sources ({len(cited)} cited of {len(sources)} retrieved)"
    with st.expander(label):
        if msg.get("search_query") and msg["search_query"] != msg.get("question"):
            st.caption(f"Searched for: *{msg['search_query']}*")
        for s in sources:
            head = f"**[{s['n']}] {s['citation']}**" if s["cited"] else f"[{s['n']}] {s['citation']}"
            st.markdown(head)
            st.caption(s["text"][:600] + ("…" if len(s["text"]) > 600 else ""))


def render_history() -> None:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_sources(m)


def answer(api: ApiClient, question: str, opts: dict) -> None:
    """Stream the reply into the page, then store it with its sources."""
    final: dict = {}

    def tokens():
        for event, data in api.ask_stream(question, history=history_for_api(),
                                          doc_ids=opts["doc_ids"], k=opts["k"],
                                          mode=opts["mode"], rerank=opts["rerank"]):
            if event == "token":
                yield data["text"]
            elif event == "answer":
                final.update(data)
            elif event == "error":
                final["error"] = data["message"]

    with st.chat_message("assistant"):
        try:
            text = st.write_stream(tokens())
        except ApiError as e:
            st.error(str(e))
            st.session_state.messages.pop()          # drop the question; nothing was answered
            return
        except ApiUnavailable as e:
            st.error(f"The API is not reachable: {e}")
            st.session_state.messages.pop()
            return
        text = text if isinstance(text, str) else "".join(text)
        if "error" in final and not text:
            # Nothing was answered (e.g. the model provider is down): report it
            # and drop the question so the user can simply ask again.
            st.error(f"The answer failed: {final['error']}")
            st.session_state.messages.pop()
            return
        if "error" in final:
            st.warning(f"The answer was cut short: {final['error']}")
        msg = {"role": "assistant", "content": text,
               "sources": final.get("sources", []), "search_query": final.get("search_query"),
               "question": question}
        render_sources(msg)
    st.session_state.messages.append(msg)


def main() -> None:
    st.set_page_config(page_title="Personal RAG assistant", page_icon="📚", layout="wide")
    init_state()
    api = client()

    try:
        health = api.health()
    except ApiUnavailable:
        st.error(f"The API is not running at {API_URL}. Start it with `python -m api` and reload.")
        st.stop()

    opts = sidebar(api, health["accepted_types"])

    st.title("Personal RAG assistant")
    st.caption("Ask questions about your documents. Answers cite their sources as [n].")
    render_history()

    if not opts["any_docs"]:
        st.info("Upload a document in the sidebar to begin.")
    elif opts["none_selected"]:
        st.warning("Select at least one document in the sidebar.")

    if question := st.chat_input("Ask something about your documents…",
                                 disabled=not opts["any_docs"] or opts["none_selected"]):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        answer(api, question, opts)


main()
