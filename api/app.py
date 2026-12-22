"""The HTTP API: a thin FastAPI layer over rag.pipeline.

Routes (every one except /health needs an `X-Session-Id` header):

    GET    /health
    GET    /documents                 list this session's documents
    POST   /documents                 upload + index one file (multipart)
    DELETE /documents/{doc_id}
    POST   /ask                       full answer with sources, one JSON reply
    POST   /ask/stream                same, streamed as Server-Sent Events

Why "thin": everything the routes do is already in rag.pipeline
(index_file, list_documents, delete_document, ask, ask_stream). This module
only translates HTTP into those calls and back: validates input, scopes every
call to the caller's session, maps outcomes to status codes, and turns the
streaming generator into an HTTP response. Business logic stays testable
without a server, and the API stays small enough to read in one sitting.

Sessions: the client sends an opaque id in X-Session-Id and every store
operation is filtered by it (see rag.store._scope_filter). There is no login;
the id is a capability: whoever holds it sees those documents. That is the
right level for a personal assistant behind a Streamlit UI; a real multi-
tenant deployment would derive the id from an authenticated user instead.

Running:
    uvicorn --factory api.app:create_app --reload
    python -m api                                  (same, with env PORT/HOST)

The app is built by a *factory* rather than a module-level `app` so tests can
pass an in-memory store and a fake LLM, and so importing this module never
opens the on-disk Qdrant folder (local Qdrant allows one process at a time).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse

from api.schemas import AnswerOut, AskIn, DocumentOut, IndexOut
from rag.cache import DEFAULT_PATH as DEFAULT_CACHE_PATH, EmbeddingCache
from rag.generate import Answer
from rag.ingest import EXTRACTORS
from rag.llm import LLM
from rag.pipeline import ask, ask_stream, index_file
from rag.rerank import Reranker
from rag.store import VectorStore

log = logging.getLogger(__name__)

SESSION_HEADER = "X-Session-Id"
SESSION_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
ACCEPTED = tuple(sorted(EXTRACTORS))                     # .csv .docx .md .pdf .txt
UPLOAD_MAX_MB = float(os.getenv("UPLOAD_MAX_MB", "25"))
_READ_BLOCK = 1 << 20                                    # copy uploads 1 MiB at a time


# ---------------------------------------------------------------------------
# shared resources
# ---------------------------------------------------------------------------

class Resources:
    """Everything the routes share, built once per process.

    The store and the reranker are expensive (an open database, a 1 GB model
    on first use) so they must not be created per request. FastAPI has no
    built-in container for this; the idiom is to hang it on `app.state` and
    read it back through a dependency (see `resources()` below).
    """

    def __init__(self, store: VectorStore, llm: LLM, reranker: Reranker | None,
                 cache: EmbeddingCache | None):
        self.store = store
        self.llm = llm
        self.reranker = reranker
        self.cache = cache
        # Local-mode Qdrant is a plain in-process library, not a server, and
        # two threads writing at once can interleave. Uploads and deletes take
        # this lock; reads do not (a search during an upload may miss the new
        # document, which is harmless).
        self.write_lock = threading.Lock()

    def close(self) -> None:
        if self.cache is not None:
            self.cache.close()


def resources(request: Request) -> Resources:
    return request.app.state.resources


def session_id(x_session_id: str = Header(alias=SESSION_HEADER, pattern=SESSION_PATTERN,
                                          description="opaque id; all documents are scoped to it")) -> str:
    """The caller's session. A missing or malformed header is a 422 from
    FastAPI itself, so no route ever runs without a valid scope."""
    return x_session_id


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------

_DEFAULT_CACHE = object()   # sentinel: "open the usual on-disk cache" (None means "no cache")


def create_app(store: VectorStore | None = None, llm: LLM | None = None,
               cache: EmbeddingCache | None | object = _DEFAULT_CACHE,
               rerank: bool | None = None) -> FastAPI:
    """Build the application.

    Defaults come from the environment, so `create_app()` with no arguments
    is the production configuration:
        QDRANT_URL / QDRANT_API_KEY   Qdrant server (else local folder QDRANT_PATH, default .qdrant)
        RERANK=0                      skip the cross-encoder (saves ~1 GB RAM and ~9 s per question on CPU)
        EMBED_CACHE_PATH              SQLite embedding cache (default .cache/embeddings.sqlite)
        UPLOAD_MAX_MB                 upload size limit (default 25)
    Tests pass an in-memory store, a fake LLM, cache=None and rerank=False.
    """
    if rerank is None:
        rerank = os.getenv("RERANK", "1") not in ("0", "false", "no")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once at startup (and the `finally` once at shutdown). Note the
        # routes are plain `def`, so FastAPI runs them in a thread pool; every
        # shared object must therefore be safe to use from several threads.
        app.state.resources = Resources(
            store=store or VectorStore(path=os.getenv("QDRANT_PATH", ".qdrant")),
            llm=llm or LLM(),
            reranker=Reranker() if rerank else None,
            cache=(EmbeddingCache(os.getenv("EMBED_CACHE_PATH", str(DEFAULT_CACHE_PATH)))
                   if cache is _DEFAULT_CACHE else cache),
        )
        try:
            yield
        finally:
            app.state.resources.close()

    app = FastAPI(title="Personal RAG assistant", version="0.8.0", lifespan=lifespan)

    # ---------- health ----------

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "accepted_types": list(ACCEPTED)}

    # ---------- documents ----------

    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents(sid: str = Depends(session_id), r: Resources = Depends(resources)):
        return r.store.list_documents(sid)

    @app.post("/documents", response_model=IndexOut, status_code=status.HTTP_201_CREATED)
    def upload_document(file: UploadFile = File(...), sid: str = Depends(session_id),
                        r: Resources = Depends(resources)):
        """Index one file. The upload is written to a temporary directory under
        its original name (the pipeline takes the display name from the path)
        and removed again once indexed; only chunks and vectors are kept."""
        name = Path(file.filename or "").name
        suffix = Path(name).suffix.lower()
        if suffix not in EXTRACTORS:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                                f"unsupported file type {suffix or '(none)'}; accepted: {', '.join(ACCEPTED)}")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            _save_upload(file, path)
            try:
                with r.write_lock:
                    result = index_file(path, sid, r.store, cache=r.cache)
            except ValueError as e:          # the extractor could not read it
                raise HTTPException(422, str(e)) from e

        if result.chunks == 0 and not result.skipped:
            # e.g. a scanned PDF: no text layer, nothing to index
            raise HTTPException(422, f"no text could be extracted from {name}")
        return IndexOut(**asdict(result))

    @app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_document(doc_id: str, sid: str = Depends(session_id),
                        r: Resources = Depends(resources)):
        if not r.store.has_document(sid, doc_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no document {doc_id} in this session")
        with r.write_lock:
            r.store.delete_document(sid, doc_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # ---------- asking ----------

    def _options(body: AskIn, r: Resources) -> dict:
        return dict(history=[m.model_dump() for m in body.history], llm=r.llm,
                    doc_ids=body.doc_ids, k=body.k, mode=body.mode,
                    reranker=r.reranker if body.rerank else None)

    @app.post("/ask", response_model=AnswerOut)
    def ask_question(body: AskIn, sid: str = Depends(session_id), r: Resources = Depends(resources)):
        return AnswerOut.from_answer(ask(body.question, sid, r.store, **_options(body, r)))

    @app.post("/ask/stream", response_class=StreamingResponse,
              responses={200: {"content": {"text/event-stream": {}},
                               "description": "SSE: `token` events, then one `answer`, or an `error`"}})
    def ask_question_stream(body: AskIn, sid: str = Depends(session_id),
                            r: Resources = Depends(resources)):
        """Server-Sent Events. Each event is `event: <type>` + `data: <json>`:
            token   {"text": "..."}            a piece of the answer, in order
            answer  AnswerOut                  the whole answer with sources, last
            error   {"message": "..."}         something failed after streaming began
        The status line (200) is sent before the model is called, so a failure
        mid-stream cannot become a 5xx; it is reported in-band instead.
        """
        def events() -> Iterator[str]:
            try:
                for item in ask_stream(body.question, sid, r.store, **_options(body, r)):
                    if isinstance(item, Answer):
                        yield _sse("answer", AnswerOut.from_answer(item).model_dump())
                    else:
                        yield _sse("token", {"text": item})
            except Exception as e:  # noqa: BLE001  (reported to the client, see docstring)
                log.exception("ask/stream failed")
                yield _sse("error", {"message": f"{type(e).__name__}: {e}"})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _save_upload(file: UploadFile, path: Path) -> None:
    """Stream the upload to disk in blocks, enforcing the size limit as we go
    (so a 2 GB upload is cut off after 25 MB, not after it has all arrived)."""
    limit = int(UPLOAD_MAX_MB * 1024 * 1024)
    written = 0
    with open(path, "wb") as out:
        while block := file.file.read(_READ_BLOCK):
            written += len(block)
            if written > limit:
                raise HTTPException(413, f"file exceeds {UPLOAD_MAX_MB:g} MB")
            out.write(block)


def _sse(event: str, data: dict) -> str:
    """One Server-Sent Event. The blank line terminates it; json has no raw
    newlines, so `data:` is always a single line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
