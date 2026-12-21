"""A small HTTP client for the API in api/, used by the Streamlit page.

Why a separate module and not httpx calls inside the page: Streamlit reruns
the whole script on every click, and anything that lives in the page file is
awkward to test (importing it would execute the page). This module has no
Streamlit in it, so it can be tested against the FastAPI app in-process
(FastAPI's TestClient *is* an httpx.Client, and it is injected through the
`client` argument), and the page stays about layout only.

The UI never opens the Qdrant folder itself: local Qdrant allows one process,
and that process is the API. Everything goes over HTTP.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Iterator

import httpx

SESSION_HEADER = "X-Session-Id"

# Uploads embed every chunk (seconds to minutes for a long PDF) and the first
# reranked question loads a 1 GB model, so reads get a long timeout; connects
# stay short so a stopped API is reported in seconds, not minutes.
_TIMEOUT = httpx.Timeout(connect=5.0, read=600.0, write=60.0, pool=5.0)


@dataclass
class ApiError(Exception):
    """The API answered with an error status. `detail` is FastAPI's message
    (the `detail` field of the JSON body) when there is one."""
    status: int
    detail: str

    def __str__(self) -> str:
        return f"HTTP {self.status}: {self.detail}"


class ApiUnavailable(Exception):
    """The API could not be reached at all (not running, wrong URL)."""


class ApiClient:
    def __init__(self, base_url: str = "", session_id: str = "", client: httpx.Client | None = None):
        self.session_id = session_id
        # `client` is for tests (a TestClient already bound to the app);
        # otherwise a real connection pool to `base_url`.
        self._client = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=_TIMEOUT)

    # ---------- plumbing ----------

    @property
    def _headers(self) -> dict:
        return {SESSION_HEADER: self.session_id}

    def _request(self, method: str, path: str, **kw) -> httpx.Response:
        try:
            r = self._client.request(method, path, headers=self._headers, **kw)
        except httpx.TransportError as e:            # connection refused, DNS, timeout
            raise ApiUnavailable(str(e)) from e
        _raise_for_status(r)
        return r

    # ---------- routes ----------

    def health(self) -> dict:
        try:
            r = self._client.get("/health")
        except httpx.TransportError as e:
            raise ApiUnavailable(str(e)) from e
        _raise_for_status(r)
        return r.json()

    def list_documents(self) -> list[dict]:
        return self._request("GET", "/documents").json()

    def upload(self, filename: str, data: bytes) -> dict:
        """Index one file; returns IndexOut (doc_id, filename, chunks, skipped, seconds)."""
        return self._request("POST", "/documents", files={"file": (filename, data)}).json()

    def delete(self, doc_id: str) -> None:
        self._request("DELETE", f"/documents/{doc_id}")

    def ask(self, question: str, **options) -> dict:
        """One JSON answer (AnswerOut). `options` are AskIn fields: history,
        doc_ids, k, mode, rerank."""
        return self._request("POST", "/ask", json={"question": question, **options}).json()

    def ask_stream(self, question: str, **options) -> Iterator[tuple[str, dict]]:
        """Yield (event, data) pairs from /ask/stream: ("token", {"text"}) in
        order, then ("answer", AnswerOut) last, or ("error", {"message"}).
        An error *status* (4xx/5xx before any streaming) raises ApiError as
        the other methods do; an error *event* is yielded, because by then the
        response has already started."""
        body = {"question": question, **options}
        try:
            with self._client.stream("POST", "/ask/stream", json=body, headers=self._headers) as r:
                if r.status_code >= 400:
                    r.read()                          # the body is needed for the message
                    _raise_for_status(r)
                yield from parse_sse(r.iter_lines())
        except httpx.TransportError as e:
            raise ApiUnavailable(str(e)) from e


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    """Turn the lines of a text/event-stream body into (event, data) pairs.

    The server writes `event: <type>`, `data: <json>`, blank line. This parser
    follows the SSE rules that matter here: a blank line dispatches the event,
    `data:` lines of one event are joined with newlines, lines without a
    colon prefix we know (comments, ids) are ignored, and the event name
    defaults to "message" when absent.
    """
    event, data = None, []
    for line in lines:
        line = line.rstrip("\r\n")
        if line == "":
            if data:
                yield event or "message", json.loads("\n".join(data))
            event, data = None, []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:                                          # stream ended without the final blank line
        yield event or "message", json.loads("\n".join(data))


def _raise_for_status(r: httpx.Response) -> None:
    if r.status_code < 400:
        return
    try:
        detail = r.json().get("detail", r.text)
    except ValueError:
        detail = r.text
    if not isinstance(detail, str):                   # pydantic's 422 is a list of errors
        detail = "; ".join(f"{'.'.join(map(str, e.get('loc', [])))}: {e.get('msg')}" for e in detail) \
            if isinstance(detail, list) else json.dumps(detail)
    raise ApiError(r.status_code, detail)
