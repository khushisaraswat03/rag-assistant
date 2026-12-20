"""Request and response shapes of the HTTP API.

Why a separate layer of models when rag.* already has dataclasses?
The dataclasses are the pipeline's internal types; they hold what the code
needs (StoredChunk inside Source, a Retrieved with debug lists, ...). The API
promises a *contract* to clients: flat JSON, validated on the way in,
documented in /docs on the way out. Keeping the two apart means the pipeline
can change its internals without breaking every client, and a client can
never send something the pipeline did not expect (pydantic rejects it with a
422 before any of our code runs).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from rag.generate import Answer

Mode = Literal["hybrid", "dense", "bm25"]          # mirrors rag.retrieval.MODES


# ---------------------------------------------------------------------------
# documents
# ---------------------------------------------------------------------------

class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int


class IndexOut(BaseModel):
    """What POST /documents returns. `skipped` is True when the same bytes were
    already indexed for this session (the content hash matched), in which
    case nothing was embedded and `chunks` is 0."""
    doc_id: str
    filename: str
    chunks: int
    skipped: bool
    seconds: float


# ---------------------------------------------------------------------------
# asking
# ---------------------------------------------------------------------------

class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)
    doc_ids: list[str] | None = Field(default=None, max_length=50)
    k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "hybrid"
    rerank: bool = True


class SourceOut(BaseModel):
    n: int                       # the [n] the answer cites
    cited: bool
    doc_id: str
    chunk_index: int
    filename: str
    page: int | None
    page_end: int | None
    section: str
    citation: str                # "file.pdf, p.3 (Section)" ready to display
    text: str
    score: float | None


class AnswerOut(BaseModel):
    question: str
    text: str
    search_query: str            # what retrieval searched for (after rewriting)
    model: str
    sources: list[SourceOut]

    @classmethod
    def from_answer(cls, a: Answer) -> "AnswerOut":
        return cls(
            question=a.question,
            text=a.text,
            search_query=a.search_query or a.question,
            model=a.model,
            sources=[
                SourceOut(
                    n=s.n, cited=s.cited, doc_id=s.chunk.doc_id, chunk_index=s.chunk.chunk_index,
                    filename=s.chunk.filename, page=s.chunk.page, page_end=s.chunk.page_end,
                    section=s.chunk.section, citation=s.citation, text=s.chunk.text,
                    score=s.chunk.score,
                )
                for s in a.sources
            ],
        )
