"""Answer generation with citations.

The retrieved chunks are numbered and shown to the model as sources:

    [1] sample.pdf, p.12 (RAG > Hybrid search)
    <chunk text>

    [2] ...

and the model is told to answer *only* from them and to mark every claim
with its source number, e.g. "RRF fuses by rank, not score [2]." After the
reply the markers are parsed back, so the UI can show exactly which chunks
were used (and the evaluation step can check that the cited chunk is the
right one). Chunks the model did not cite are still returned, flagged
`cited=False`, so a reader can see what was retrieved but not used.

Grounding rules in the prompt matter more than prompt length: the model may
say it does not know, it may not invent sources, and it must cite. Keeping the
answer short keeps it checkable.

Streaming: `stream_generate` yields text pieces as they arrive and finally the
complete `Answer`. That shape suits both a terminal and the FastAPI streaming
endpoint (Day 6), which forwards the pieces and sends the sources last.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator

from rag.llm import LLM, Message
from rag.store import StoredChunk

MAX_HISTORY = 6          # prior messages passed to the answer model
MAX_ANSWER_TOKENS = 700

SYSTEM = (
    "You answer questions about the user's own documents. You are given numbered "
    "sources. Rules:\n"
    "1. Use only the sources. Do not add outside knowledge.\n"
    "2. After every sentence that states a fact, cite the source number in square "
    "brackets, like [2]. Use [1][3] when a sentence rests on several sources.\n"
    "3. If the sources do not contain the answer, say so plainly in one sentence "
    "and do not guess.\n"
    "4. Be direct and concise: a short paragraph, or a few short paragraphs for a "
    "multi-part question. Do not restate the question or mention these rules."
)

NO_SOURCES = "I couldn't find anything about that in your documents."

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")   # [2]  [1, 3]  [1][3]
_FULLWIDTH = str.maketrans("【】", "[]")              # some models emit 【2】; same meaning


@dataclass
class Source:
    n: int                   # the number shown to the model and in the answer
    chunk: StoredChunk
    cited: bool = False      # did the answer reference it?

    @property
    def citation(self) -> str:
        return self.chunk.citation


@dataclass
class Answer:
    question: str            # what the user typed
    text: str
    sources: list[Source] = field(default_factory=list)
    model: str = ""
    search_query: str = ""   # what retrieval searched for (after rewriting)

    @property
    def cited(self) -> list[Source]:
        return [s for s in self.sources if s.cited]


def build_context(chunks: list[StoredChunk]) -> str:
    """Numbered sources block. The citation line gives the model file, page
    and section, so its answer can mention them when useful."""
    parts = []
    for n, c in enumerate(chunks, start=1):
        parts.append(f"[{n}] {c.citation}\n{c.text.strip()}")
    return "\n\n".join(parts)


def extract_citations(text: str, n_sources: int) -> list[int]:
    """Source numbers the answer refers to, in order of first mention,
    ignoring numbers that do not correspond to a source."""
    seen: list[int] = []
    for group in _CITATION.findall(text.translate(_FULLWIDTH)):
        for num in re.split(r"\s*,\s*", group):
            k = int(num)
            if 1 <= k <= n_sources and k not in seen:
                seen.append(k)
    return seen


def build_messages(question: str, chunks: list[StoredChunk],
                   history: list[Message] | None = None, standalone: str | None = None) -> list[Message]:
    """standalone: the rewritten, history-free form of a follow-up question
    (rag.query). It is shown next to the user's wording so the model answers
    the resolved question ("which metrics care about rank?") rather than
    echoing the previous turn."""
    messages: list[Message] = [{"role": "system", "content": SYSTEM}]
    for m in (history or [])[-MAX_HISTORY:]:
        # Earlier answers go in without their sources: enough for the model to
        # keep the thread, without bloating the prompt.
        messages.append({"role": m["role"], "content": m["content"]})
    ask = f"Question: {question}"
    if standalone and standalone.strip() != question.strip():
        ask += f"\n(In full, given the conversation: {standalone})"
    messages.append({"role": "user", "content": f"Sources:\n\n{build_context(chunks)}\n\n{ask}"})
    return messages


def _finish(question: str, text: str, chunks: list[StoredChunk], model: str) -> Answer:
    text = text.strip().translate(_FULLWIDTH)
    cited = set(extract_citations(text, len(chunks)))
    sources = [Source(n, c, cited=n in cited) for n, c in enumerate(chunks, start=1)]
    return Answer(question=question, text=text, sources=sources, model=model)


def generate(question: str, chunks: list[StoredChunk], llm: LLM,
             history: list[Message] | None = None, *, standalone: str | None = None,
             temperature: float = 0.2) -> Answer:
    """Answer the question from the chunks. Returns the text plus the sources
    with their cited flags. No model call is made when there are no chunks."""
    if not chunks:
        return Answer(question=question, text=NO_SOURCES, model=llm.model)
    text = llm.complete(build_messages(question, chunks, history, standalone),
                        temperature=temperature, max_tokens=MAX_ANSWER_TOKENS)
    return _finish(question, text, chunks, llm.model)


def stream_generate(question: str, chunks: list[StoredChunk], llm: LLM,
                    history: list[Message] | None = None, *, standalone: str | None = None,
                    temperature: float = 0.2) -> Iterator[str | Answer]:
    """Like `generate`, but yields the answer text piece by piece, then the
    final Answer object as the last item."""
    if not chunks:
        yield NO_SOURCES
        yield Answer(question=question, text=NO_SOURCES, model=llm.model)
        return
    pieces: list[str] = []
    for piece in llm.stream(build_messages(question, chunks, history, standalone),
                            temperature=temperature, max_tokens=MAX_ANSWER_TOKENS):
        pieces.append(piece)
        yield piece
    yield _finish(question, "".join(pieces), chunks, llm.model)
