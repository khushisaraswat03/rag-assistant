"""The ingestion pipeline: file -> chunks -> vectors -> Qdrant.

This is the one place that knows about all three lower modules:

    rag.ingest      file -> list[Chunk]          (structure-aware chunking)
    rag.embeddings  list[str] -> vectors         (Gemini API, cached)
    rag.store       chunks + vectors -> Qdrant   (persistent, filterable)

Keeping the glue here means each lower module can be tested on its own, and
the API layer (FastAPI, later) only ever calls `index_file`, `search`,
`list_documents` and `delete_document`.

Identity: a document's id is a hash of its bytes. The same file uploaded
twice, or under a different name, is recognised and not embedded again. An
edited file gets a new id and is indexed as a new document.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rag.cache import EmbeddingCache
from rag.embeddings import BATCH_SIZE, embed_texts
from rag.generate import Answer, generate, stream_generate
from rag.ingest import Chunk, ingest_file
from rag.llm import FAST_MODEL, LLM, Message
from rag.query import rewrite_query
from rag.rerank import Reranker
from rag.retrieval import MODES, Retrieved, retrieve
from rag.store import StoredChunk, VectorStore

Progress = Callable[[str], None]   # called with a short status line


@dataclass
class IndexResult:
    doc_id: str
    filename: str
    chunks: int                 # number of chunks stored (0 when skipped)
    skipped: bool = False       # True if the document was already indexed
    seconds: float = 0.0


def doc_id_for(path: str | Path) -> str:
    """Content hash of the file, shortened to 16 hex chars (64 bits).

    Content, not filename: "report (1).pdf" and "report.pdf" with the same
    bytes are one document. 64 bits is plenty for a personal collection.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def embed_chunks(chunks: list[Chunk], cache: EmbeddingCache | None = None,
                 progress: Progress | None = None):
    """Embed chunk.embed_text (breadcrumb + body) for every chunk, batch by
    batch, reporting progress. Returns an array of shape (n, DIMENSIONS)."""
    import numpy as np

    texts = [c.embed_text for c in chunks]
    parts = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        parts.append(embed_texts(batch, task="document", cache=cache))
        if progress:
            progress(f"embedded {min(start + BATCH_SIZE, len(texts))}/{len(texts)} chunks")
    return np.vstack(parts) if parts else np.zeros((0, 0))


def index_file(path: str | Path, session_id: str, store: VectorStore,
               cache: EmbeddingCache | None = None, force: bool = False,
               progress: Progress | None = None, **chunk_kwargs) -> IndexResult:
    """Index one file for one session. Idempotent: a document that is already
    stored is skipped unless `force=True`, in which case it is re-indexed
    (old points are deleted first so a change in chunking leaves no orphans).
    """
    path = Path(path)
    t0 = time.perf_counter()
    doc_id = doc_id_for(path)
    filename = path.name

    if store.has_document(session_id, doc_id):
        if not force:
            return IndexResult(doc_id, filename, 0, skipped=True, seconds=time.perf_counter() - t0)
        store.delete_document(session_id, doc_id)

    chunks = ingest_file(path, **chunk_kwargs)
    if progress:
        progress(f"{filename}: {len(chunks)} chunks")
    if not chunks:
        return IndexResult(doc_id, filename, 0, seconds=time.perf_counter() - t0)

    vectors = embed_chunks(chunks, cache=cache, progress=progress)
    stored = store.add_document(session_id, doc_id, filename, chunks, vectors)
    return IndexResult(doc_id, filename, stored, seconds=time.perf_counter() - t0)


def search(query: str, session_id: str, store: VectorStore,
           doc_ids: list[str] | None = None, limit: int = 5, mode: str = "hybrid",
           reranker: Reranker | None = None, candidates: int = 20) -> list[StoredChunk]:
    """Top chunks for a question: hybrid (dense + BM25, RRF-fused) by default,
    reranked by a cross-encoder when one is passed. See rag.retrieval."""
    return retrieve(query, session_id, store, doc_ids=doc_ids, k=limit, mode=mode,
                    candidates=candidates, reranker=reranker).chunks


# ---------------------------------------------------------------------------
# Question answering: rewrite -> retrieve -> generate
# ---------------------------------------------------------------------------

def _prepare(question: str, session_id: str, store: VectorStore, history, llm: LLM,
             doc_ids, k, mode, candidates, reranker) -> tuple[str, Retrieved]:
    """The two steps before generation, shared by ask() and ask_stream().
    The rewriter uses the fast model; the answer uses `llm` itself."""
    rw = rewrite_query(question, history, llm.with_model(FAST_MODEL))
    found = retrieve(rw.standalone, session_id, store, doc_ids=doc_ids, k=k, mode=mode,
                     candidates=candidates, reranker=reranker)
    return rw.standalone, found


def ask(question: str, session_id: str, store: VectorStore, *,
        history: list[Message] | None = None, llm: LLM | None = None,
        doc_ids: list[str] | None = None, k: int = 5, mode: str = "hybrid",
        candidates: int = 20, reranker: Reranker | None = None) -> Answer:
    """Answer a question from the session's documents, with citations.

    history: earlier chat messages ({"role", "content"}), used to turn a
             follow-up into a standalone search query and to keep the thread.
    """
    llm = llm or LLM()
    search_query, found = _prepare(question, session_id, store, history, llm,
                                   doc_ids, k, mode, candidates, reranker)
    answer = generate(question, found.chunks, llm, history, standalone=search_query)
    answer.search_query = search_query
    return answer


def ask_stream(question: str, session_id: str, store: VectorStore, *,
               history: list[Message] | None = None, llm: LLM | None = None,
               doc_ids: list[str] | None = None, k: int = 5, mode: str = "hybrid",
               candidates: int = 20, reranker: Reranker | None = None):
    """Same as ask(), but yields text pieces as they arrive and the final
    Answer (with sources) as the last item."""
    llm = llm or LLM()
    search_query, found = _prepare(question, session_id, store, history, llm,
                                   doc_ids, k, mode, candidates, reranker)
    for item in stream_generate(question, found.chunks, llm, history, standalone=search_query):
        if isinstance(item, Answer):
            item.search_query = search_query
        yield item


# ---------------------------------------------------------------------------
# CLI
#   python -m rag.pipeline index sample.pdf
#   python -m rag.pipeline list
#   python -m rag.pipeline search "how does chunk size affect retrieval?"
#   python -m rag.pipeline ask "what is QLoRA?"
#   python -m rag.pipeline chat            (multi-turn, remembers the thread)
#   python -m rag.pipeline delete <doc_id>
# ---------------------------------------------------------------------------

def _print_sources(answer: Answer) -> None:
    print("\nsources:")
    for s in answer.sources:
        mark = "*" if s.cited else " "
        print(f" {mark}[{s.n}] {s.citation}")
    if answer.search_query and answer.search_query != answer.question:
        print(f"\nsearched for: {answer.search_query}")


def _stream_to_terminal(gen) -> Answer:
    answer = None
    for item in gen:
        if isinstance(item, Answer):
            answer = item
        else:
            print(item, end="", flush=True)
    print()
    return answer

def _main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Index files into Qdrant and search them.")
    ap.add_argument("--session", default="local", help="session/user scope (default: local)")
    ap.add_argument("--qdrant", default=".qdrant", help="local Qdrant folder, or ':memory:'")
    ap.add_argument("--no-cache", action="store_true", help="do not use the embedding cache")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="chunk, embed and store one or more files")
    p.add_argument("paths", nargs="+")
    p.add_argument("--force", action="store_true", help="re-index even if already stored")
    p.add_argument("--max-chars", type=int, default=1200)

    sub.add_parser("list", help="documents stored for this session")

    p = sub.add_parser("delete", help="remove a document by doc_id")
    p.add_argument("doc_id")

    p = sub.add_parser("search", help="search the session's documents")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--doc", action="append", help="restrict to this doc_id (repeatable)")
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("--candidates", type=int, default=20, help="top-N per retriever before fusion")
    p.add_argument("--no-rerank", action="store_true", help="return the fused order, skip the cross-encoder")

    for name, help_ in (("ask", "answer one question with citations"),
                        ("chat", "interactive multi-turn session")):
        p = sub.add_parser(name, help=help_)
        if name == "ask":
            p.add_argument("question")
        p.add_argument("-k", type=int, default=5)
        p.add_argument("--doc", action="append", help="restrict to this doc_id (repeatable)")
        p.add_argument("--mode", choices=MODES, default="hybrid")
        p.add_argument("--no-rerank", action="store_true")
        p.add_argument("--model", default=None, help="Groq model for answers (default: GROQ_MODEL)")

    args = ap.parse_args(argv)
    store = VectorStore(path=args.qdrant)
    cache = None if args.no_cache else EmbeddingCache()

    if args.cmd == "index":
        for path in args.paths:
            r = index_file(path, args.session, store, cache=cache, force=args.force,
                           progress=lambda s: print(f"  {s}"), max_chars=args.max_chars)
            state = "already indexed, skipped" if r.skipped else f"{r.chunks} chunks stored"
            print(f"{r.filename}  doc_id={r.doc_id}  {state}  ({r.seconds:.1f}s)")
        if cache:
            print(f"embedding cache: {cache.hits} hits, {cache.misses} misses, {len(cache)} vectors on disk")

    elif args.cmd == "list":
        docs = store.list_documents(args.session)
        if not docs:
            print("no documents")
        for d in docs:
            print(f"{d['doc_id']}  {d['chunk_count']:4d} chunks  {d['filename']}")

    elif args.cmd == "delete":
        store.delete_document(args.session, args.doc_id)
        print(f"deleted {args.doc_id}")

    elif args.cmd == "search":
        t0 = time.perf_counter()
        result = retrieve(args.query, args.session, store, doc_ids=args.doc, k=args.k,
                          mode=args.mode, candidates=args.candidates,
                          reranker=None if args.no_rerank else Reranker())
        stage = "fused" if args.no_rerank else "reranked"
        print(f"{args.mode}, {len(result.fused)} candidates, {stage}  ({time.perf_counter() - t0:.1f}s)")
        for i, h in enumerate(result.chunks, 1):
            via = "+".join(result.found_by.get((h.doc_id, h.chunk_index), []))
            print(f"\n[{i}] score={h.score:.3f}  via={via}  {h.citation}")
            print(h.text[:300] + ("..." if len(h.text) > 300 else ""))

    elif args.cmd in ("ask", "chat"):
        llm = LLM(model=args.model)
        reranker = None if args.no_rerank else Reranker()
        opts = dict(llm=llm, doc_ids=args.doc, k=args.k, mode=args.mode, reranker=reranker)
        history: list[Message] = []
        questions = [args.question] if args.cmd == "ask" else iter(lambda: input("\nyou> ").strip(), "exit")
        for q in questions:
            if not q:
                continue
            t0 = time.perf_counter()
            answer = _stream_to_terminal(ask_stream(q, args.session, store, history=history, **opts))
            _print_sources(answer)
            print(f"({time.perf_counter() - t0:.1f}s, {answer.model})")
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer.text}]
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
