# Personal Knowledge Assistant (RAG)

Upload a document, ask questions about it, and get answers that cite the page
and section they came from.

The pipeline is written by hand rather than assembled from a framework:
structure-aware chunking, Gemini embeddings stored in Qdrant, hybrid retrieval
(dense + BM25 fused with Reciprocal Rank Fusion), a cross-encoder reranker,
query rewriting for follow-up questions, and grounded answers with numbered
citations. A FastAPI backend serves it, a Streamlit chat UI sits in front, and
`docker compose up` runs both.

## Architecture

```mermaid
flowchart LR
    subgraph client [Streamlit UI  ui/]
        UI[chat page<br/>ui/app.py] --> C[ApiClient<br/>ui/client.py]
    end

    C -- "HTTP + SSE<br/>X-Session-Id" --> API

    subgraph server [FastAPI  api/]
        API[routes<br/>api/app.py]
    end

    API --> P[pipeline.py]

    subgraph rag [rag/  the pipeline]
        P --> ING[ingest.py<br/>blocks → chunks]
        P --> RET[retrieval.py<br/>dense + BM25 → RRF]
        RET --> RR[rerank.py<br/>bge-reranker-base]
        P --> Q[query.py<br/>rewrite follow-up]
        P --> GEN[generate.py<br/>cited answer]
        ING --> EMB[embeddings.py<br/>+ cache.py]
        EMB --> ST[(store.py<br/>Qdrant)]
        RET --> ST
        Q --> LLM[llm.py<br/>Groq]
        GEN --> LLM
    end

    EMB -. gemini-embedding-001 .-> G[(Gemini API)]
    LLM -. gpt-oss-120b / 20b .-> GR[(Groq API)]
```

## What is in it

| Part | Where | What it does |
| --- | --- | --- |
| Ingestion | `rag/ingest.py` | PDF, DOCX, TXT, CSV → heading, paragraph and table blocks with page numbers → chunks that never cross a heading, keep tables whole, and carry a section path and page range. Repeated headers/footers and tables of contents are dropped. |
| Embeddings | `rag/embeddings.py`, `rag/cache.py` | Gemini `gemini-embedding-001` (768 dims). Every vector is cached in SQLite by text, so re-indexing costs no API quota. |
| Vector store | `rag/store.py` | Qdrant, local folder by default or a server via `QDRANT_URL`. One point per chunk; every query is filtered by session. |
| Retrieval | `rag/retrieval.py` | Dense top-N from Qdrant plus a hand-written BM25 (Lucene IDF, in-process inverted index), merged with Reciprocal Rank Fusion (k = 60). |
| Reranking | `rag/rerank.py` | `BAAI/bge-reranker-base` cross-encoder reorders the fused candidates. Lazy-loaded, optional. |
| Query rewriting | `rag/query.py` | Turns a follow-up ("how much memory does it save?") into a standalone question using the last turns, before retrieval. |
| Generation | `rag/generate.py`, `rag/llm.py` | Sources are numbered `[1]..[k]` as `file, p.N (Section)`; the model answers only from them and cites each claim. Streaming. |
| Evaluation | `rag/evaluate.py`, `eval/` | 40 questions on `sample.pdf`; Hit@k, Recall@k and MRR for dense, BM25, hybrid and reranked stages in one run. |
| API | `api/` | FastAPI: upload, list, delete, ask, ask/stream (Server-Sent Events). Every call is scoped by an `X-Session-Id` header. |
| UI | `ui/` | Streamlit page that talks to the API over HTTP only. The session id lives in the URL so a refresh keeps your documents. |
| Docker | `Dockerfile`, `docker-compose*.yml` | One multi-stage build, two images (`api`, `ui`), named volumes for the index and the reranker weights. |
| Tests | `tests/` | 82 pytest tests against an in-memory Qdrant, a fake embedder and a fake LLM. No network, no model download. |

### Retrieval quality

`python -m rag.evaluate` on the 45-page `sample.pdf` (53 chunks, 40 questions,
20 candidates per retriever):

| Stage | Hit@1 | Hit@5 | Recall@5 | MRR |
| --- | --- | --- | --- | --- |
| dense | 97.5 % | 100 % | 100 % | 0.988 |
| bm25 | 77.5 % | 92.5 % | 92.5 % | 0.853 |
| hybrid (RRF) | 92.5 % | 97.5 % | 97.5 % | 0.953 |
| hybrid + rerank | 92.5 % | 97.5 % | 97.5 % | 0.944 |

Full per-question report in `eval/results.md`. On this single clean document
dense search is already near-perfect; hybrid is kept for exact names and
acronyms, where BM25 wins, and the reranker (about 9 s per question on CPU) is
switchable so the trade-off can be measured per corpus.

## Run it

You need a Google AI Studio key (embeddings) and a Groq key (answers). Both
free tiers are enough.

```bash
git clone git@github.com:khushisaraswat03/rag-assistant.git
cd rag-assistant
python -m venv venv && source venv/bin/activate          # Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, skips the CUDA wheels
pip install -r requirements-dev.txt
cp .env.example .env                                      # fill in GOOGLE_API_KEY and GROQ_API_KEY
```

Two terminals:

```bash
python -m api                      # http://127.0.0.1:8000, interactive docs at /docs
streamlit run ui/app.py            # http://localhost:8501
```

Upload a document in the sidebar and ask.

### Docker

```bash
cp .env.example .env            # add GOOGLE_API_KEY and GROQ_API_KEY
docker compose up --build       # API http://localhost:8000, UI http://localhost:8501
```

The index, embedding cache and reranker weights live in named volumes, so
`docker compose down` keeps them and `down -v` wipes them. `RERANK=0` in
`.env` skips the cross-encoder. To use a Qdrant server instead of the local
folder:

```bash
docker compose -f docker-compose.yml -f docker-compose.qdrant.yml up --build
```

### Command line

```bash
python -m rag.pipeline index sample.pdf
python -m rag.pipeline search "how does chunk size affect retrieval?"
python -m rag.pipeline ask "what is QLoRA?"
python -m rag.pipeline chat                              # multi-turn
python -m rag.evaluate                                   # writes eval/results.md
python -m pytest -q                                      # 82 tests
```

### API

Every route except `/health` takes an `X-Session-Id` header.

| Method | Path | What it does |
| --- | --- | --- |
| POST | `/documents` | upload one file (`.pdf .docx .txt .md .csv`), chunk, embed, store |
| GET | `/documents` | list the session's documents |
| DELETE | `/documents/{doc_id}` | remove one |
| POST | `/ask` | `{"question", "history"?, "doc_ids"?, "k"?, "mode"?, "rerank"?}` → answer + sources |
| POST | `/ask/stream` | same request, streamed as Server-Sent Events |

```bash
curl -s -H "X-Session-Id: me" -F file=@sample.pdf localhost:8000/documents
curl -N -H "X-Session-Id: me" -H "Content-Type: application/json" \
     -d '{"question":"what is chunking?"}' localhost:8000/ask/stream
```

Environment: `QDRANT_PATH` (default `.qdrant`) or `QDRANT_URL` + `QDRANT_API_KEY`;
`RERANK=0`; `RERANKER_MODEL`; `GROQ_MODEL` / `GROQ_FAST_MODEL`;
`EMBED_CACHE_PATH`; `UPLOAD_MAX_MB` (default 25). With local Qdrant run one
worker: the folder can be opened by one process only.

## Author

Khushi Saraswat
