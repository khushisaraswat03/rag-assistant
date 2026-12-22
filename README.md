# Personal Knowledge Assistant (RAG Chatbot)

A Retrieval-Augmented Generation (RAG) chatbot where you upload a document (PDF, DOCX, TXT or CSV) and ask questions about it in a normal chat interface. Instead of sending your whole file to an LLM, the app searches the document for the few passages that actually matter and sends only those along with your question, so the answers stay grounded in the file and every sentence points back to the chunk it came from.

I built this to understand how a RAG pipeline works end to end rather than just calling a library that does everything, so most of the retrieval logic (hybrid search, rank fusion, deduplication) is written out by hand.

## Features

- **Multi-format ingestion**: PDF, DOCX, TXT and CSV. PDFs are parsed with `pdfplumber`, the rest use LangChain community loaders.
- **Chunking**: text is split into 400-character chunks with 50 characters of overlap using LangChain's `RecursiveCharacterTextSplitter`. The overlap stops sentences from getting cut in half at chunk boundaries.
- **Hybrid retrieval**: two indexes are built for every document, a TF-IDF vector index in FAISS (inner product) and a BM25 keyword index. Both are searched for each query.
- **Reciprocal Rank Fusion**: the two ranked lists are merged with RRF (k = 60) instead of trying to compare scores from two different scoring systems directly. Near-duplicate chunks are filtered out, and the top 4 survivors become the context.
- **Follow-up questions**: before retrieval, a cheap LLM call rewrites your question into a standalone one using the last few messages. So "what about the second one?" gets turned into a full question that actually works as a search query.
- **Inline citations**: retrieved chunks are labelled `[Source Block 1]`, `[Source Block 2]` etc., and the model is instructed to cite the block number after each fact it states.
- **Streaming answers** in a chat UI, plus an expandable panel that shows the rewritten search query and the exact chunks that were retrieved, so you can check whether a bad answer was a retrieval problem or a generation problem.

## Tech Stack

| Component        | Tool                                          |
| ---------------- | --------------------------------------------- |
| Text extraction  | pdfplumber, LangChain community loaders       |
| Chunking         | LangChain Text Splitters                      |
| Dense retrieval  | scikit-learn TF-IDF (384 features) + FAISS    |
| Sparse retrieval | rank-bm25 (`BM25Okapi`)                       |
| Fusion           | Reciprocal Rank Fusion (written manually)     |
| Generation       | Groq API (`llama-3.1-8b-instant`)             |
| UI               | Streamlit                                     |

## How It Works

**Ingestion (runs once per uploaded file):**

```
file upload → text extraction → chunking (400 / 50)
           → TF-IDF vectors → FAISS index
           → tokenised chunks → BM25 index
```

Both indexes are kept in `st.session_state`, keyed on the filename, so asking a second question about the same file does not rebuild anything.

**Query (runs per question):**

```
question → (rewritten into a standalone question if there's chat history)
        → FAISS search + BM25 search
        → Reciprocal Rank Fusion → dedupe → top 4 chunks
        → chunks tagged as Source Blocks + question → Llama 3.1 → streamed answer with citations
```

## Getting Started

You need a Groq API key (the free tier is enough). Get one from [console.groq.com](https://console.groq.com).

```bash
git clone <repo-url>
cd <repo-folder>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, skips the CUDA wheels
pip install -r requirements-dev.txt                                   # pipeline + API, UI, test tools
```

Then add your keys: copy `.env.example` to `.env` and fill in `GOOGLE_API_KEY`
(Gemini embeddings) and `GROQ_API_KEY` (answers). `.env` is gitignored.

Run the API and the UI (two terminals):

```bash
python -m api                      # the HTTP API on http://127.0.0.1:8000
streamlit run ui/app.py            # the chat UI on http://localhost:8501
```

Open the local URL Streamlit prints, upload a document in the sidebar, and start
asking questions. The UI keeps nothing itself: it talks to the API over HTTP
(`ui/client.py`), and the session id in the URL (`?session=...`) is what scopes
your documents, so a refresh keeps them and a new tab starts clean. Set
`API_URL` if the API runs elsewhere.

The original single-process app (TF-IDF + FAISS, no API) is kept as
`explore/legacy_streamlit_app.py` (its packages: `explore/requirements-legacy.txt`).

### Run with Docker

The same two processes as two containers, built from one multi-stage
`Dockerfile` (`api` and `ui` targets) and wired by `docker-compose.yml`:

```bash
cp .env.example .env            # add GOOGLE_API_KEY and GROQ_API_KEY
docker compose up --build       # API http://localhost:8000, UI http://localhost:8501
```

- The `ui` container reaches the API as `http://api:8000` on the compose
  network and starts only after the API's health check passes.
- The index (`/data/qdrant`), the embedding cache and the downloaded reranker
  (`/models`) live in named volumes, so `docker compose down` keeps them and
  `docker compose down -v` wipes them. Set `HF_CACHE=~/.cache/huggingface` in
  `.env` to reuse models already on the host instead of downloading 1 GB.
- `RERANK=0` in `.env` leaves the cross-encoder out (about 1 GB less RAM).
- Keys are passed at run time (`env_file`), never copied into the image
  (`.dockerignore` excludes `.env` and `.streamlit/`).
- The containers run as a non-root user; the API image is CPU-only torch.

To use a Qdrant server instead of the local folder, layer the override file:

```bash
docker compose -f docker-compose.yml -f docker-compose.qdrant.yml up --build
```

It adds a `qdrant` service (dashboard at http://localhost:6333/dashboard) and
points the API at it with `QDRANT_URL`. With a server the API is no longer the
single process that owns the data, so it can run more than one worker.

A second override, `docker-compose.hostnet.yml`, runs both containers on the
host's network (Linux only). Use it when a provider answers the host but not a
container: Docker's bridge network goes out over IPv4, and on some lines Groq
only answers over IPv6.

### HTTP API

The rebuilt pipeline (`rag/`) is served by a FastAPI app in `api/`:

```bash
python -m api                      # http://127.0.0.1:8000, interactive docs at /docs
# or: uvicorn --factory api.app:create_app --reload
```

Every route except `/health` takes an `X-Session-Id` header; documents and
answers are scoped to that id.

| Method | Path                   | What it does                                              |
| ------ | ---------------------- | --------------------------------------------------------- |
| POST   | `/documents`           | upload one file (`.pdf .docx .txt .md .csv`), chunk, embed, store |
| GET    | `/documents`           | list the session's documents                              |
| DELETE | `/documents/{doc_id}`  | remove one                                                |
| POST   | `/ask`                 | `{"question", "history"?, "doc_ids"?, "k"?, "mode"?, "rerank"?}` → answer + sources |
| POST   | `/ask/stream`          | same request, answer streamed as Server-Sent Events (`token`… then `answer`) |

```bash
curl -s -H "X-Session-Id: me" -F file=@sample.pdf localhost:8000/documents
curl -s -H "X-Session-Id: me" localhost:8000/documents
curl -N -H "X-Session-Id: me" -H "Content-Type: application/json" \
     -d '{"question":"what is chunking?"}' localhost:8000/ask/stream
```

Environment: `QDRANT_PATH` (local folder, default `.qdrant`) or `QDRANT_URL` +
`QDRANT_API_KEY` for a server; `RERANK=0` to skip the cross-encoder;
`EMBED_CACHE_PATH` (default `.cache/embeddings.sqlite`); `UPLOAD_MAX_MB` (default 25). Run a single worker with local Qdrant; the
folder can be opened by one process only.

## Known Limitations

Being honest about what this does not do yet:

- **TF-IDF is not real semantic search.** The deployed app uses TF-IDF vectors for the dense side, which matches on words rather than meaning, so a question phrased completely differently from the document can retrieve poorly. I switched to TF-IDF from MiniLM embeddings to keep the memory footprint small enough for free-tier deployment. Moving back to sentence embeddings is the single biggest improvement left.
- **No reranking.** I tried a cross-encoder reranker on top of the fused results, and it did improve the ordering, but it was too heavy to keep in the deployed version. Right now the RRF ranking is final.
- **Nothing is persisted.** Both indexes live in memory and are rebuilt from scratch every session. There's no vector database, and no way to query across multiple documents at once.
- **BM25 tokenisation is very basic** (lowercase and split on spaces), so no stemming and punctuation stays attached to words.
- **PDF text only.** Tables lose their structure, and scanned PDFs return nothing because there's no OCR.
- **Answers are capped** at 300 tokens and the prompt forces paragraph-form answers, which is deliberate, but it means genuinely long answers get cut off.
- **Citations point to source blocks, not pages.** Page numbers aren't tracked during extraction, so you can see which chunk a claim came from but not where it sits in the original file.
- **No evaluation pipeline.** Retrieval and answer quality have only been checked manually. Building a small set of question/answer pairs and measuring hit rate is the next thing on my list.

## Author

Built by Khushi Saraswat while learning applied NLP and retrieval-augmented systems.
