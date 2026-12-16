"""Store chunks + their embedding vectors in Qdrant, and search them.

Why a vector database at all?
The old app kept its indexes in Streamlit's memory, so they vanished when the
session ended and every upload was re-processed from scratch. The new backend
will run as serverless functions, which keep *nothing* between requests, so
the chunks and vectors must live somewhere persistent. Qdrant gives us:
  - persistence: embed a document once, search it forever
  - fast nearest-neighbour search (HNSW index) instead of comparing the query
    against every vector one by one
  - payload filters: search only *this user's* documents

Data model: one Qdrant "point" per chunk.
  vector  -> the 768-number embedding (named "dense")
  payload -> session_id, doc_id, filename, chunk_index, page, page_end,
             section, kind, text

Connection: if QDRANT_URL is set, connect to Qdrant Cloud; otherwise use
local mode, a folder on disk (.qdrant/) that behaves the same but needs no
server or account. Handy for development and tests.
"""

import os
import uuid
from dataclasses import dataclass

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from rag.embeddings import DIMENSIONS
from rag.ingest import Chunk  # the store's input type, produced by rag.ingest

load_dotenv()

COLLECTION = "chunks"
DENSE = "dense"  # name of the vector field; leaves room for a sparse/BM25 vector later
UPSERT_BATCH = 128

# Fixed namespace so the same (session, document, chunk) always maps to the
# same point id. Re-uploading a document then overwrites its points instead
# of creating duplicates (the write is idempotent).
_ID_NAMESPACE = uuid.UUID("6f1c9d2e-3b7a-4c55-9e0f-2a8d4b6c1e73")


@dataclass
class StoredChunk:
    """A chunk as it comes back out of the store."""
    text: str
    page: int | None
    filename: str
    doc_id: str
    chunk_index: int
    page_end: int | None = None
    section: str = ""           # heading breadcrumb, e.g. "RAG > 36. Chunking"
    kind: str = "paragraph"     # "paragraph" or "table"
    score: float | None = None  # similarity score, only set for search results

    @property
    def citation(self) -> str:
        """Human-readable location for the answer's citations."""
        loc = self.filename
        if self.page is not None:
            loc += f", p.{self.page}" if self.page_end in (None, self.page) else f", pp.{self.page}-{self.page_end}"
        return f"{loc} ({self.section})" if self.section else loc


def _point_id(session_id: str, doc_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, f"{session_id}:{doc_id}:{chunk_index}"))


def _match(field: str, value) -> models.FieldCondition:
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


def _scope_filter(session_id: str, doc_ids: list[str] | None = None) -> models.Filter:
    """Filter that restricts results to one session, optionally to some docs.

    This is the multi-user isolation: every read goes through this filter, so
    one visitor can never retrieve another visitor's uploaded documents.
    """
    must = [_match("session_id", session_id)]
    if doc_ids:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids)))
    return models.Filter(must=must)


def _to_stored(payload: dict, score: float | None = None) -> StoredChunk:
    return StoredChunk(
        text=payload["text"],
        page=payload.get("page"),
        filename=payload["filename"],
        doc_id=payload["doc_id"],
        chunk_index=payload["chunk_index"],
        page_end=payload.get("page_end"),
        section=payload.get("section", ""),
        kind=payload.get("kind", "paragraph"),
        score=score,
    )


class VectorStore:
    def __init__(self, url: str | None = None, api_key: str | None = None, path: str = ".qdrant"):
        url = url or os.getenv("QDRANT_URL")
        self._is_server = bool(url)
        if url:
            self.client = QdrantClient(url=url, api_key=api_key or os.getenv("QDRANT_API_KEY"))
        elif path == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(path=path)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(COLLECTION):
            return
        self.client.create_collection(
            collection_name=COLLECTION,
            vectors_config={
                # COSINE: Qdrant compares by angle. Our vectors are already
                # length 1, so this equals a dot product.
                DENSE: models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE),
            },
        )
        # Payload indexes make filtering fast (and Qdrant Cloud requires them
        # for filtered search on large collections). Local mode has no such
        # indexes and warns if asked, so only create them against a server.
        if not self._is_server:
            return
        for field, schema in (
            ("session_id", models.PayloadSchemaType.KEYWORD),
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("chunk_index", models.PayloadSchemaType.INTEGER),
        ):
            self.client.create_payload_index(COLLECTION, field_name=field, field_schema=schema)

    # ---------- writing ----------

    def add_document(self, session_id: str, doc_id: str, filename: str,
                     chunks: list[Chunk], vectors) -> int:
        """Store all chunks of one document. Returns the number stored."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        points = [
            models.PointStruct(
                id=_point_id(session_id, doc_id, i),
                vector={DENSE: [float(x) for x in vector]},
                payload={
                    "session_id": session_id,
                    "doc_id": doc_id,
                    "filename": filename,
                    "chunk_index": i,
                    "chunk_count": len(chunks),
                    "page": chunk.page,
                    "page_end": chunk.page_end,
                    "section": chunk.section,
                    "kind": chunk.kind,
                    "text": chunk.text,
                },
            )
            for i, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]
        # Send in batches so one huge request doesn't time out.
        for start in range(0, len(points), UPSERT_BATCH):
            self.client.upsert(COLLECTION, points=points[start:start + UPSERT_BATCH], wait=True)
        return len(points)

    def delete_document(self, session_id: str, doc_id: str) -> None:
        self.client.delete(
            COLLECTION,
            points_selector=models.FilterSelector(filter=_scope_filter(session_id, [doc_id])),
            wait=True,
        )

    # ---------- reading ----------

    def has_document(self, session_id: str, doc_id: str) -> bool:
        """True if this document was already stored, so we can skip re-embedding."""
        result = self.client.count(COLLECTION, count_filter=_scope_filter(session_id, [doc_id]), exact=True)
        return result.count > 0

    def search(self, query_vector, session_id: str, doc_ids: list[str] | None = None,
               limit: int = 10) -> list[StoredChunk]:
        """Dense (semantic) search: the chunks whose vectors are closest to the query."""
        response = self.client.query_points(
            COLLECTION,
            query=[float(x) for x in query_vector],
            using=DENSE,
            query_filter=_scope_filter(session_id, doc_ids),
            limit=limit,
            with_payload=True,
        )
        return [_to_stored(p.payload, p.score) for p in response.points]

    def get_chunks(self, session_id: str, doc_ids: list[str] | None = None) -> list[StoredChunk]:
        """Every chunk in scope, in document order.

        BM25 (keyword search) needs the full set of chunks to compute word
        statistics, so the retrieval step will fetch them with this.
        """
        chunks, offset = [], None
        while True:
            points, offset = self.client.scroll(
                COLLECTION,
                scroll_filter=_scope_filter(session_id, doc_ids),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            chunks.extend(_to_stored(p.payload) for p in points)
            if offset is None:
                break
        chunks.sort(key=lambda c: (c.doc_id, c.chunk_index))
        return chunks

    def list_documents(self, session_id: str) -> list[dict]:
        """One entry per stored document: doc_id, filename, chunk_count."""
        doc_filter = _scope_filter(session_id)
        doc_filter.must.append(_match("chunk_index", 0))  # the first chunk represents its document
        docs, offset = [], None
        while True:
            points, offset = self.client.scroll(
                COLLECTION, scroll_filter=doc_filter, limit=256, offset=offset,
                with_payload=["doc_id", "filename", "chunk_count"], with_vectors=False,
            )
            docs.extend(p.payload for p in points)
            if offset is None:
                break
        return sorted(docs, key=lambda d: d["filename"].lower())
