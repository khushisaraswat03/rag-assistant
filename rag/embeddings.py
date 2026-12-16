"""Turn text into embedding vectors using Google's Gemini embedding API.

An embedding is a list of numbers (here 768 of them) that represents the
*meaning* of a piece of text. Texts that mean similar things get vectors that
point in similar directions, even when they share no words. That is what lets
"how do I make a model use less GPU memory?" find a chunk about quantization.

Why an API instead of a local model (like sentence-transformers)?
Running a model locally pulls in torch (~2-5 GB), which made the old app too
heavy for free hosting and caused slow cold starts. Calling an API keeps the
app small; the trade-off is a network call per batch and free-tier rate limits.
"""

import os
import time

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

MODEL = "gemini-embedding-001"

# The model natively outputs 3072 numbers. It is trained (Matryoshka-style) so
# that the first N numbers are still a good embedding on their own. 768 keeps
# ~all of the quality at a quarter of the storage and search cost.
DIMENSIONS = 768

# The API accepts at most 100 texts per request. On the FREE tier, though,
# every text inside a batch counts as one "request" against a limit of
# 100 per minute, so one full batch uses up the whole minute. Batching still
# saves network round-trips, but throughput is capped at ~100 chunks/minute.
BATCH_SIZE = 100

# When rate limited, wait this long (seconds) before each retry. The free-tier
# window is one minute, so waits must add up to more than 60s to be useful.
RETRY_WAITS = [10, 20, 30, 60, 60]

# Retrieval models embed the two sides of a search differently:
# a *query* is short and asks something; a *document* is longer and states
# things. Telling the model which side a text is on (asymmetric embedding)
# measurably improves retrieval compared with embedding both the same way.
TASK_TYPES = {
    "document": "RETRIEVAL_DOCUMENT",
    "query": "RETRIEVAL_QUERY",
}

_client = None


def _get_client() -> genai.Client:
    # Created lazily so importing this module never fails just because the
    # key is missing (e.g. when running unit tests that don't call the API).
    global _client
    if _client is None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set (add it to .env)")
        _client = genai.Client(api_key=api_key)
    return _client


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1.

    Cosine similarity = dot(a, b) / (|a| * |b|). If every vector has length 1,
    the denominator is 1, so a plain dot product *is* cosine similarity.
    Google only pre-normalizes the full 3072-number output, so when we keep
    the first 768 numbers we must normalize ourselves.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid dividing by zero for an empty vector
    return vectors / norms


def _embed_batch(texts: list[str], task_type: str) -> list[list[float]]:
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIMENSIONS)
    for wait in [*RETRY_WAITS, None]:
        try:
            result = _get_client().models.embed_content(model=MODEL, contents=texts, config=config)
            return [e.values for e in result.embeddings]
        except errors.APIError as e:
            # 429 = rate limited (free tier), 5xx = temporary server problem.
            # Anything else (bad key, bad request) won't fix itself, so re-raise.
            retryable = e.code == 429 or 500 <= (e.code or 0) < 600
            if not retryable or wait is None:
                raise
            # Backoff: wait progressively longer so we outlast the quota window.
            print(f"[embeddings] API returned {e.code}, retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def embed_texts(texts: list[str], task: str, cache=None) -> np.ndarray:
    """Embed a list of texts.

    task: "document" when storing chunks, "query" when searching.
    cache: optional rag.cache.EmbeddingCache. Texts already in the cache are
           not sent to the API; new vectors are written back to it.
    Returns an array of shape (len(texts), 768), each row normalized to length 1.
    """
    if task not in TASK_TYPES:
        raise ValueError(f"task must be one of {list(TASK_TYPES)}, got {task!r}")
    if not texts:
        return np.zeros((0, DIMENSIONS), dtype=np.float32)
    task_type = TASK_TYPES[task]

    # Work out which texts still need the API. With no cache, all of them.
    keys = [cache.key(t, MODEL, DIMENSIONS, task_type) for t in texts] if cache is not None else [None] * len(texts)
    cached = cache.get_many(keys) if cache is not None else {}
    todo = [i for i, k in enumerate(keys) if k not in cached]

    fresh: dict[int, np.ndarray] = {}
    for start in range(0, len(todo), BATCH_SIZE):
        idx = todo[start:start + BATCH_SIZE]
        batch = [texts[i] for i in idx]
        vecs = normalize(np.array(_embed_batch(batch, task_type), dtype=np.float32))
        fresh.update(zip(idx, vecs))
    if cache is not None and fresh:
        cache.put_many({keys[i]: v for i, v in fresh.items()})

    rows = [cached[keys[i]] if keys[i] in cached else fresh[i] for i in range(len(texts))]
    return np.vstack(rows).astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    """Convenience wrapper: embed one search query, returns shape (768,)."""
    return embed_texts([text], task="query")[0]
