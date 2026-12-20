"""On-disk cache of embedding vectors, keyed by the text that produced them.

Why: the Gemini free tier allows ~100 embedding requests per minute and every
text in a batch counts as one. Re-indexing the same PDF after a code change
would burn two minutes of quota for vectors we already computed. With this
cache, a text that was embedded once is never sent to the API again, as long
as the model, dimension count and task type are unchanged.

Storage: one SQLite file (.cache/embeddings.sqlite). SQLite needs no server,
handles concurrent readers safely, and a single file is easy to delete when
the embedding model changes. Vectors are stored as raw float32 bytes.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(".cache") / "embeddings.sqlite"


class EmbeddingCache:
    """Safe to share between threads.

    Python's sqlite3 refuses, by default, to use a connection from a thread
    other than the one that opened it. The API opens the cache once at startup
    (event-loop thread) and uses it from the request thread pool, so the check
    is switched off and one lock serialises access instead. The lock is what
    actually makes it safe: a connection is not thread-safe on its own.
    """

    def __init__(self, path: str | Path = DEFAULT_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, dims INTEGER, vec BLOB)"
        )
        self.conn.commit()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(text: str, model: str, dims: int, task_type: str) -> str:
        # Everything that changes the output vector is part of the key, so a
        # model upgrade or a different task type can never return stale vectors.
        raw = f"{model}|{dims}|{task_type}|{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        """Return {key: vector} for every key present in the cache."""
        found: dict[str, np.ndarray] = {}
        # SQLite limits the number of bound parameters per statement, so look
        # keys up in slices of 500.
        with self._lock:
            for start in range(0, len(keys), 500):
                part = keys[start:start + 500]
                marks = ",".join("?" * len(part))
                rows = self.conn.execute(
                    f"SELECT key, dims, vec FROM vectors WHERE key IN ({marks})", part
                ).fetchall()
                for key, dims, blob in rows:
                    found[key] = np.frombuffer(blob, dtype=np.float32).reshape(dims)
            self.hits += len(found)
            self.misses += len(keys) - len(found)
        return found

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        with self._lock:
            self.conn.executemany(
                "INSERT OR REPLACE INTO vectors (key, dims, vec) VALUES (?, ?, ?)",
                [(k, int(v.shape[0]), np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()],
            )
            self.conn.commit()

    def __len__(self) -> int:
        with self._lock:
            return self.conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self.conn.close()
