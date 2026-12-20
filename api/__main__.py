"""`python -m api`: run the API with uvicorn.

One worker only: local-mode Qdrant is a folder locked by a single process.
To scale out, point QDRANT_URL at a Qdrant server and raise --workers.
"""

import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run("api.app:create_app", factory=True,
                host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")),
                reload=os.getenv("RELOAD", "0") == "1")
