# syntax=docker/dockerfile:1
# Two images from one file (a multi-stage build with named targets):
#     docker build --target api -t rag-assistant-api .
#     docker build --target ui  -t rag-assistant-ui  .
# docker-compose.yml builds both. The split keeps the UI image small: the page
# needs streamlit and httpx, not torch and the 1 GB reranker the API carries.

# ---------- base: what both images share ----------
FROM python:3.10-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
# Run as a non-root user. uid 1000 is the usual first user on a Linux host, so
# a bind-mounted model cache (HF_CACHE in docker-compose.yml) stays writable.
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /data /models \
 && chown app:app /data /models

# ---------- api: the pipeline behind FastAPI ----------
FROM base AS api
COPY requirements.txt .
# CPU-only torch first. Left to the default index, sentence-transformers'
# torch dependency resolves to the multi-GB CUDA build, useless without a GPU.
# PyPI stays as the extra index: the CPU index ships some pure-Python
# dependencies (typing_extensions) as source tarballs only, and pip prefers
# PyPI's wheel for the same version while still taking torch's "+cpu" build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
 && pip install -r requirements.txt
COPY rag/ rag/
COPY api/ api/
USER app
ENV HOST=0.0.0.0 \
    PORT=8000 \
    QDRANT_PATH=/data/qdrant \
    EMBED_CACHE_PATH=/data/cache/embeddings.sqlite \
    HF_HOME=/models
EXPOSE 8000
# The slim image has no curl; Python's urllib does the same job. The API
# starts in a few seconds (the reranker loads lazily on the first question).
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["python", "-m", "api"]

# ---------- ui: the Streamlit page ----------
FROM base AS ui
COPY requirements-ui.txt .
RUN pip install -r requirements-ui.txt
COPY ui/ ui/
USER app
ENV API_URL=http://api:8000
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
