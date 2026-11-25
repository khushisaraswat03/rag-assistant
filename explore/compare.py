"""Compare the old TF-IDF retrieval with real embeddings on sample.pdf.

Run from the project root:
    python -m explore.compare

The questions below are deliberately worded *differently* from the PDF, the way
a real user would ask. TF-IDF can only match shared words; embeddings match
meaning. This script shows the difference side by side.
"""

import hashlib
from pathlib import Path

import numpy as np
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer

from rag.embeddings import embed_query, embed_texts

PDF_PATH = "sample.pdf"
TOP_K = 3
CACHE_DIR = Path(__file__).parent / ".cache"

# (question, the topic a correct answer should come from)
QUESTIONS = [
    ("How can I run a huge model on a small GPU without running out of memory?", "quantization / QLoRA"),
    ("Why does the chatbot confidently make things up, and how do I stop it?", "hallucination"),
    ("Which setting makes the generated text more random or more predictable?", "temperature / top-k / top-p"),
    ("How do I mix keyword matching with vector search?", "hybrid search"),
    ("How do I measure whether my document search is returning the right passages?", "evaluating RAG"),
]


def load_chunks() -> list[tuple[str, int]]:
    """Same chunking as the current app (400 chars, 50 overlap), but done per
    page so every chunk remembers which page it came from."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = []
    with pdfplumber.open(PDF_PATH) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            for chunk in splitter.split_text(text):
                chunks.append((chunk, page_number))
    return chunks


def preview(text: str, width: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width] + "..."


def main() -> None:
    chunks = load_chunks()
    texts = [c[0] for c in chunks]
    print(f"{len(chunks)} chunks from {PDF_PATH}\n")

    # Old approach: TF-IDF vectors (what streamlit.py does today).
    vectorizer = TfidfVectorizer(max_features=384)
    tfidf_matrix = vectorizer.fit_transform(texts)

    # New approach: one API call per 100 chunks, vectors normalized to length 1.
    # Cached on disk so re-running the script doesn't spend free-tier quota.
    cache_key = hashlib.sha256("\x00".join(texts).encode()).hexdigest()[:16]
    cache_path = CACHE_DIR / f"chunks-{cache_key}.npy"
    if cache_path.exists():
        print("Loading cached chunk embeddings...")
        chunk_vectors = np.load(cache_path)
    else:
        print("Embedding chunks with Gemini (free tier: ~100 chunks/minute)...")
        chunk_vectors = embed_texts(texts, task="document")
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(cache_path, chunk_vectors)
    print(f"Embedding matrix shape: {chunk_vectors.shape}\n")

    for question, expected_topic in QUESTIONS:
        print("=" * 100)
        print(f"Q: {question}")
        print(f"   (a good answer is about: {expected_topic})")

        # TF-IDF: rows are already L2-normalized by sklearn, so dot = cosine.
        tfidf_scores = (tfidf_matrix @ vectorizer.transform([question]).T).toarray().ravel()
        # Embeddings: both sides normalized, so dot product = cosine similarity.
        embed_scores = chunk_vectors @ embed_query(question)

        for label, scores in (("TF-IDF (old)", tfidf_scores), ("Embeddings (new)", embed_scores)):
            print(f"\n  {label}")
            for idx in np.argsort(scores)[::-1][:TOP_K]:
                text, page = chunks[idx]
                print(f"    {scores[idx]:.3f}  p.{page:<3} {preview(text)}")
        print()


if __name__ == "__main__":
    main()
