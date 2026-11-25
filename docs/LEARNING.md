# Learning notes

Notes for each step of the rebuild: what was built, why, and the interview
questions it should prepare you for.

## Step 1: Embeddings (`rag/embeddings.py`)

### What it does
`embed_texts(texts, task)` sends text to Google's `gemini-embedding-001` model
and gets back one vector of 768 numbers per text, scaled to length 1.
`explore/compare.py` runs the old TF-IDF retrieval and the new embeddings on
the same 122 chunks of `sample.pdf` so you can see the difference.

Run it: `python -m explore.compare`

### What the comparison showed
Questions were worded differently from the PDF on purpose.

| Question (paraphrased) | TF-IDF top 3 | Embeddings top 3 |
|---|---|---|
| "Why does the chatbot confidently make things up?" (hallucination, p.17-18) | 0 / 3 relevant | 2 / 3 relevant, p.18 and p.17 at the top |
| "How do I measure whether my search returns the right passages?" (RAG evaluation, p.35-36) | 0 / 3 relevant | p.35 and p.36 (Recall@K, MRR) |
| "Run a huge model on a small GPU?" (quantization / QLoRA) | partly | all 3 on QLoRA / LoRA |
| "Mix keyword matching with vector search?" (hybrid search) | good | good |

TF-IDF does fine when the question reuses the document's words ("keyword",
"search") and fails when it doesn't ("make things up" never appears next to
"hallucination"). That is exactly the gap embeddings close.

### Key ideas to be able to explain
- **What an embedding is:** a vector where direction encodes meaning. Similar
  meaning means a small angle between vectors.
- **Why TF-IDF isn't semantic:** it only counts shared words. Its vectors are
  sparse (mostly zeros). The old README called it "dense retrieval", which was
  wrong: the old app fused two *keyword* methods.
- **Cosine similarity and normalization:** cosine = dot(a,b) / (|a|·|b|). After
  scaling every vector to length 1, a plain dot product *is* cosine. We
  normalize ourselves because Google only pre-normalizes the full 3072-number
  output.
- **Why 768 dimensions:** the model is trained Matryoshka-style, so the first
  768 of 3072 numbers still form a good embedding. That's 4x less storage and
  faster search for a small quality loss.
- **Query vs document task types:** questions and passages look different
  (short and asking vs long and stating), so the model embeds each side with a
  different setting (asymmetric retrieval). This improves matching.
- **Scores are only meaningful as a ranking:** embedding scores clustered
  around 0.65-0.74 for both right and wrong chunks. Never use a fixed cosine
  threshold without testing it; compare ranks instead.
- **API vs local model:** a local model needs torch (GBs), which was the cause of
  the old slow and failing deploys. The API keeps the app small; the costs are
  network latency, rate limits, and sending text to a third party.

### Things discovered (good interview stories)
- **Free-tier rate limit:** Gemini counts *every text in a batch* as one
  request, at 100 per minute. A 45-page PDF (122 chunks) takes about 2 minutes
  to embed. The retry logic waits 10 to 60 s on HTTP 429 so it outlasts the
  one-minute quota window. Consequence for deployment: a serverless function
  with a 60 s timeout can't embed more than ~100 chunks in one request on the
  free tier. Options: larger chunks (fewer API calls), embedding in the
  background, or a paid tier.
- **Header/footer noise:** every chunk starts with "LLM Interview Questions
  and Answers (2026) | Large Language Models" and many end with "Page N ©
  Copyright by Interviewbit". That boilerplate pollutes both keyword and
  embedding scores. Removing it is planned for the ingestion step.

### Likely interview questions
1. What's the difference between sparse and dense retrieval? Was your first
   version really hybrid?
2. Why do you normalize embeddings? What does a dot product mean after that?
3. Why use different task types for queries and documents?
4. Why 768 dimensions instead of 3072?
5. Why use an embedding API instead of running a model yourself?
6. How do you handle rate limits from the embedding provider?
