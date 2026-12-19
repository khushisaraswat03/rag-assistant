# Retrieval evaluation (2026-12-19)

40 questions, 53 chunks in scope, top-10 judged, 20 candidates per retriever, reranker `BAAI/bge-reranker-base`.

## Summary

| Stage | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR |
|---|---|---|---|---|---|
| dense | 97.5% | 100.0% | 100.0% | 100.0% | 0.988 |
| bm25 | 77.5% | 92.5% | 92.5% | 92.5% | 0.853 |
| hybrid | 92.5% | 97.5% | 97.5% | 97.5% | 0.953 |
| rerank | 92.5% | 95.0% | 97.5% | 97.5% | 0.944 |

Mean time per question: 9.65s, of which reranking 9.06s.

## By question kind (Hit@5 / MRR)

| Kind | n | dense | bm25 | hybrid | rerank |
|---|---|---|---|---|---|
| direct | 18 | 100.0% / 1.00 | 100.0% / 1.00 | 100.0% / 1.00 | 100.0% / 1.00 |
| keyword | 10 | 100.0% / 1.00 | 100.0% / 0.90 | 100.0% / 1.00 | 100.0% / 1.00 |
| paraphrase | 12 | 100.0% / 0.96 | 75.0% / 0.59 | 91.7% / 0.84 | 91.7% / 0.81 |

## Per question (position of the first relevant chunk; - = not in top-k)

| id | kind | question | dense | bm25 | hybrid | rerank |
|---|---|---|---|---|---|---|
| q01 | keyword | What is QLoRA? | 1 | 1 | 1 | 1 |
| q02 | paraphrase | How can I fine-tune a huge model on a single consumer GPU? | 1 | 1 | 1 | 1 |
| q03 | keyword | What does the KV cache store? | 1 | 1 | 1 | 1 |
| q04 | paraphrase | Why does generating each new token not recompute attention for all the earlier tokens? | 2 | 2 | 1 | 1 |
| q05 | keyword | Compare DPO with RLHF. | 1 | 1 | 1 | 1 |
| q06 | direct | What is RLHF and what are its steps? | 1 | 1 | 1 | 1 |
| q07 | keyword | Which tokenizer is used in BERT? | 1 | 2 | 1 | 1 |
| q08 | paraphrase | How does a model split the word 'unbelievable' into pieces? | 1 | 3 | 1 | 1 |
| q09 | direct | What is the difference between word embeddings and contextual embeddings? | 1 | 1 | 1 | 1 |
| q10 | paraphrase | Why would the word 'bank' get different vectors in different sentences? | 1 | 1 | 1 | 1 |
| q11 | direct | What is the context window and what does a larger one cost? | 1 | 1 | 1 | 1 |
| q12 | direct | Give examples of encoder-only, decoder-only and encoder-decoder models. | 1 | 1 | 1 | 1 |
| q13 | direct | What is perplexity and what are its limitations? | 1 | 1 | 1 | 1 |
| q14 | direct | How do temperature, top-k and top-p sampling differ? | 1 | 1 | 1 | 1 |
| q15 | paraphrase | Which generation setting should I lower to make answers more predictable and factual? | 1 | 1 | 1 | 1 |
| q16 | direct | Explain zero-shot, one-shot and few-shot learning. | 1 | 1 | 1 | 1 |
| q17 | keyword | What is chain-of-thought prompting? | 1 | 1 | 1 | 1 |
| q18 | paraphrase | The model keeps making up facts that sound real. What can I do about it? | 1 | - | 10 | - |
| q19 | direct | How does function calling let an LLM use external APIs? | 1 | 1 | 1 | 1 |
| q20 | direct | What data formats are used for fine-tuning datasets? | 1 | 1 | 1 | 1 |
| q21 | keyword | What is INT4 quantization used for? | 1 | 1 | 1 | 1 |
| q22 | paraphrase | How can I shrink a model's memory footprint at inference time? | 1 | 1 | 1 | 1 |
| q23 | direct | What metrics are used to evaluate a fine-tuned LLM? | 1 | 1 | 1 | 1 |
| q24 | paraphrase | After training on my own data the model forgot its general knowledge. Why, and how do I prevent it? | 1 | 1 | 1 | 1 |
| q25 | direct | When should I fine-tune instead of doing prompt engineering? | 1 | 1 | 1 | 1 |
| q26 | keyword | How does LoRA work? | 1 | 2 | 1 | 1 |
| q27 | direct | Compare PEFT methods such as prefix tuning and adapters. | 1 | 1 | 1 | 1 |
| q28 | keyword | What is the Lost in the Middle problem? | 1 | 1 | 1 | 1 |
| q29 | direct | What are the stages of a RAG pipeline? | 1 | 1 | 1 | 1 |
| q30 | keyword | Compare Pinecone, Weaviate, Chroma, Milvus and FAISS. | 1 | 1 | 1 | 1 |
| q31 | direct | How do chunk size and overlap affect retrieval? | 1 | 1 | 1 | 1 |
| q32 | direct | What is hybrid search and how are dense and sparse retrieval combined? | 1 | 1 | 1 | 1 |
| q33 | paraphrase | When is matching exact words better than searching by meaning? | 1 | 2 | 1 | 1 |
| q34 | direct | How is re-ranking with a cross-encoder used in RAG? | 1 | 1 | 1 | 1 |
| q35 | direct | Which metrics evaluate a RAG system? | 1 | 1 | 1 | 1 |
| q36 | paraphrase | How would you serve ten thousand people chatting with a support bot at the same time? | 1 | 10 | 2 | 4 |
| q37 | keyword | What is SSE used for in LLM apps? | 1 | 1 | 1 | 1 |
| q38 | paraphrase | How do you decide whether a request goes to a small cheap model or a big expensive one? | 1 | 6 | 2 | 2 |
| q39 | paraphrase | How do I stop my LLM API bill from exploding? | 1 | 2 | 1 | 1 |
| q40 | direct | How do you implement guardrails for LLM outputs? | 1 | 1 | 1 | 1 |
