"""Query rewriting: make a follow-up question searchable on its own.

In a conversation the second question is usually incomplete:

    user:      What is QLoRA?
    assistant: QLoRA fine-tunes a 4-bit quantised model with LoRA adapters ...
    user:      How much memory does it save?

"How much memory does it save?" embeds to nothing useful and shares no
keyword with the QLoRA chunk, so both retrievers miss. The fix is to ask a
small model to fold the history in: "How much GPU memory does QLoRA save
compared with full fine-tuning?" That standalone question is what gets
embedded and BM25-searched; the user's original wording is still what the
answer model is asked.

Design choices:
  - Only rewrite when there *is* history. The first question of a chat is
    passed through untouched (no model call, no latency).
  - Only the last few turns are given, trimmed, so the prompt stays small.
  - Any failure (network, empty or runaway output) falls back to the original
    question. A bad rewrite must never block retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.llm import LLM, Message

MAX_TURNS = 4            # history messages (user + assistant) shown to the rewriter
MAX_TURN_CHARS = 600     # long assistant answers are cut; the topic is in the first lines

SYSTEM = (
    "You rewrite the user's latest question so that a search engine with no access "
    "to the conversation can answer it. Replace every pronoun or reference ('it', "
    "'them', 'these', 'that one', 'the second') with the concrete names from the "
    "history. The result must not depend on the history at all. Keep the user's "
    "intent, do not answer, do not add requirements. If the question already stands "
    "on its own, return it unchanged. Reply with the question only.\n\n"
    "Example:\n"
    "History:\nuser: What metrics evaluate a RAG system?\n"
    "assistant: Retrieval uses Recall@K, MRR and NDCG; generation uses faithfulness.\n"
    "Latest question: which of them cares about rank?\n"
    "Reply: Which of the RAG evaluation metrics Recall@K, MRR and NDCG take rank into account?"
)


@dataclass
class Rewrite:
    original: str
    standalone: str     # what retrieval should search for
    rewritten: bool     # False when the original was used as-is

    @property
    def changed(self) -> bool:
        return self.rewritten and self.standalone.strip() != self.original.strip()


def _format_history(history: list[Message]) -> str:
    lines = []
    for m in history[-MAX_TURNS:]:
        text = m["content"].strip().replace("\n", " ")
        if len(text) > MAX_TURN_CHARS:
            text = text[:MAX_TURN_CHARS] + " ..."
        lines.append(f"{m['role']}: {text}")
    return "\n".join(lines)


def _clean(text: str) -> str:
    text = text.strip().strip('"').strip("'").strip()
    # Some models echo a label; drop it.
    for prefix in ("Rewritten question:", "Standalone question:", "Question:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    return text


def rewrite_query(question: str, history: list[Message] | None, llm: LLM | None) -> Rewrite:
    """Return the question to search for. See module docstring for the rules."""
    question = question.strip()
    if not history or llm is None:
        return Rewrite(question, question, rewritten=False)

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"History:\n{_format_history(history)}\n\nLatest question: {question}"},
    ]
    try:
        # The budget covers a reasoning model's hidden thinking too (see rag.llm).
        out = _clean(llm.complete(messages, temperature=0.0, max_tokens=400))
    except Exception:
        return Rewrite(question, question, rewritten=False)

    # Guard against an empty reply or a model that started answering instead.
    if not out or len(out) > 3 * len(question) + 80:
        return Rewrite(question, question, rewritten=False)
    return Rewrite(question, out, rewritten=True)
