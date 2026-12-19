"""Retrieval evaluation: does the right chunk come back, and how high up?

Why evaluate retrieval on its own?
A RAG answer can only be as good as the chunks the model was shown. If the
chunk that holds the answer is not among the top-k, no prompt will fix it;
if it is there, generation usually works. So retrieval is measured separately,
with no LLM in the loop, which also makes the evaluation cheap, deterministic
and repeatable (one embedding call per question, nothing else over the
network).

The evaluation set (eval/questions.jsonl) is a list of questions about a
document, each with `gold`: one or more short snippets of text that occur in
the chunk(s) that answer it. A chunk is *relevant* if its text (or heading
breadcrumb) contains any snippet, case-insensitively. Marking relevance by
snippet rather than by chunk number keeps the set valid when the chunking
changes: re-index with a different chunk size and the same file still works.

Questions carry a `kind` so the report can show where each retriever wins:
  keyword     the answer is a name ("QLoRA", "SSE"); exact-match territory
  paraphrase  no words in common with the chunk; needs semantic search
  direct      a plain restatement of the topic; both should manage

Metrics (all computed over the top-k list of each stage, k = 10 by default):
  Hit@k       1 if any relevant chunk is in the top k, else 0. The number
              that matters for RAG: "would the answer have been in the
              prompt?". Hit@5 is the headline, because 5 chunks go to the LLM.
  Recall@k    fraction of the relevant chunks found in the top k. Equal to
              Hit@k when a question has a single relevant chunk.
  MRR         mean reciprocal rank: 1/position of the first relevant chunk,
              0 if none in the top k. Rewards putting the answer *first*.

Stages compared: dense only, BM25 only, hybrid (RRF fusion of both) and
hybrid + cross-encoder rerank. All four rankings come from one retrieve()
call, because `Retrieved` keeps the per-retriever candidate lists for exactly
this purpose, so the comparison is fair: same query embedding, same
candidates, same moment.

Usage:
    venv/bin/python -m rag.evaluate                      # all questions, with reranker
    venv/bin/python -m rag.evaluate --no-rerank --limit 10
Writes eval/results.md and eval/results.json.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

from rag.retrieval import Key, Retrieved, retrieve
from rag.store import StoredChunk, VectorStore

STAGES = ("dense", "bm25", "hybrid", "rerank")
HIT_KS = (1, 3, 5)
DEFAULT_QUESTIONS = Path("eval/questions.jsonl")

Progress = Callable[[str], None]


# ---------------------------------------------------------------------------
# The question set
# ---------------------------------------------------------------------------

@dataclass
class Question:
    id: str
    question: str
    gold: list[str]            # snippets; a chunk containing any of them is relevant
    kind: str = "direct"


def load_questions(path: str | Path = DEFAULT_QUESTIONS) -> list[Question]:
    """Read one JSON object per line. Fails loudly on a malformed set, since a
    broken question silently lowers every score."""
    questions: list[Question] = []
    seen: set[str] = set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        missing = {"id", "question", "gold"} - raw.keys()
        if missing:
            raise ValueError(f"{path}:{line_no}: missing {sorted(missing)}")
        if raw["id"] in seen:
            raise ValueError(f"{path}:{line_no}: duplicate id {raw['id']!r}")
        if not raw["gold"] or not all(isinstance(g, str) and g.strip() for g in raw["gold"]):
            raise ValueError(f"{path}:{line_no}: gold must be a non-empty list of snippets")
        seen.add(raw["id"])
        questions.append(Question(raw["id"], raw["question"], list(raw["gold"]), raw.get("kind", "direct")))
    return questions


def matches(chunk: StoredChunk, gold: list[str]) -> bool:
    """True if the chunk's breadcrumb or body contains any gold snippet.
    Case-insensitive; whitespace runs are collapsed so a line break inside
    the chunk cannot hide a match."""
    haystack = " ".join(f"{chunk.section} {chunk.text}".lower().split())
    return any(" ".join(g.lower().split()) in haystack for g in gold)


def relevant_keys(chunks: list[StoredChunk], question: Question) -> set[Key]:
    return {(c.doc_id, c.chunk_index) for c in chunks if matches(c, question.gold)}


# ---------------------------------------------------------------------------
# Metrics on one ranked list
# ---------------------------------------------------------------------------

def first_rank(ranked: list[Key], relevant: set[Key]) -> int | None:
    """1-based position of the first relevant item, or None if absent."""
    for pos, key in enumerate(ranked, start=1):
        if key in relevant:
            return pos
    return None


def hit_at(ranked: list[Key], relevant: set[Key], k: int) -> float:
    return 1.0 if any(key in relevant for key in ranked[:k]) else 0.0


def recall_at(ranked: list[Key], relevant: set[Key], k: int) -> float:
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: list[Key], relevant: set[Key]) -> float:
    rank = first_rank(ranked, relevant)
    return 0.0 if rank is None else 1.0 / rank


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class QuestionResult:
    id: str
    kind: str
    question: str
    relevant: int                                   # how many chunks count as relevant
    rank: dict[str, int | None]                     # stage -> first relevant position
    hit: dict[str, dict[int, float]]                # stage -> {k: 0/1}
    recall5: dict[str, float]                       # stage -> Recall@5
    rr: dict[str, float]                            # stage -> reciprocal rank
    seconds: float = 0.0                            # whole retrieve() call
    rerank_seconds: float = 0.0                     # of which the cross-encoder


@dataclass
class StageMetrics:
    n: int
    hit: dict[int, float]                           # k -> mean Hit@k
    recall5: float
    mrr: float


def summarise(results: list[QuestionResult], stage: str) -> StageMetrics:
    n = len(results)
    if n == 0:
        return StageMetrics(0, {k: 0.0 for k in HIT_KS}, 0.0, 0.0)
    return StageMetrics(
        n=n,
        hit={k: sum(r.hit[stage][k] for r in results) / n for k in HIT_KS},
        recall5=sum(r.recall5[stage] for r in results) / n,
        mrr=sum(r.rr[stage] for r in results) / n,
    )


@dataclass
class Report:
    stages: list[str]
    k: int
    candidates: int
    n_chunks: int
    reranker: str | None
    results: list[QuestionResult]
    summary: dict[str, StageMetrics] = field(default_factory=dict)
    by_kind: dict[str, dict[str, StageMetrics]] = field(default_factory=dict)
    mean_seconds: float = 0.0
    mean_rerank_seconds: float = 0.0
    run_date: str = field(default_factory=lambda: date.today().isoformat())

    def __post_init__(self):
        self.summary = {s: summarise(self.results, s) for s in self.stages}
        kinds = sorted({r.kind for r in self.results})
        self.by_kind = {
            kind: {s: summarise([r for r in self.results if r.kind == kind], s) for s in self.stages}
            for kind in kinds
        }
        if self.results:
            self.mean_seconds = statistics.fmean(r.seconds for r in self.results)
            self.mean_rerank_seconds = statistics.fmean(r.rerank_seconds for r in self.results)

    def misses(self, stage: str, k: int = 5) -> list[QuestionResult]:
        """Questions whose answer was not in this stage's top k."""
        return [r for r in self.results if r.hit[stage][k] == 0.0]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        pct = lambda x: f"{100 * x:.1f}%"   # noqa: E731
        lines = [
            f"# Retrieval evaluation ({self.run_date})",
            "",
            f"{len(self.results)} questions, {self.n_chunks} chunks in scope, "
            f"top-{self.k} judged, {self.candidates} candidates per retriever"
            + (f", reranker `{self.reranker}`" if self.reranker else ", no reranker")
            + ".",
            "",
            "## Summary",
            "",
            "| Stage | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR |",
            "|---|---|---|---|---|---|",
        ]
        for s in self.stages:
            m = self.summary[s]
            lines.append(f"| {s} | {pct(m.hit[1])} | {pct(m.hit[3])} | {pct(m.hit[5])} | "
                         f"{pct(m.recall5)} | {m.mrr:.3f} |")
        lines += [
            "",
            f"Mean time per question: {self.mean_seconds:.2f}s"
            + (f", of which reranking {self.mean_rerank_seconds:.2f}s" if self.reranker else "")
            + ".",
            "",
            "## By question kind (Hit@5 / MRR)",
            "",
            "| Kind | n | " + " | ".join(self.stages) + " |",
            "|---|---|" + "---|" * len(self.stages),
        ]
        for kind, per_stage in self.by_kind.items():
            n = next(iter(per_stage.values())).n
            cells = [f"{pct(per_stage[s].hit[5])} / {per_stage[s].mrr:.2f}" for s in self.stages]
            lines.append(f"| {kind} | {n} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "## Per question (position of the first relevant chunk; - = not in top-k)",
            "",
            "| id | kind | question | " + " | ".join(self.stages) + " |",
            "|---|---|---|" + "---|" * len(self.stages),
        ]
        for r in self.results:
            ranks = [str(r.rank[s]) if r.rank[s] is not None else "-" for s in self.stages]
            lines.append(f"| {r.id} | {r.kind} | {r.question} | " + " | ".join(ranks) + " |")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Running the evaluation
# ---------------------------------------------------------------------------

class _TimedReranker:
    """Wraps a Reranker so the time spent in the cross-encoder can be
    reported separately from embedding + search."""

    def __init__(self, inner):
        self.inner = inner
        self.last = 0.0

    def rerank(self, query, chunks, top_k):
        t0 = time.perf_counter()
        out = self.inner.rerank(query, chunks, top_k)
        self.last = time.perf_counter() - t0
        return out


def rankings(found: Retrieved, with_rerank: bool) -> dict[str, list[Key]]:
    """The four ranked lists hidden in one Retrieved result."""
    out = {"dense": found.dense, "bm25": found.bm25, "hybrid": found.fused}
    if with_rerank:
        out["rerank"] = [(c.doc_id, c.chunk_index) for c in found.chunks]
    return out


def score_question(q: Question, relevant: set[Key], ranked: dict[str, list[Key]], k: int,
                   seconds: float = 0.0, rerank_seconds: float = 0.0) -> QuestionResult:
    """Pure function: turn the rankings for one question into its metrics."""
    top = {s: lst[:k] for s, lst in ranked.items()}
    return QuestionResult(
        id=q.id, kind=q.kind, question=q.question, relevant=len(relevant),
        rank={s: first_rank(lst, relevant) for s, lst in top.items()},
        hit={s: {kk: hit_at(lst, relevant, kk) for kk in HIT_KS} for s, lst in top.items()},
        recall5={s: recall_at(lst, relevant, 5) for s, lst in top.items()},
        rr={s: reciprocal_rank(lst, relevant) for s, lst in top.items()},
        seconds=seconds, rerank_seconds=rerank_seconds,
    )


def evaluate(questions: list[Question], session_id: str, store: VectorStore, *,
             doc_ids: list[str] | None = None, k: int = 10, candidates: int = 20,
             reranker=None, progress: Progress | None = None) -> Report:
    """Run every question through retrieval and score all stages.

    Raises ValueError if a question matches no chunk in scope: that means
    the question set and the indexed document disagree, and a silent zero
    would be misleading.
    """
    chunks = store.get_chunks(session_id, doc_ids)
    relevant = {q.id: relevant_keys(chunks, q) for q in questions}
    unmatched = [q.id for q in questions if not relevant[q.id]]
    if unmatched:
        raise ValueError(f"no chunk in scope matches the gold of: {', '.join(unmatched)}")

    timed = _TimedReranker(reranker) if reranker is not None else None
    results: list[QuestionResult] = []
    for i, q in enumerate(questions, 1):
        t0 = time.perf_counter()
        found = retrieve(q.question, session_id, store, doc_ids=doc_ids, k=k, mode="hybrid",
                         candidates=candidates, reranker=timed)
        seconds = time.perf_counter() - t0
        r = score_question(q, relevant[q.id], rankings(found, timed is not None), k,
                           seconds=seconds, rerank_seconds=timed.last if timed else 0.0)
        results.append(r)
        if progress:
            best = r.rank.get("rerank", r.rank["hybrid"])
            progress(f"[{i}/{len(questions)}] {q.id} {q.kind:<10} rank={best if best else '-':<3} {q.question}")

    stages = [s for s in STAGES if s != "rerank" or reranker is not None]
    return Report(stages=stages, k=k, candidates=candidates, n_chunks=len(chunks),
                  reranker=getattr(reranker, "model_name", None) if reranker else None,
                  results=results)


def write_report(report: Report, out: str | Path) -> tuple[Path, Path]:
    """Write <out>.md and <out>.json. Returns both paths."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    md, js = out.with_suffix(".md"), out.with_suffix(".json")
    md.write_text(report.to_markdown(), encoding="utf-8")
    js.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return md, js


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main(argv: list[str] | None = None) -> int:
    import argparse

    from rag.rerank import Reranker

    ap = argparse.ArgumentParser(description="Score dense / BM25 / hybrid / reranked retrieval.")
    ap.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    ap.add_argument("--session", default="local")
    ap.add_argument("--qdrant", default=".qdrant")
    ap.add_argument("--doc", action="append", help="restrict to this doc_id (repeatable)")
    ap.add_argument("-k", type=int, default=10, help="judge the top-k of each stage")
    ap.add_argument("--candidates", type=int, default=20, help="top-N per retriever before fusion")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--kind", action="append", help="only questions of this kind (repeatable)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--out", default="eval/results", help="report path without extension")
    args = ap.parse_args(argv)

    questions = load_questions(args.questions)
    if args.kind:
        questions = [q for q in questions if q.kind in args.kind]
    if args.limit:
        questions = questions[:args.limit]

    store = VectorStore(path=args.qdrant)
    reranker = None if args.no_rerank else Reranker()
    report = evaluate(questions, args.session, store, doc_ids=args.doc, k=args.k,
                      candidates=args.candidates, reranker=reranker, progress=print)
    print()
    print(report.to_markdown().split("## Per question")[0])
    md, js = write_report(report, args.out)
    print(f"written {md} and {js}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
