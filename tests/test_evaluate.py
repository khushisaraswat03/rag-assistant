"""Tests for rag.evaluate: gold matching, the metrics, the question set, and
an end-to-end run on a fake corpus (fake embeddings, fake reranker).

Run: venv/bin/python -m pytest tests/ -q
"""

import json
from pathlib import Path

import pytest

from rag import evaluate as ev
from rag.ingest import ingest_file
from rag.rerank import Reranker
from rag.store import StoredChunk

from tests.test_pipeline import fake_api, store  # noqa: F401  (fixtures)
from tests.test_retrieval import corpus  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parent.parent


def _chunk(i, text, section=""):
    return StoredChunk(text=text, page=1, filename="f.txt", doc_id="d", chunk_index=i, section=section)


# ---------------------------------------------------------------------------
# gold matching
# ---------------------------------------------------------------------------

def test_matches_is_case_insensitive_and_ignores_line_breaks():
    c = _chunk(0, "QLoRA enhances\nLoRA by applying quantization.", section="28. What is QLoRA?")
    assert ev.matches(c, ["qlora enhances lora"])          # case + newline inside the snippet
    assert ev.matches(c, ["what is qlora"])                 # the breadcrumb counts too
    assert not ev.matches(c, ["prefix tuning"])
    assert ev.matches(c, ["nope", "quantization"])          # any snippet is enough


# ---------------------------------------------------------------------------
# metrics on hand-made rankings
# ---------------------------------------------------------------------------

def test_rank_hit_recall_and_reciprocal_rank():
    rel = {("d", 3), ("d", 7)}
    ranked = [("d", 1), ("d", 3), ("d", 9), ("d", 7)]
    assert ev.first_rank(ranked, rel) == 2
    assert ev.first_rank([("d", 1)], rel) is None
    assert ev.hit_at(ranked, rel, 1) == 0.0 and ev.hit_at(ranked, rel, 2) == 1.0
    assert ev.recall_at(ranked, rel, 3) == 0.5             # one of two relevant in the top 3
    assert ev.recall_at(ranked, rel, 4) == 1.0
    assert ev.recall_at(ranked, set(), 4) == 0.0
    assert ev.reciprocal_rank(ranked, rel) == 0.5
    assert ev.reciprocal_rank([], rel) == 0.0


def test_score_question_truncates_to_k_and_summary_averages():
    q = ev.Question("q1", "x", ["x"], kind="keyword")
    rel = {("d", 5)}
    # The answer sits at position 6: inside the list, but outside top-k=5.
    ranked = {"dense": [("d", i) for i in range(6)], "bm25": [("d", 5)]}
    r = ev.score_question(q, rel, ranked, k=5)
    assert r.rank == {"dense": None, "bm25": 1}
    assert r.hit["dense"][5] == 0.0 and r.hit["bm25"][1] == 1.0
    assert r.rr == {"dense": 0.0, "bm25": 1.0}

    r2 = ev.score_question(q, rel, {"dense": [("d", 0), ("d", 5)], "bm25": []}, k=5)
    m = ev.summarise([r, r2], "dense")
    assert m.n == 2 and m.hit[5] == 0.5 and m.hit[1] == 0.0
    assert m.mrr == pytest.approx((0.0 + 0.5) / 2)
    assert ev.summarise([], "dense").n == 0


# ---------------------------------------------------------------------------
# loading the question file
# ---------------------------------------------------------------------------

def test_load_questions_rejects_bad_sets(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"id": "a", "question": "?", "gold": ["x"]}\n\n{"id": "a", "question": "?", "gold": ["y"]}\n')
    with pytest.raises(ValueError, match="duplicate id"):
        ev.load_questions(p)
    p.write_text('{"id": "a", "question": "?"}\n')
    with pytest.raises(ValueError, match="missing"):
        ev.load_questions(p)
    p.write_text('{"id": "a", "question": "?", "gold": []}\n')
    with pytest.raises(ValueError, match="gold"):
        ev.load_questions(p)
    p.write_text('{"id": "a", "question": "?", "gold": ["x"]}\n')
    assert ev.load_questions(p)[0].kind == "direct"       # default kind


def test_question_set_matches_sample_pdf_chunks():
    """The shipped question set must agree with the shipped document: every
    question has at least one relevant chunk and none is so vague that it
    matches half the file. Chunked locally, nothing is embedded."""
    questions = ev.load_questions(ROOT / "eval" / "questions.jsonl")
    assert 30 <= len(questions) <= 40
    assert {q.kind for q in questions} <= {"keyword", "paraphrase", "direct"}

    chunks = ingest_file(ROOT / "sample.pdf", max_chars=1200)
    stored = [StoredChunk(text=c.text, page=c.page, filename="sample.pdf", doc_id="s",
                          chunk_index=i, section=c.section) for i, c in enumerate(chunks)]
    counts = {q.id: len(ev.relevant_keys(stored, q)) for q in questions}
    assert all(1 <= n <= 3 for n in counts.values()), counts


# ---------------------------------------------------------------------------
# end to end on the fake corpus
# ---------------------------------------------------------------------------

def test_evaluate_end_to_end_with_fakes(corpus, tmp_path):  # noqa: F811
    store, _, _ = corpus
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(json.dumps(q) for q in [
        # BM25 finds the literal word; the fake embedder cannot.
        {"id": "k1", "kind": "keyword", "question": "QLoRA", "gold": ["4-bit"]},
        # Dense lands here via the fake embedder's 12-char prefix; BM25 too (shared word).
        {"id": "d1", "kind": "direct", "question": "Evaluation\nRecall", "gold": ["gold chunk"]},
    ]))
    questions = ev.load_questions(p)
    # A reranker that knows the answers: scores a candidate 1 if it is relevant.
    def scorer(query, texts):
        wanted = next(q.gold for q in questions if q.question == query)
        return [1.0 if any(s in t for s in wanted) else 0.0 for t in texts]

    seen = []
    report = ev.evaluate(questions, "s1", store, k=5, candidates=5,
                         reranker=Reranker(scorer=scorer), progress=seen.append)

    assert report.stages == ["dense", "bm25", "hybrid", "rerank"]
    assert report.n_chunks == 3 and len(seen) == 2
    k1, d1 = report.results
    assert k1.rank["bm25"] == 1 and k1.rank["dense"] != 1   # the fake embedder cannot know the word
    assert k1.rank["hybrid"] is not None                    # fusion keeps BM25's find
    assert k1.rank["rerank"] == 1
    assert d1.rank["dense"] == 1 and d1.rank["bm25"] == 1
    assert report.summary["rerank"].hit[1] == 1.0           # the reranker puts both first
    assert report.summary["dense"].hit[1] == 0.5 and report.summary["bm25"].hit[1] == 1.0
    assert report.by_kind["keyword"]["bm25"].mrr == 1.0
    assert report.by_kind["keyword"]["dense"].mrr == pytest.approx(1 / k1.rank["dense"])
    assert report.mean_rerank_seconds > 0.0
    assert [r.id for r in report.misses("dense", 1)] == ["k1"]

    md = report.to_markdown()
    assert "| rerank | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |" in md
    assert f"| k1 | keyword | QLoRA | {k1.rank['dense']} | 1 |" in md
    json.dumps(report.to_dict())                           # serialisable as-is

    md_path, js_path = ev.write_report(report, tmp_path / "out" / "results")
    assert md_path.read_text() == md and json.loads(js_path.read_text())["k"] == 5


def test_evaluate_refuses_question_with_no_relevant_chunk(corpus):  # noqa: F811
    store, _, _ = corpus
    q = ev.Question("zz", "anything", ["text that is in no chunk"])
    with pytest.raises(ValueError, match="zz"):
        ev.evaluate([q], "s1", store, k=5)


def test_evaluate_without_reranker_reports_three_stages(corpus):  # noqa: F811
    store, _, _ = corpus
    q = ev.Question("k1", "QLoRA", ["4-bit"], kind="keyword")
    report = ev.evaluate([q], "s1", store, k=5)
    assert report.stages == ["dense", "bm25", "hybrid"] and report.reranker is None
    assert "rerank" not in report.results[0].rank
    assert "no reranker" in report.to_markdown()
