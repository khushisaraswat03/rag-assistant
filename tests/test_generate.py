"""Tests for rag.llm (key lookup, fakes), rag.query (rewriting) and
rag.generate (cited answers), plus pipeline.ask end to end.

No network: the LLM gets a `complete` function instead of the Groq client,
embeddings use the deterministic fake from tests/test_pipeline.py.

Run: venv/bin/python -m pytest tests/ -q
"""

import pytest

from rag import generate as gen
from rag import pipeline, query
from rag.generate import Answer, build_context, extract_citations, stream_generate
from rag.llm import LLM, find_api_key
from rag.query import rewrite_query
from rag.store import StoredChunk

from tests.test_pipeline import fake_api, store  # noqa: F401  (fixtures)
from tests.test_retrieval import corpus  # noqa: F401


def _chunk(i, text, section="", page=1, filename="f.pdf"):
    return StoredChunk(text=text, page=page, filename=filename, doc_id="d", chunk_index=i, section=section)


def fake_llm(reply, log=None, model="fake-model"):
    """An LLM whose complete() returns `reply` (a string, or a function of the
    messages) and records every call in `log`."""
    def complete(messages, **options):
        if log is not None:
            log.append(messages)
        return reply(messages) if callable(reply) else reply
    return LLM(model=model, complete=complete)


# ---------------------------------------------------------------------------
# rag.llm
# ---------------------------------------------------------------------------

def test_find_api_key_prefers_env_then_secrets_file(monkeypatch, tmp_path):
    secrets = tmp_path / "secrets.toml"
    secrets.write_text('OTHER = "x"\nGROQ_API_KEY = "from-file"\n')
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert find_api_key(secrets) == "from-file"
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    assert find_api_key(secrets) == "from-env"
    monkeypatch.delenv("GROQ_API_KEY")
    assert find_api_key(tmp_path / "missing.toml") is None


def test_stream_falls_back_to_complete_and_with_model_keeps_fake():
    llm = fake_llm("hello")
    assert list(llm.stream([{"role": "user", "content": "hi"}])) == ["hello"]
    fast = llm.with_model("small")
    assert fast.model == "small" and fast.complete([]) == "hello"


# ---------------------------------------------------------------------------
# rag.query
# ---------------------------------------------------------------------------

def test_rewrite_passes_first_question_through_without_calling_model():
    log = []
    rw = rewrite_query("What is QLoRA?", [], fake_llm("SHOULD NOT BE USED", log))
    assert rw.standalone == "What is QLoRA?" and not rw.rewritten and not rw.changed
    assert log == []
    assert rewrite_query("x", [{"role": "user", "content": "y"}], None).standalone == "x"


def test_rewrite_uses_history_and_cleans_reply():
    log = []
    history = [{"role": "user", "content": "What is QLoRA?"},
               {"role": "assistant", "content": "QLoRA fine-tunes a 4-bit model with LoRA adapters. " * 40}]
    rw = rewrite_query("how much memory does it save?", history,
                       fake_llm('"Standalone question: How much memory does QLoRA save?"', log))
    assert rw.standalone == "How much memory does QLoRA save?" and rw.changed
    prompt = log[0][-1]["content"]
    assert "What is QLoRA?" in prompt and "how much memory does it save?" in prompt
    assert "..." in prompt and len(prompt) < 1500        # long assistant turn was trimmed


def test_rewrite_falls_back_on_error_empty_or_runaway_reply():
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]

    def boom(messages, **kw):
        raise RuntimeError("network down")

    assert rewrite_query("and it?", history, LLM(complete=boom)).standalone == "and it?"
    assert rewrite_query("and it?", history, fake_llm("   ")).standalone == "and it?"
    assert rewrite_query("and it?", history, fake_llm("A" * 500)).standalone == "and it?"


# ---------------------------------------------------------------------------
# rag.generate
# ---------------------------------------------------------------------------

def test_build_context_numbers_sources_with_citations():
    ctx = build_context([_chunk(0, "Alpha.", section="Intro", page=2),
                         _chunk(1, "  Beta.  ", page=3, filename="g.pdf")])
    assert ctx == "[1] f.pdf, p.2 (Intro)\nAlpha.\n\n[2] g.pdf, p.3\nBeta."


def test_extract_citations_handles_forms_and_ignores_out_of_range():
    assert extract_citations("A [2]. B [1, 3] and again [2]. C [9].", 3) == [2, 1, 3]
    assert extract_citations("[1][3]", 3) == [1, 3]
    assert extract_citations("fullwidth 【2】 too", 3) == [2]
    assert extract_citations("no citations", 3) == []


def test_standalone_question_is_shown_to_the_answer_model_and_brackets_normalised():
    log = []
    llm = fake_llm("Rank-aware metrics are MRR and NDCG 【1】.", log)
    a = gen.generate("which of them cares about rank?", [_chunk(0, "MRR and NDCG reward rank.")], llm,
                     standalone="Which RAG evaluation metrics care about rank?")
    assert log[0][-1]["content"].endswith(
        "Question: which of them cares about rank?\n(In full, given the conversation: Which RAG evaluation metrics care about rank?)")
    assert a.text.endswith("[1].") and a.sources[0].cited
    gen.generate("q", [_chunk(0, "x")], fake_llm("x", log), standalone="q")   # identical -> no extra line
    assert log[1][-1]["content"].endswith("Question: q")


def test_generate_marks_cited_sources_and_passes_history():
    log = []
    chunks = [_chunk(0, "Chunk size controls context."), _chunk(1, "QLoRA quantizes to 4-bit.")]
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
    llm = fake_llm("QLoRA quantizes the model to 4-bit [2]. Unknown [7].", log)
    a = llm_answer = gen.generate("what is QLoRA?", chunks, llm, history)
    assert isinstance(a, Answer) and a.text.startswith("QLoRA")
    assert [s.cited for s in a.sources] == [False, True]
    assert [s.n for s in a.cited] == [2] and a.model == "fake-model"
    msgs = log[0]
    assert msgs[0]["role"] == "system" and msgs[1]["content"] == "earlier"
    assert msgs[-1]["content"].endswith("Question: what is QLoRA?")
    assert "[2] f.pdf, p.1\nQLoRA quantizes to 4-bit." in msgs[-1]["content"]
    assert llm_answer.search_query == ""


def test_generate_without_chunks_does_not_call_model():
    log = []
    a = gen.generate("anything", [], fake_llm("x", log))
    assert a.text == gen.NO_SOURCES and a.sources == [] and log == []


def test_stream_generate_yields_pieces_then_answer():
    def streamer(messages, **kw):
        yield "Chunk size "
        yield "matters [1]."

    llm = LLM(model="m", stream=streamer)
    items = list(stream_generate("q", [_chunk(0, "Chunk size controls context.")], llm))
    assert items[:2] == ["Chunk size ", "matters [1]."]
    assert isinstance(items[-1], Answer) and items[-1].text == "Chunk size matters [1]."
    assert items[-1].sources[0].cited


# ---------------------------------------------------------------------------
# pipeline.ask: rewrite -> retrieve -> generate
# ---------------------------------------------------------------------------

def test_ask_rewrites_follow_up_retrieves_and_cites(corpus):  # noqa: F811
    store, doc_a, _ = corpus
    calls = []

    def reply(messages):
        calls.append(messages[0]["content"][:30])
        if messages[0]["content"].startswith("You rewrite"):
            return "QLoRA"                       # the rewriter resolves "it"
        return "It quantizes the base model to 4-bit [1]."

    history = [{"role": "user", "content": "tell me about QLoRA"},
               {"role": "assistant", "content": "QLoRA is a fine-tuning method."}]
    a = pipeline.ask("what does it quantize?", "s1", store, history=history,
                     llm=fake_llm(reply), mode="bm25", k=2)
    assert a.search_query == "QLoRA" and a.question == "what does it quantize?"
    assert a.cited[0].chunk.section == "Fine-tuning" and a.cited[0].chunk.doc_id == doc_a
    assert len(calls) == 2                       # one rewrite call, one answer call

    first = pipeline.ask("QLoRA", "s1", store, llm=fake_llm(reply), mode="bm25")
    assert first.search_query == "QLoRA" and len(calls) == 3   # no history -> no rewrite call

    streamed = list(pipeline.ask_stream("QLoRA", "s1", store, llm=fake_llm(reply), mode="bm25"))
    assert isinstance(streamed[-1], Answer) and streamed[-1].search_query == "QLoRA"
    assert "".join(streamed[:-1]) == streamed[-1].text


def test_ask_with_no_matching_documents_returns_no_sources(corpus):  # noqa: F811
    store, _, _ = corpus
    a = pipeline.ask("QLoRA", "empty-session", store, llm=fake_llm("never"), mode="bm25")
    assert a.text == gen.NO_SOURCES and a.sources == []
