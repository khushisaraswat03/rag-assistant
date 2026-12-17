"""Tests for rag.ingest: structure-aware chunking.

Run: venv/bin/python -m pytest tests/ -q
"""

import csv
from pathlib import Path

import pytest

from rag.ingest import (
    HEADING, PARAGRAPH, TABLE, Block, chunk_blocks, extract, ingest_file,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF = ROOT / "sample.pdf"


# ---------------------------------------------------------------------------
# Fixtures: small files generated on the fly so tests don't depend on
# binary files checked into the repo.
# ---------------------------------------------------------------------------

@pytest.fixture
def docx_file(tmp_path):
    import docx

    d = docx.Document()
    d.add_heading("Project Report", level=1)
    d.add_paragraph("This report describes the system. It has two parts.")
    d.add_heading("Results", level=2)
    d.add_paragraph("The model reached 0.87 Dice on the validation split.")
    table = d.add_table(rows=3, cols=2)
    for row, (k, v) in zip(table.rows, [("Metric", "Value"), ("Dice", "0.87"), ("IoU", "0.78")]):
        row.cells[0].text, row.cells[1].text = k, v
    d.add_heading("Discussion", level=2)
    d.add_paragraph("Preprocessing mattered more than augmentation.")
    path = tmp_path / "report.docx"
    d.save(path)
    return path


@pytest.fixture
def pdf_with_table(tmp_path):
    """Three pages: a repeated header/footer, one heading, body text, one table."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

    path = tmp_path / "tbl.pdf"
    styles = getSampleStyleSheet()

    def header_footer(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.drawString(72, A4[1] - 40, "Annual Report 2026 | Acme Corp")
        canvas.drawString(72, 30, f"Page {doc.page}")

    story = []
    for i in range(3):
        story.append(Paragraph(f"Section {i + 1} Overview", styles["Heading1"]))
        story.append(Paragraph("Body text sentence one. " * 8, styles["BodyText"]))
        if i == 1:
            t = Table([["Region", "Revenue"], ["North", "120"], ["South", "95"]])
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
            story.append(t)
        if i < 2:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4).build(
        story, onFirstPage=header_footer, onLaterPages=header_footer)
    return path


# ---------------------------------------------------------------------------
# chunk_blocks: pure logic, no files
# ---------------------------------------------------------------------------

def test_heading_sets_breadcrumb_and_closes_chunk():
    blocks = [
        Block(HEADING, "Intro", level=1),
        Block(PARAGRAPH, "a" * 100, page=1),
        Block(HEADING, "Methods", level=1),
        Block(HEADING, "Data", level=2),
        Block(PARAGRAPH, "b" * 100, page=2),
    ]
    chunks = chunk_blocks(blocks, max_chars=1000, min_chars=0)
    assert [c.section for c in chunks] == ["Intro", "Methods > Data"]
    assert [c.page for c in chunks] == [1, 2]


def test_table_of_contents_is_dropped():
    blocks = [
        Block(HEADING, "Contents", level=1), Block(HEADING, "Part A", level=2),
        Block(PARAGRAPH, "1. Intro .... 3\n2. Methods .... 7", page=2),
        Block(HEADING, "Intro", level=1), Block(PARAGRAPH, "Real text.", page=3),
    ]
    chunks = chunk_blocks(blocks, min_chars=0)
    assert [c.section for c in chunks] == ["Intro"]
    kept = chunk_blocks(blocks, min_chars=0, skip_sections=frozenset())
    assert [c.section for c in kept] == ["Contents > Part A", "Intro"]


def test_sibling_heading_replaces_crumb_at_same_level():
    blocks = [
        Block(HEADING, "A", level=1), Block(HEADING, "A1", level=2), Block(PARAGRAPH, "x" * 50),
        Block(HEADING, "A2", level=2), Block(PARAGRAPH, "y" * 50),
    ]
    chunks = chunk_blocks(blocks, min_chars=0)
    assert [c.section for c in chunks] == ["A > A1", "A > A2"]


def test_paragraphs_pack_up_to_max_chars_then_split():
    blocks = [Block(PARAGRAPH, "p" * 300, page=i) for i in range(1, 6)]
    chunks = chunk_blocks(blocks, max_chars=700, min_chars=0)
    assert all(len(c.text) <= 700 for c in chunks)
    assert len(chunks) == 3  # 300+300 | 300+300 | 300
    assert (chunks[0].page, chunks[0].page_end) == (1, 2)


def test_long_paragraph_splits_on_sentences_with_overlap():
    sentences = [f"Sentence number {i} ends here." for i in range(40)]
    blocks = [Block(PARAGRAPH, " ".join(sentences))]
    chunks = chunk_blocks(blocks, max_chars=200, min_chars=0, overlap_sentences=1)
    assert all(len(c.text) <= 200 for c in chunks)
    # The last sentence of chunk k reappears at the start of chunk k+1.
    for a, b in zip(chunks, chunks[1:]):
        last = a.text.rsplit(". ", 1)[-1].rstrip(".")
        assert b.text.startswith(last)


def test_table_is_its_own_chunk_and_long_tables_repeat_header():
    header = "| Name | Value |\n|---|---|"
    rows = "\n".join(f"| item{i} | {i} |" for i in range(60))
    blocks = [Block(HEADING, "Data", level=1), Block(PARAGRAPH, "intro"), Block(TABLE, header + "\n" + rows)]
    chunks = chunk_blocks(blocks, max_chars=300, min_chars=0)
    tables = [c for c in chunks if c.kind == TABLE]
    assert len(tables) > 1
    assert all(c.text.startswith(header) for c in tables)
    assert all(c.section == "Data" for c in tables)
    assert chunks[0].kind == PARAGRAPH and chunks[0].text == "intro"


def test_tiny_trailing_chunk_merges_into_previous():
    blocks = [Block(PARAGRAPH, "a" * 500), Block(PARAGRAPH, "b" * 500), Block(PARAGRAPH, "c" * 20)]
    chunks = chunk_blocks(blocks, max_chars=600, min_chars=100)
    assert len(chunks) == 2
    assert chunks[1].text.endswith("c" * 20)


# ---------------------------------------------------------------------------
# Extractors on real files
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample.pdf not present")
def test_sample_pdf_headings_pages_and_no_boilerplate():
    chunks = ingest_file(SAMPLE_PDF)
    assert len(chunks) > 40
    assert all(c.page is not None for c in chunks)
    # Each numbered interview question became its own section.
    sections = {c.section for c in chunks}
    assert any(s.endswith("36. Explain chunking strategies for RAG. How do chunk size and overlap affect retrieval?")
               for s in sections)
    # Running header/footer were stripped from body pages.
    leaks = [c for c in chunks if c.page != 1 and "Copyright by Interviewbit" in c.text]
    assert leaks == []
    assert all(len(c.text) <= 1200 for c in chunks)


def test_docx_headings_tables_and_order(docx_file):
    blocks = extract(docx_file)
    kinds = [b.kind for b in blocks]
    assert kinds == [HEADING, PARAGRAPH, HEADING, PARAGRAPH, TABLE, HEADING, PARAGRAPH]
    assert blocks[0].level == 1 and blocks[2].level == 2

    chunks = ingest_file(docx_file, min_chars=0)
    table = next(c for c in chunks if c.kind == TABLE)
    assert table.section == "Project Report > Results"
    assert "| Dice | 0.87 |" in table.text
    assert all(c.page is None for c in chunks)
    assert chunks[-1].section == "Project Report > Discussion"


def test_pdf_real_table_detected_and_boilerplate_removed(pdf_with_table):
    chunks = ingest_file(pdf_with_table, min_chars=0)
    tables = [c for c in chunks if c.kind == TABLE]
    assert len(tables) == 1
    assert tables[0].page == 2
    assert "| North | 120 |" in tables[0].text
    # Table cell text must not be duplicated into a paragraph chunk.
    assert not any("North" in c.text for c in chunks if c.kind == PARAGRAPH)
    # Headings from the Heading1 style were picked up by font size.
    assert any(c.section == "Section 2 Overview" for c in chunks)
    # Header/footer repeated on all 3 pages is gone.
    assert not any("Acme Corp" in c.text or c.text.startswith("Page ") for c in chunks)


def test_txt_and_csv(tmp_path):
    txt = tmp_path / "notes.txt"
    txt.write_text("Introduction\n\nFirst paragraph here. Second sentence.\n\nMethods\n\nWe did things.")
    chunks = ingest_file(txt, min_chars=0)
    assert [c.section for c in chunks] == ["Introduction", "Methods"]

    csv_path = tmp_path / "data.csv"
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows([["id", "name"], [1, "ann"], [2, "bob"]])
    chunks = ingest_file(csv_path)
    assert len(chunks) == 1 and chunks[0].kind == TABLE
    assert chunks[0].text.splitlines()[0] == "| id | name |"


def test_unsupported_extension(tmp_path):
    p = tmp_path / "x.xyz"
    p.write_text("hi")
    with pytest.raises(ValueError):
        extract(p)


def test_embed_text_prefixes_section():
    from rag.ingest import Chunk
    assert Chunk("body", section="A > B").embed_text == "A > B\nbody"
    assert Chunk("body").embed_text == "body"
