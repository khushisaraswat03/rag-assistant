"""Turn a document into structure-aware chunks.

The old app (streamlit.py) joined every page into one big string and cut it
every 400 characters. That loses three things a reader cares about:

  1. *Where* a chunk came from (page number), so answers can't cite a page.
  2. *What section* it belongs to, so "What is the context window?" can't be
     told apart from a chunk that merely mentions context windows in passing.
  3. *Tables*, which get flattened into a soup of cell text.

This module reads a file into a list of Blocks (heading / paragraph / table,
each with a page number), strips repeated headers and footers, then groups
the blocks into Chunks that never cross a heading boundary. Each chunk
carries its section breadcrumb ("LLM RAG Interview Questions > 36. Explain
chunking strategies"), its page range, and its kind.

Supported: PDF (pdfplumber), DOCX (python-docx), TXT, CSV.
"""

from __future__ import annotations

import csv
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

HEADING = "heading"
PARAGRAPH = "paragraph"
TABLE = "table"


@dataclass
class Block:
    """One structural unit of a document, before chunking."""
    kind: str                 # HEADING | PARAGRAPH | TABLE
    text: str
    page: int | None = None   # 1-based; None for formats without pages
    level: int = 0            # heading level (1 = top); 0 for non-headings


@dataclass
class Chunk:
    """A retrieval unit: what gets embedded and stored."""
    text: str                          # body text (what the LLM reads)
    section: str = ""                  # breadcrumb, e.g. "A > B"
    kind: str = PARAGRAPH              # PARAGRAPH | TABLE
    page: int | None = None            # first page the chunk touches
    page_end: int | None = None        # last page the chunk touches
    metadata: dict = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        """Text sent to the embedding model.

        Prefixing the breadcrumb means two chunks with similar wording but
        different sections get different vectors, and a question that names
        the topic ("...in hybrid search?") matches the right section.
        """
        return f"{self.section}\n{self.text}" if self.section else self.text


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

# A line is a heading when it is noticeably larger than body text. 1.15 is a
# loose ratio: 15 pt body -> 17.25 pt threshold, which catches 18.7 and 24 pt
# headings in the sample PDF while ignoring bold-but-same-size emphasis.
HEADING_SIZE_RATIO = 1.15

# Lines closer than this (in points, relative to font size) belong to the same
# paragraph; a bigger gap starts a new one.
PARAGRAPH_GAP_RATIO = 1.6

# Running headers and footers live in the top or bottom ~9% of the page
# (about 75 pt / 2.6 cm on A4).
MARGIN_FRACTION = 0.09


def _is_bold(chars) -> bool:
    return any("bold" in (c.get("fontname") or "").lower() for c in chars)


def _real_tables(page):
    """pdfplumber's table finder often returns one 'table' per page that is
    really the page border. Keep only tables with at least two columns and
    two rows whose bounding box lies inside the page."""
    keep = []
    px0, ptop, px1, pbottom = page.bbox
    for tb in page.find_tables():
        x0, top, x1, bottom = tb.bbox
        if x0 < px0 - 1 or top < ptop - 1 or x1 > px1 + 1 or bottom > pbottom + 1:
            continue
        rows = tb.extract()
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue
        keep.append((tb, rows))
    return keep


def _table_to_text(rows: list[list[str | None]]) -> str:
    """Render a table as pipe-separated rows (Markdown-like). The first row is
    treated as the header so a chunk of rows 10-20 still carries column names."""
    clean = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows]
    clean = [r for r in clean if any(r)]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]
    lines = ["| " + " | ".join(r) + " |" for r in clean]
    lines.insert(1, "|" + "---|" * width)
    return "\n".join(lines)


def _page_lines_and_tables(page):
    """Text lines (outside any real table) and the real tables of one page."""
    tables = _real_tables(page)
    # Remove table regions from the text layer so cell text is not duplicated
    # as paragraphs. A char is "in" a table when its centre point is inside
    # the table's bbox. (pdfplumber's outside_bbox() tests the whole char box,
    # which also deletes chars from a text line that merely touches the
    # table's top edge.)
    boxes = [tb.bbox for tb, _ in tables]

    def in_table(obj) -> bool:
        if obj.get("object_type") != "char":
            return False
        cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return any(x0 <= cx <= x1 and top <= cy <= bottom for x0, top, x1, bottom in boxes)

    text_page = page.filter(lambda obj: not in_table(obj)) if boxes else page
    lines = text_page.extract_text_lines(return_chars=True)
    lines.sort(key=lambda ln: ln["top"])
    return lines, tables


def _pdf_page_blocks(lines, tables, page_number: int, body_size: float,
                     skip: set[str]) -> list[Block]:
    """Group one page's lines into heading/paragraph blocks, then append its
    tables. Lines whose normalised text is in `skip` (running headers and
    footers) are dropped before grouping, so they can never be glued onto a
    neighbouring paragraph."""
    blocks: list[Block] = []
    lines = [ln for ln in lines if _normalise(ln["text"]) not in skip]

    # Group lines into paragraphs, splitting on big vertical gaps or on a
    # change between heading and body style.
    current: list[dict] = []
    current_heading = False

    def flush():
        nonlocal current
        if not current:
            return
        text = " ".join(ln["text"].strip() for ln in current).strip()
        if text:
            if current_heading:
                size = statistics.median(c["size"] for ln in current for c in ln["chars"])
                blocks.append(Block(HEADING, text, page_number, level=_level_for(size, body_size)))
            else:
                blocks.append(Block(PARAGRAPH, text, page_number))
        current = []

    for ln in lines:
        chars = ln["chars"]
        if not chars:
            continue
        size = statistics.median(c["size"] for c in chars)
        is_heading = size >= body_size * HEADING_SIZE_RATIO
        if current:
            prev = current[-1]
            gap = ln["top"] - prev["bottom"]
            style_changed = is_heading != current_heading
            if style_changed or gap > size * PARAGRAPH_GAP_RATIO or (is_heading and gap > size * 0.5):
                flush()
        current_heading = is_heading
        current.append(ln)
    flush()

    # Tables go after the text of the page they sit on. Simpler than
    # interleaving by position and good enough for citation purposes.
    for _, rows in tables:
        text = _table_to_text(rows)
        if text:
            blocks.append(Block(TABLE, text, page_number))
    return blocks


_LEVEL_SIZES: list[float] = []  # populated per document by extract_pdf


def _level_for(size: float, body_size: float) -> int:
    """Map a heading font size to a level: the largest size in the document
    is level 1, the next distinct size level 2, and so on."""
    for i, s in enumerate(_LEVEL_SIZES, start=1):
        if abs(size - s) < 0.5:
            return i
    return len(_LEVEL_SIZES) or 1


def _body_font_size(pdf) -> float:
    sizes = Counter()
    for page in pdf.pages[: min(len(pdf.pages), 20)]:
        for c in page.chars:
            sizes[round(c["size"], 1)] += 1
    return sizes.most_common(1)[0][0] if sizes else 12.0


def extract_pdf(path: str | Path) -> list[Block]:
    global _LEVEL_SIZES
    blocks: list[Block] = []
    with pdfplumber.open(str(path)) as pdf:
        body = _body_font_size(pdf)
        n_pages = len(pdf.pages)

        # Pass 1: read every page once. Collect the distinct heading sizes so
        # levels are consistent across pages (a 24 pt heading is level 1 on
        # every page), and count on how many pages each short line recurs.
        per_page = []
        heading_sizes: set[float] = set()
        seen_on: dict[str, set[int]] = {}
        for i, page in enumerate(pdf.pages, start=1):
            lines, tables = _page_lines_and_tables(page)
            per_page.append((lines, tables))
            height = page.height
            for ln in lines:
                if not ln["chars"]:
                    continue
                s = round(statistics.median(c["size"] for c in ln["chars"]), 1)
                is_heading = s >= body * HEADING_SIZE_RATIO
                if is_heading:
                    heading_sizes.add(s)
                # Only short, body-sized lines in the top or bottom margin can
                # be running headers/footers. Without the margin test, a
                # sentence that genuinely repeats in the body on many pages
                # would be stripped too; without the size test, a chapter
                # title that sits near the top edge could be.
                in_margin = ln["top"] < MARGIN_FRACTION * height or ln["bottom"] > (1 - MARGIN_FRACTION) * height
                if in_margin and not is_heading and len(ln["text"]) < 120:
                    seen_on.setdefault(_normalise(ln["text"]), set()).add(i)
        _LEVEL_SIZES = sorted(heading_sizes, reverse=True)
        skip = repeated_lines(seen_on, n_pages)

        # Pass 2: build blocks with the boilerplate lines removed.
        for i, (lines, tables) in enumerate(per_page, start=1):
            blocks.extend(_pdf_page_blocks(lines, tables, i, body, skip))
    return blocks


# ---------------------------------------------------------------------------
# Header / footer removal
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    # Digits are dropped so "Page 3" and "Page 17" look identical.
    return re.sub(r"\s+", " ", re.sub(r"\d+", "", text)).strip().lower()


def repeated_lines(seen_on: dict[str, set[int]], n_pages: int, min_fraction: float = 0.4) -> set[str]:
    """Normalised line texts that recur on at least `min_fraction` of pages:
    running headers, footers, page numbers. Documents under 3 pages have no
    reliable notion of 'recurring', so nothing is stripped."""
    if n_pages < 3:
        return set()
    threshold = max(2, min_fraction * n_pages)
    return {k for k, pages in seen_on.items() if k and len(pages) >= threshold}


# ---------------------------------------------------------------------------
# DOCX / TXT / CSV
# ---------------------------------------------------------------------------

def extract_docx(path: str | Path) -> list[Block]:
    """Walk the document body in order so tables keep their place between
    paragraphs. Heading level comes from the paragraph style name."""
    import docx  # python-docx; imported lazily so PDF-only use needs no docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    blocks: list[Block] = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "") if para.style is not None else ""
            m = re.match(r"heading\s*(\d+)", style, re.I)
            if m:
                blocks.append(Block(HEADING, text, level=int(m.group(1))))
            elif style.lower() == "title":
                blocks.append(Block(HEADING, text, level=1))
            else:
                blocks.append(Block(PARAGRAPH, text))
        elif tag == "tbl":
            table = Table(child, document)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            text = _table_to_text(rows)
            if text:
                blocks.append(Block(TABLE, text))
    return blocks


def extract_txt(path: str | Path) -> list[Block]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    blocks = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        # A short line with no terminal punctuation, followed by more text,
        # is treated as a heading ("Introduction", "2. Methods").
        if len(para) < 80 and not para.endswith((".", ",", ";", ":")) and para[:1].isupper():
            blocks.append(Block(HEADING, para, level=1))
        else:
            blocks.append(Block(PARAGRAPH, para))
    return blocks


def extract_csv(path: str | Path) -> list[Block]:
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.reader(f))
    text = _table_to_text(rows)
    return [Block(TABLE, text)] if text else []


EXTRACTORS = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".txt": extract_txt,
    ".md": extract_txt,
    ".csv": extract_csv,
}


def extract(path: str | Path) -> list[Block]:
    suffix = Path(path).suffix.lower()
    if suffix not in EXTRACTORS:
        raise ValueError(f"unsupported file type: {suffix}")
    return EXTRACTORS[suffix](path)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text) if s]


def _split_long_text(text: str, max_chars: int, overlap_sentences: int) -> list[str]:
    """Split one oversized paragraph on sentence boundaries, repeating the
    last `overlap_sentences` sentences at the start of the next piece so a
    fact that straddles the cut is whole in at least one chunk."""
    sentences = _split_sentences(text)
    pieces, current = [], []
    for s in sentences:
        if current and len(" ".join(current)) + len(s) + 1 > max_chars:
            pieces.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(s)
        # A single sentence longer than max_chars is hard-cut as a last resort.
        while len(" ".join(current)) > max_chars and len(current) == 1:
            s_long = current[0]
            pieces.append(s_long[:max_chars])
            current = [s_long[max_chars:]]
    if current:
        pieces.append(" ".join(current))
    return [p for p in pieces if p.strip()]


def _split_table(text: str, max_chars: int) -> list[str]:
    """Split a long table by rows, repeating the header and separator rows."""
    lines = text.split("\n")
    if len(text) <= max_chars or len(lines) < 4:
        return [text]
    header, body = lines[:2], lines[2:]
    pieces, current = [], []
    for row in body:
        if current and len("\n".join(header + current + [row])) > max_chars:
            pieces.append("\n".join(header + current))
            current = []
        current.append(row)
    if current:
        pieces.append("\n".join(header + current))
    return pieces


# Top-level headings whose content is navigation, not knowledge. A table of
# contents names every topic once, so it sits near *every* query in embedding
# space and even a cross-encoder rates it well when the question text appears
# in it verbatim. Dropping it at ingestion beats fighting it at retrieval.
SKIP_SECTIONS = frozenset({"contents", "table of contents", "index"})


def _is_navigation(section: str, skip: frozenset[str]) -> bool:
    top = section.split(" > ", 1)[0].strip().rstrip(":").lower()
    return top in skip


def chunk_blocks(blocks: list[Block], max_chars: int = 1200, min_chars: int = 200,
                 overlap_sentences: int = 1, skip_sections: frozenset[str] = SKIP_SECTIONS) -> list[Chunk]:
    """Group blocks into chunks.

    Rules:
      - A heading closes the current chunk and updates the breadcrumb.
      - Paragraphs under one heading are packed together up to max_chars.
      - A table is always its own chunk (split by rows if too long).
      - Tiny trailing chunks (< min_chars) are merged into the previous chunk
        of the same section so we don't store near-empty vectors.
      - Chunks whose top-level heading is in skip_sections (a table of
        contents) are dropped.
    """
    chunks: list[Chunk] = []
    crumbs: list[tuple[int, str]] = []    # (level, title) stack
    buf: list[Block] = []

    def breadcrumb() -> str:
        return " > ".join(t for _, t in crumbs)

    def flush():
        nonlocal buf
        if not buf:
            return
        text = "\n".join(b.text for b in buf)
        pages = [b.page for b in buf if b.page is not None]
        p0, p1 = (min(pages), max(pages)) if pages else (None, None)
        section = breadcrumb()
        if len(text) <= max_chars:
            pieces = [text]
        else:
            pieces = _split_long_text(text, max_chars, overlap_sentences)
        for piece in pieces:
            chunks.append(Chunk(piece, section=section, kind=PARAGRAPH, page=p0, page_end=p1))
        buf = []

    for b in blocks:
        if b.kind == HEADING:
            flush()
            # Pop crumbs at the same or deeper level, then push this one.
            while crumbs and crumbs[-1][0] >= b.level:
                crumbs.pop()
            crumbs.append((b.level, b.text))
        elif b.kind == TABLE:
            flush()
            for piece in _split_table(b.text, max_chars):
                chunks.append(Chunk(piece, section=breadcrumb(), kind=TABLE, page=b.page, page_end=b.page))
        else:
            if buf and len("\n".join(x.text for x in buf)) + len(b.text) + 1 > max_chars:
                flush()
            buf.append(b)
    flush()

    chunks = [c for c in chunks if not _is_navigation(c.section, skip_sections)]

    # Merge tiny chunks into their predecessor when they share a section.
    merged: list[Chunk] = []
    for c in chunks:
        prev = merged[-1] if merged else None
        if (prev is not None and c.kind == PARAGRAPH and prev.kind == PARAGRAPH
                and c.section == prev.section and len(c.text) < min_chars
                and len(prev.text) + len(c.text) + 1 <= max_chars):
            prev.text = prev.text + "\n" + c.text
            prev.page_end = c.page_end if c.page_end is not None else prev.page_end
        else:
            merged.append(c)
    return merged


def ingest_file(path: str | Path, **chunk_kwargs) -> list[Chunk]:
    """File -> structure-aware chunks. The one function the pipeline calls."""
    return chunk_blocks(extract(path), **chunk_kwargs)


# ---------------------------------------------------------------------------
# CLI: python -m rag.ingest sample.pdf --show 5
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Inspect how a file is chunked.")
    ap.add_argument("path")
    ap.add_argument("--show", type=int, default=5, help="print the first N chunks")
    ap.add_argument("--max-chars", type=int, default=1200)
    args = ap.parse_args()

    result = ingest_file(args.path, max_chars=args.max_chars)
    kinds = Counter(c.kind for c in result)
    lengths = [len(c.text) for c in result]
    print(f"{len(result)} chunks  {dict(kinds)}  "
          f"chars min/median/max = {min(lengths)}/{int(statistics.median(lengths))}/{max(lengths)}")
    for c in result[: args.show]:
        print(f"\n--- [{c.kind}] p.{c.page}-{c.page_end}  section: {c.section!r}")
        print(c.text[:400] + ("..." if len(c.text) > 400 else ""))
