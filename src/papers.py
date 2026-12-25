"""Turn paper PDFs into sections and chunks, keeping the section name and page number for citations.

A PDF has no "sections", only text drawn at positions in fonts. Headings are found from three clues:
a larger or bold font than the body text, a short line, and numbering like "3" or "3.2" (or a known
name such as "Abstract" or "Conclusion"). Everything after "References" is dropped: the reference list
would match many searches without answering anything.

Run it with:  uv run python -m src.papers     (writes data/chunks.jsonl)
"""

import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
DATA = LAB / "data"
KNOWN = {"abstract", "introduction", "related work", "background", "method", "methods", "methodology",
         "experiments", "results", "discussion", "conclusion", "conclusions", "limitations", "appendix",
         "evaluation", "analysis", "future work", "acknowledgments", "acknowledgements"}  # fmt: skip
END = {"references", "bibliography", "reference"}
NUMBERED = re.compile(
    r"^(?:\d+(?:\.\d+){0,2}\.?|[A-H](?:\.\d+)?\.?|[IVX]+\.)\s+[A-Z]"
)  # "3 Method", "A.1 Data"
CHUNK_WORDS = 300  # about 400 tokens
OVERLAP_WORDS = 50


@dataclass
class Chunk:
    paper: str  # arXiv id
    title: str  # paper title
    section: str
    page: int  # page where the chunk starts (1 = first page)
    text: str


def strip_number(text):
    """ "3.2 Retrieval" -> "Retrieval", "II. RELATED WORK" -> "RELATED WORK"."""
    return re.sub(r"^(?:\d+(?:\.\d+)*|[A-H](?:\.\d+)*|[IVX]+)\.?\s+", "", text).strip()


def clean(text):
    """Remove invisible formatting characters (some PDFs wrap every line in text-direction marks), and join
    small capitals that come out split: "R ELATED W ORK" -> "RELATED WORK"."""
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf").strip()
    if text.isupper():
        text = re.sub(r"\b([A-Z]) (?=[A-Z]{2,})", r"\1", text)
    return text


def join_numbers(all_lines, body_size):
    """Headings whose number is on its own line ("1" then "INTRODUCTION") become one line."""
    joined, skip = [], False
    for i, (page, text, size, bold) in enumerate(all_lines):
        if skip:
            skip = False
            continue
        following = all_lines[i + 1] if i + 1 < len(all_lines) else None
        if (re.fullmatch(r"\d+(\.\d+)*\.?", text) and following and following[0] == page
                and size >= body_size + 0.8 and following[2] >= body_size + 0.8):  # fmt: skip
            joined.append((page, f"{text} {following[1]}", following[2], following[3]))
            skip = True
        else:
            joined.append((page, text, size, bold))
    return joined


def lines(document):
    """Every text line of the PDF as (page, text, font size, bold)."""
    for page_number, page in enumerate(document, 1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if spans:
                    text = clean(" ".join(s["text"].strip() for s in spans))
                    size = max(s["size"] for s in spans)
                    bold = all(s["flags"] & 16 or "Bold" in s["font"] for s in spans)
                    yield page_number, text, round(size, 1), bold


def is_heading(text, size, bold, body_size):
    """True if a line looks like a section heading."""
    words = text.split()
    if not 1 <= len(words) <= 12 or text.endswith((".", ",", ";", ":")) and not NUMBERED.match(text):
        return False
    bigger = size >= body_size + 0.8
    name = re.sub(r"^[\dA-Z]+(\.\d+)*\.?\s+", "", text).strip().lower()
    if text.lower().strip() in KNOWN | END:  # "Abstract", "References" alone on a line
        return (bigger or bold) and text[0].isupper()
    return (bigger or bold) and bool(NUMBERED.match(text)) and len(name) > 2


def sections(document):
    """The paper as a list of (section title, start page, [(page, paragraph text)])."""
    all_lines = list(lines(document))
    sizes = Counter()
    for _, text, size, _ in all_lines:
        sizes[size] += len(text)
    body_size = sizes.most_common(1)[0][0]  # the font size of most of the text
    all_lines = join_numbers(all_lines, body_size)
    result = [["Front matter", 1, []]]
    started = False  # numbered lines before the abstract are author affiliations, not sections
    for page, text, size, bold in all_lines:
        opening = text.lower() in KNOWN | END or strip_number(text).lower().startswith("introduction")
        if is_heading(text, size, bold, body_size) and (started or opening):
            name = text.strip()
            started = True
            if strip_number(name).lower() in END or name.lower() in END:
                break  # the reference list: stop here
            result.append([name, page, []])
        elif size >= body_size - 1.5:  # skip footnotes, captions in small print and page numbers
            result[-1][2].append((page, text))
    return [(title, start, parts) for title, start, parts in result if parts]


def chunk_section(paper, title, section, parts):
    """Cut one section into overlapping pieces of about CHUNK_WORDS words, each with its start page."""
    words = [(page, word) for page, text in parts for word in text.split()]
    chunks, step = [], CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, max(1, len(words) - OVERLAP_WORDS), step):
        piece = words[start : start + CHUNK_WORDS]
        text = " ".join(word for _, word in piece).replace("- ", "")  # rejoin words split at line ends
        if len(piece) >= 30:  # tiny leftovers carry little meaning
            chunks.append(Chunk(paper, title, section, piece[0][0], text))
    return chunks


def read_paper(path, paper):
    """One paper's sections (as dicts with the full text) and chunks."""
    import pymupdf  # imported here so the tests of the other functions don't need it

    with pymupdf.open(path) as document:
        found = sections(document)
    full = [{"paper": paper["id"], "section": name, "page": start,
             "text": " ".join(text for _, text in parts).replace("- ", "")} for name, start, parts in found]  # fmt: skip
    chunks = [c for name, _, parts in found for c in chunk_section(paper["id"], paper["title"], name, parts)]
    return full, chunks


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def build():
    """Read every PDF; write data/sections.jsonl (for the agent) and data/chunks.jsonl (for search)."""
    papers = [json.loads(line) for line in (DATA / "papers.jsonl").read_text().splitlines()]
    all_sections, chunks = [], []
    for paper in papers:
        found, paper_chunks = read_paper(DATA / "pdfs" / f"{paper['id']}.pdf", paper)
        all_sections += found
        chunks += paper_chunks
        print(
            f"{paper['id']}: {len(paper_chunks):3d} chunks, {len(found):2d} sections  {paper['title'][:50]}"
        )
    write_jsonl(DATA / "sections.jsonl", all_sections)
    write_jsonl(DATA / "chunks.jsonl", [asdict(c) for c in chunks])
    print(f"{len(chunks)} chunks and {len(all_sections)} sections from {len(papers)} papers")


if __name__ == "__main__":
    build()
