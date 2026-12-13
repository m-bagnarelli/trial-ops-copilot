"""Load the RAG corpus as sections: the synthetic SOPs (Markdown) and ICH E6(R3) (PDF).

A section is the unit we cite ("SOP-MON-001 §3 Visit frequency", "ICH E6(R3) §3.11.4
Monitoring"). Chunking (chunking.py) may split a long section into several chunks, but every
chunk keeps the section it came from, so answers can always point to the right place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SOPS_DIR = Path("data/docs/sops")
ICH_PDF = Path("data/docs/ich/ICH_E6_R3.pdf")
ICH_DOC_ID = "ICH E6(R3)"
ICH_TITLE = "Guideline for Good Clinical Practice"
MIN_SECTION_CHARS = 50  # drops heading-only leftovers such as "APPENDICES"


@dataclass(frozen=True)
class Section:
    doc_id: str  # "SOP-MON-001" or "ICH E6(R3)"
    doc_title: str  # "Site Monitoring Visits"
    section: str  # "3" or "3.11.4" or "Glossary"
    title: str  # "Visit frequency"
    text: str
    source: str  # file path, for traceability
    page: int | None = None  # first page (1-based, PDF only)


# --- SOPs (Markdown) ---------------------------------------------------------------------

_SOP_TITLE = re.compile(r"^#\s+(SOP-[A-Z]+-\d+)\s+[—-]\s+(.+)$")
_H2 = re.compile(r"^##\s+(?:(\d+)\.\s+)?(.+)$")


def parse_sop(markdown: str, source: str = "") -> list[Section]:
    """Split one SOP into its `## N. Title` sections (the header block is dropped)."""
    lines = markdown.splitlines()
    m = _SOP_TITLE.match(lines[0]) if lines else None
    if not m:
        raise ValueError(f"{source or 'SOP'}: first line must be '# SOP-XXX-000 — Title'")
    doc_id, doc_title = m.group(1), m.group(2).strip()

    sections: list[Section] = []
    current: tuple[str, str] | None = None
    body: list[str] = []

    def flush() -> None:
        if current and "".join(body).strip():
            sections.append(
                Section(doc_id, doc_title, current[0], current[1], "\n".join(body).strip(), source)
            )

    for line in lines[1:]:
        h = _H2.match(line)
        if h:
            flush()
            number, title = h.group(1), h.group(2).strip()
            current = (number or title, title)
            body = []
        elif current:
            body.append(line)
    flush()
    return sections


def load_sops(directory: Path = SOPS_DIR) -> list[Section]:
    out: list[Section] = []
    for path in sorted(directory.glob("SOP-*.md")):
        out.extend(parse_sop(path.read_text(encoding="utf-8"), source=str(path)))
    return out


# --- ICH E6(R3) (PDF) --------------------------------------------------------------------

# Table of contents line: "3.11.4 Monitoring ........ 30" / "A.3.2 Summary .... 53" /
# "II. PRINCIPLES OF ICH GCP ..... 2" / "GLOSSARY....... 70"
_TOC_LINE = re.compile(
    r"^(?P<id>(?:[IVX]+\.|\d+(?:\.\d+)*\.?|[A-C](?:\.\d+)+)?)\s*(?P<title>[^.].*?)\s*\.{4,}\s*\d+\s*$"
)
_HEADING_START = re.compile(r"^(?:[IVX]+\.|\d+(?:\.\d+)*\.?|[A-C](?:\.\d+)+|Appendix [A-C]\.)\s")
_PAGE_NOISE = re.compile(r"^(ICH E6\(R3\) Guideline|[ivx]+|\d+)$")


@dataclass(frozen=True)
class _Heading:
    id: str  # "3.11.4", "II", "A.3.2", "" (glossary)
    title: str


def _clean_lines(page_text: str) -> list[str]:
    lines = [ln.strip() for ln in page_text.splitlines()]
    return [ln for ln in lines if not _PAGE_NOISE.match(ln)]


def parse_toc(lines: list[str]) -> list[_Heading]:
    """Read headings from the table-of-contents lines (the ones with dot leaders).

    Long TOC entries wrap: their first line has no dot leaders, so it is joined to the next.
    """
    headings: list[_Heading] = []
    pending = ""
    for line in lines:
        if not line or line.upper() == "TABLE OF CONTENTS":
            continue
        if "...." not in line:
            # Only a line that starts like a heading can be the first half of a wrapped entry.
            pending = line if _HEADING_START.match(line) else ""
            continue
        m = _TOC_LINE.match(f"{pending} {line}".strip())
        pending = ""
        if not m:
            continue
        hid = m.group("id").rstrip(".")
        title = m.group("title").strip()
        if title.startswith("Appendix "):  # "Appendix A. INVESTIGATOR'S BROCHURE" (no id)
            continue
        headings.append(_Heading(hid, title))
    return headings


def _heading_pattern(h: _Heading) -> re.Pattern[str]:
    if h.id:
        first_word = re.escape(h.title.split()[0])
        return re.compile(rf"^{re.escape(h.id)}\.?\s+{first_word}")
    return re.compile(rf"^{re.escape(h.title)}\s*$")


def _label(h: _Heading) -> tuple[str, str]:
    """Section id and title as shown in citations."""
    if not h.id:  # "GLOSSARY"
        return h.title.capitalize(), h.title.capitalize()
    if re.fullmatch(r"[IVX]+", h.id):  # "II. PRINCIPLES OF ICH GCP"
        return h.id, h.title.capitalize().replace("ich gcp", "ICH GCP")
    return h.id, h.title


def _title_tail(h: _Heading, line: str) -> str:
    """Part of a heading title that wrapped onto the following line(s)."""
    on_line = line.split(None, 1)[1] if h.id and " " in line else line
    words = h.title.split()
    shown = len(on_line.split())
    return " ".join(words[shown:])


def split_ich(pages: list[str], source: str = "") -> list[Section]:
    """Split the guideline body into sections using its own table of contents.

    The TOC gives the ordered list of headings; we then walk the body and cut wherever the
    next expected heading line appears. Walking in order avoids false matches (a numbered
    paragraph such as "3.11.4.1 ..." never matches the heading we are waiting for).
    """
    cleaned = [_clean_lines(p) for p in pages]
    # The TOC is in the first pages; its last page may hold a single entry ("GLOSSARY ... 70").
    toc_pages = [i for i, lines in enumerate(cleaned[:12]) if any("...." in ln for ln in lines)]
    if not toc_pages:
        raise ValueError("ICH PDF: table of contents not found")
    headings = parse_toc([ln for i in toc_pages for ln in cleaned[i]])
    body_start = toc_pages[-1] + 1

    sections: list[Section] = []
    idx = 0  # next heading to look for
    current: _Heading | None = None
    current_page: int | None = None
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        if current is not None and len(text) >= MIN_SECTION_CHARS:
            sid, title = _label(current)
            sections.append(Section(ICH_DOC_ID, ICH_TITLE, sid, title, text, source, current_page))

    tail = ""  # wrapped remainder of the current heading title, skipped from the body
    for page_no in range(body_start, len(cleaned)):
        for line in cleaned[page_no]:
            if idx < len(headings) and _heading_pattern(headings[idx]).match(line):
                flush()
                current, current_page, buf = headings[idx], page_no + 1, []
                tail = _title_tail(current, line)
                idx += 1
                continue
            if tail and line and tail.startswith(line):
                tail = tail[len(line) :].strip()
                continue
            tail = ""
            if current is not None:
                buf.append(line)
    flush()
    return sections


def load_ich(pdf_path: Path = ICH_PDF) -> list[Section]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return split_ich(pages, source=str(pdf_path))


def load_corpus(sops_dir: Path = SOPS_DIR, ich_pdf: Path = ICH_PDF) -> list[Section]:
    """All sections. ICH E6 is skipped with a warning if the PDF was not downloaded."""
    sections = load_sops(sops_dir)
    if ich_pdf.exists():
        sections.extend(load_ich(ich_pdf))
    else:
        print(f"warning: {ich_pdf} not found (run `make data`); indexing SOPs only")
    return sections
