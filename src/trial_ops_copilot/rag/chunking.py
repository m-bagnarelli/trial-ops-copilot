"""Split sections into chunks small enough to embed, keeping the section as metadata.

Strategy (see class 5 of the course): structure first, size second.
1. Never mix two sections in one chunk: the section is what we cite.
2. Inside a section, pack whole paragraphs up to `max_chars`; repeat the last paragraph at the
   start of the next chunk (overlap) so a rule split across chunks is still found.
3. A paragraph longer than `max_chars` is cut at sentence boundaries.
4. Each chunk gets a short header ("SOP-MON-001 · Site Monitoring Visits · §3 Visit
   frequency") that is embedded with the text, so a chunk that only says "every 6 to 8 weeks"
   still matches a question about "monitoring visit frequency".
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from trial_ops_copilot.rag.documents import Section

MAX_CHARS = 1200
OVERLAP_CHARS = 300


@dataclass(frozen=True)
class Chunk:
    id: str  # "SOP-MON-001#3#0"
    doc_id: str
    doc_title: str
    section: str
    title: str
    text: str
    source: str
    page: int | None = None

    @property
    def source_type(self) -> str:
        """ "sop" (our procedures) or "ich" (the regulatory guideline)."""
        return "sop" if self.doc_id.startswith("SOP-") else "ich"

    @property
    def location(self) -> str:
        """Section label, e.g. '§3 Visit frequency' (just 'Glossary' if unnumbered)."""
        if self.section == self.title:
            return self.title
        return f"§{self.section} {self.title}"

    @property
    def citation(self) -> str:
        """How answers cite this chunk, e.g. "SOP-MON-001 §3 Visit frequency"."""
        return f"{self.doc_id} {self.location}"

    @property
    def header(self) -> str:
        return f"{self.doc_id} · {self.doc_title} · {self.location}"

    @property
    def embed_text(self) -> str:
        """Text that is embedded and indexed for BM25: header + body."""
        return f"{self.header}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def paragraphs(text: str) -> list[str]:
    """Blank-line separated paragraphs. PDF line breaks are joined; Markdown tables kept."""
    out = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        joiner = "\n" if lines[0].startswith("|") else " "
        out.append(joiner.join(lines))
    return out


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.;:])\s+", paragraph)
    pieces, current = [], ""
    for sentence in sentences:
        while len(sentence) > max_chars:  # a single huge "sentence": hard cut
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_section(
    section: Section, max_chars: int = MAX_CHARS, overlap_chars: int = OVERLAP_CHARS
) -> list[Chunk]:
    paras: list[str] = []
    for p in paragraphs(section.text):
        paras.extend(_split_long(p, max_chars) if len(p) > max_chars else [p])

    bodies: list[str] = []
    current: list[str] = []
    for p in paras:
        if current and sum(len(x) + 2 for x in current) + len(p) > max_chars:
            bodies.append("\n\n".join(current))
            last = current[-1]
            current = [last] if len(last) <= overlap_chars else []
        current.append(p)
    if current:
        bodies.append("\n\n".join(current))

    return [
        Chunk(
            id=f"{section.doc_id}#{section.section}#{i}",
            doc_id=section.doc_id,
            doc_title=section.doc_title,
            section=section.section,
            title=section.title,
            text=body,
            source=section.source,
            page=section.page,
        )
        for i, body in enumerate(bodies)
    ]


def chunk_sections(
    sections: list[Section], max_chars: int = MAX_CHARS, overlap_chars: int = OVERLAP_CHARS
) -> list[Chunk]:
    return [c for s in sections for c in chunk_section(s, max_chars, overlap_chars)]
