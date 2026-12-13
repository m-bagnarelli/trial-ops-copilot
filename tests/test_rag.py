import json
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from trial_ops_copilot.rag.chunking import Chunk, chunk_section, chunk_sections, paragraphs
from trial_ops_copilot.rag.documents import (
    ICH_DOC_ID,
    ICH_PDF,
    Section,
    load_ich,
    load_sops,
    parse_sop,
    parse_toc,
    split_ich,
)
from trial_ops_copilot.rag.embeddings import HashingEmbedder, build_embedder
from trial_ops_copilot.rag.evaluate import DATASET, load_cases, matches, score_case
from trial_ops_copilot.rag.retriever import RRF_K, Hit, Retriever, build_index, tokenize

SOP = """# SOP-TST-001 — Test Procedure

**Version:** 1.0

## 1. Purpose

Explain things.

## 2. Frequency

2.1. Visit every 6 to 8 weeks.

| Code | Visit |
| --- | --- |
| IMV | Interim |
"""

# A miniature ICH E6 as pypdf returns it: header/page-number noise, a TOC with dot leaders
# (one entry wrapped over two lines), and body headings (one wrapped over two lines).
# Bodies are >= 50 chars: shorter ones are dropped as heading-only leftovers.
ICH_PAGES = [
    "ICH HARMONISED GUIDELINE\nGUIDELINE FOR GOOD CLINICAL PRACTICE",
    "ICH E6(R3) Guideline\ni\nTABLE OF CONTENTS\n"
    "I. INTRODUCTION ........ 1\n"
    "3. SPONSOR ........ 2\n"
    "3.11.4 Monitoring ........ 2\n"
    "3.14 Insurance/Indemnification/Compensation to Participants\n"
    "and Investigators ........ 3\n",
    "ICH E6(R3) Guideline\nii\nGLOSSARY........ 4\n",
    "ICH E6(R3) Guideline\n1\nI. INTRODUCTION\n\n"
    "Good Clinical Practice is an international ethical and scientific quality standard.\n",
    "ICH E6(R3) Guideline\n2\n3. SPONSOR\n\n"
    "The responsibility of the sponsor entails the following key areas.\n"
    "3.11.4 Monitoring\n\nThe aim of monitoring is to protect participants.\n\n"
    "3.11.4.1 Monitoring can be on-site, remote or centralised.\n",
    "ICH E6(R3) Guideline\n3\n3.14 Insurance/Indemnification/Compensation to\n"
    "Participants and Investigators\n\n"
    "3.14.1 The sponsor should provide insurance or indemnify the investigator.\n",
    "ICH E6(R3) Guideline\n4\nGLOSSARY\n\n"
    "Adverse Event (AE): Any unfavourable medical occurrence in a trial participant.\n",
]


# --- documents ---------------------------------------------------------------------------


def test_parse_sop_splits_numbered_sections():
    sections = parse_sop(SOP)
    assert [(s.doc_id, s.section, s.title) for s in sections] == [
        ("SOP-TST-001", "1", "Purpose"),
        ("SOP-TST-001", "2", "Frequency"),
    ]
    assert sections[0].doc_title == "Test Procedure"
    assert "6 to 8 weeks" in sections[1].text


def test_parse_sop_requires_title_line():
    with pytest.raises(ValueError):
        parse_sop("no title\n## 1. Purpose\ntext")


def test_real_sops_load():
    sections = load_sops()
    docs = {s.doc_id for s in sections}
    assert {"SOP-MON-001", "SOP-DEV-002", "SOP-ACT-003", "SOP-ESC-004"} <= docs
    freq = next(s for s in sections if s.doc_id == "SOP-MON-001" and s.section == "3")
    assert freq.title == "Visit frequency"


def test_parse_toc_joins_wrapped_entries():
    lines = ICH_PAGES[1].splitlines()
    ids = [(h.id, h.title) for h in parse_toc(lines)]
    assert (
        "3.14",
        "Insurance/Indemnification/Compensation to Participants and Investigators",
    ) in ids
    assert ("I", "INTRODUCTION") in ids


def test_split_ich_uses_toc_headings():
    sections = split_ich(ICH_PAGES)
    by_id = {s.section: s for s in sections}
    assert list(by_id) == ["I", "3", "3.11.4", "3.14", "Glossary"]
    assert by_id["I"].title == "Introduction"
    # numbered paragraphs stay inside their section
    assert "3.11.4.1 Monitoring can be on-site" in by_id["3.11.4"].text
    # the wrapped heading line is not part of the body
    assert by_id["3.14"].text.startswith("3.14.1")
    assert by_id["3.11.4"].page == 5
    assert all(s.doc_id == ICH_DOC_ID for s in sections)


@pytest.mark.skipif(not ICH_PDF.exists(), reason="ICH E6 PDF not downloaded (make data)")
def test_real_ich_has_key_sections():
    by_id = {s.section: s for s in load_ich()}
    assert by_id["3.11.4"].title == "Monitoring"
    assert "Glossary" in by_id
    assert len(by_id) > 100


# --- chunking ----------------------------------------------------------------------------


def _section(text: str, sid: str = "3") -> Section:
    return Section("SOP-TST-001", "Test", sid, "Title", text, "x.md")


def test_paragraphs_join_pdf_lines_but_keep_tables():
    text = "line one\nline two\n\n| a | b |\n| --- | --- |"
    assert paragraphs(text) == ["line one line two", "| a | b |\n| --- | --- |"]


def test_chunks_respect_size_and_overlap():
    paras = [f"Paragraph {i} " + "word " * 40 for i in range(10)]  # ~220 chars each
    chunks = chunk_section(_section("\n\n".join(paras)), max_chars=600, overlap_chars=300)
    assert len(chunks) > 1
    assert all(len(c.text) <= 600 + 300 for c in chunks)
    # the last paragraph of a chunk opens the next one
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.text.startswith(a.text.split("\n\n")[-1])
    assert [c.id for c in chunks[:2]] == ["SOP-TST-001#3#0", "SOP-TST-001#3#1"]


def test_long_paragraph_is_cut_at_sentences():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_section(_section(text), max_chars=300, overlap_chars=0)
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)


def test_chunks_never_mix_sections_and_carry_citation():
    chunks = chunk_sections([_section("alpha", "1"), _section("beta", "2")])
    assert [c.text for c in chunks] == ["alpha", "beta"]
    assert chunks[0].citation == "SOP-TST-001 §1 Title"
    assert chunks[0].embed_text.startswith("SOP-TST-001 · Test · §1 Title\n")
    glossary = Chunk("ICH E6(R3)", "ICH E6(R3)", "G", "Glossary", "Glossary", "t", "s")
    assert glossary.citation == "ICH E6(R3) Glossary"


# --- retrieval ---------------------------------------------------------------------------


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("How often should the sites be visited?") == ["often", "site", "visit"]
    assert "irb/iec" in tokenize("Submit to the IRB/IEC")


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(dimension=64)
    a, b = e.embed_documents(["monitoring visit", "monitoring visit"])
    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9
    with pytest.raises(ValueError):
        build_embedder("nope")


CORPUS = [
    _section("Interim monitoring visits happen every 6 to 8 weeks.", "3"),
    Section(ICH_DOC_ID, "GCP", "3.11.4", "Monitoring", "Monitoring visits by the sponsor.", "x"),
    _section("Protocol deviations are classified as minor, major or critical.", "4"),
    _section("Escalate to the Project Director within one business day.", "5"),
    _section("The visit report is approved by the CTM.", "6"),
]


@pytest.fixture
def retriever(tmp_path: Path):
    chunks = chunk_sections(CORPUS)
    client = build_index(chunks, HashingEmbedder(), tmp_path, client=QdrantClient(":memory:"))
    return Retriever(chunks, HashingEmbedder(), client)


def test_search_modes_find_the_right_section(retriever):
    for mode in ("dense", "bm25", "hybrid"):
        hits = retriever.search("how are deviations classified major critical", k=2, mode=mode)
        assert hits[0].chunk.section == "4", mode


def test_hybrid_score_is_reciprocal_rank_fusion(retriever):
    hit = retriever.search("project director escalate", k=1, mode="hybrid")[0]
    expected = sum(1 / (RRF_K + r) for r in (hit.dense_rank, hit.bm25_rank) if r)
    assert hit.score == pytest.approx(expected, abs=1e-5)
    assert hit.bm25_rank == 1


def test_index_files_and_model_check(tmp_path: Path):
    chunks = chunk_sections(CORPUS)
    build_index(chunks, HashingEmbedder(), tmp_path).close()
    meta = json.loads((tmp_path / "chunks.json").read_text())
    assert meta["embedding_model"] == "hashing-512"
    assert len(meta["chunks"]) == len(chunks)

    loaded = Retriever.load(HashingEmbedder(), tmp_path)
    assert loaded.search("CTM approves the visit report", k=1)[0].chunk.section == "6"
    loaded.client.close()

    with pytest.raises(ValueError, match="rebuild"):
        Retriever.load(HashingEmbedder(dimension=64), tmp_path)


# --- eval --------------------------------------------------------------------------------


def _hit(doc: str, sid: str, title: str = "T") -> Hit:
    return Hit(Chunk(f"{doc}#{sid}#0", doc, doc, sid, title, "x", "s"), 0.1)


def test_matches_whole_section_ids_only():
    assert matches(_hit("SOP-MON-001", "3", "Visit frequency"), "SOP-MON-001 §3")
    assert not matches(_hit("SOP-MON-001", "3.1"), "SOP-MON-001 §3")


def test_score_case_metrics():
    hits = [_hit("A", "1"), _hit("B", "2"), _hit("C", "3")]
    s = score_case(hits, ["B §2", "Z §9"])
    assert s == {"hit@1": 0.0, "hit@5": 1.0, "recall@5": 0.5, "mrr": 0.5}


def test_eval_dataset_points_to_real_sections():
    cases = load_cases(DATASET)
    assert len(cases) >= 10
    sections = load_sops() + (load_ich() if ICH_PDF.exists() else [])
    citations = {c.citation for c in chunk_sections(sections)}
    for case in cases:
        for exp in case.expected:
            if exp.startswith(ICH_DOC_ID) and not ICH_PDF.exists():
                continue
            assert any(c == exp or c.startswith(exp + " ") for c in citations), (case.id, exp)


def test_format_context_numbers_evidence_with_citations(retriever):
    from trial_ops_copilot.rag.retriever import format_context

    hits = retriever.search("visit report CTM", k=2)
    ctx = format_context(hits)
    assert ctx.startswith(f"[1] {hits[0].citation}\n")
    assert f"[2] {hits[1].citation}" in ctx


def test_source_filter_and_one_hit_per_section(tmp_path: Path):
    long_text = "\n\n".join(f"Monitoring visit paragraph {i}. " + "word " * 50 for i in range(6))
    chunks = chunk_sections(CORPUS + [_section(long_text, "9")], max_chars=400)
    client = build_index(chunks, HashingEmbedder(), tmp_path, client=QdrantClient(":memory:"))
    r = Retriever(chunks, HashingEmbedder(), client)

    hits = r.search("monitoring visit", k=10)
    sections = [(h.chunk.doc_id, h.chunk.section) for h in hits]
    assert len(sections) == len(set(sections))  # no section twice

    for mode in ("dense", "bm25", "hybrid"):
        ich = r.search("monitoring visit", k=3, mode=mode, source="ich")
        assert [h.citation for h in ich] == ["ICH E6(R3) §3.11.4 Monitoring"], mode
        sop = r.search("monitoring visit", k=10, mode=mode, source="sop")
        assert sop and all(h.chunk.source_type == "sop" for h in sop), mode
