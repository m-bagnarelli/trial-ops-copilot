"""The real query_knowledge graph, run with a scripted planner/synthesizer and in-memory data."""

from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from trial_ops_copilot.kg.queries import QUERIES, run_query
from trial_ops_copilot.knowledge.graph import (
    build_knowledge_graph,
    cited_numbers,
    format_answer,
    plan_to_calls,
)
from trial_ops_copilot.knowledge.plan import Plan
from trial_ops_copilot.rag.chunking import chunk_sections
from trial_ops_copilot.rag.documents import ICH_DOC_ID, Section
from trial_ops_copilot.rag.embeddings import HashingEmbedder
from trial_ops_copilot.rag.retriever import Retriever, build_index

TODAY = date(2026, 12, 13)


@pytest.fixture
def retriever(tmp_path: Path) -> Retriever:
    sections = [
        Section(
            "SOP-MON-001",
            "Site Monitoring Visits",
            "3",
            "Visit frequency",
            "An IMV is performed every 6 to 8 weeks. A site is overdue after 8 weeks.",
            "x",
        ),
        Section(
            ICH_DOC_ID,
            "GCP",
            "3.11.4",
            "Monitoring",
            "The sponsor should determine the extent and nature of monitoring.",
            "y",
        ),
    ]
    chunks = chunk_sections(sections)
    client = build_index(chunks, HashingEmbedder(), tmp_path, client=QdrantClient(":memory:"))
    return Retriever(chunks, HashingEmbedder(), client)


class ScriptedPlanner:
    """Returns one plan per round; records what it was shown."""

    def __init__(self, *plans: dict):
        self.plans = [Plan.model_validate(p) for p in plans]
        self.calls: list[str] = []

    def __call__(self, question, evidence_summary, today):
        self.calls.append(evidence_summary)
        return self.plans[len(self.calls) - 1] if len(self.calls) <= len(self.plans) else Plan()


class EchoSynthesizer:
    def __init__(self, answer: str = "Overdue after 8 weeks [1]; backup is Ana Ruiz [3]."):
        self.answer = answer
        self.evidence = ""

    def __call__(self, question, evidence, today):
        self.evidence = evidence
        return self.answer


SITES = {"NCT1": [{"site_code": "0006", "primary": "Lucía Ferreyra"}]}


class FakeKG:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, name, params):
        self.calls.append((name, params))
        if name == "find_studies":
            return [{"nct_id": "NCT1", "title": "Asthma study"}]
        if name == "study_sites":
            return SITES[params["nct_id"]]
        if name == "backup_cras_for_site":
            return [{"cra": "Ana Ruiz", "country": "Argentina"}]
        return []


def _run(planner, synth, kg, retriever, **kw):
    graph = build_knowledge_graph(planner, synth, kg, retriever, **kw)
    return graph.invoke({"question": "q", "today": TODAY.isoformat()})


def test_plan_schema_covers_every_kg_query_and_validates_params():
    names = {
        m["properties"]["query"]["const"]
        for m in Plan.model_json_schema()["$defs"].values()
        if "query" in m.get("properties", {}) and "const" in m["properties"]["query"]
    }
    assert names == set(QUERIES)
    p = Plan.model_validate(
        {"kg_calls": [{"query": "find_studies", "params": {"phase": "3", "country": "Argentina"}}]}
    )
    assert plan_to_calls(p)[0]["params"] == {
        "phase": "PHASE3",
        "country": "Argentina",
        "active_only": True,
    }
    with pytest.raises(ValidationError):  # unknown parameter
        Plan.model_validate({"kg_calls": [{"query": "cras", "params": {"site": "1"}}]})
    with pytest.raises(ValidationError):  # unknown query
        Plan.model_validate({"kg_calls": [{"query": "drop_all", "params": {}}]})


def test_kg_and_docs_run_in_parallel_then_synthesize(retriever):
    planner = ScriptedPlanner(
        {
            "doc_searches": [{"query": "when is a site overdue", "source": "sop"}],
            "kg_calls": [{"query": "backup_cras_for_site", "params": {"site_code": "6"}}],
        }
    )
    kg, synth = FakeKG(), EchoSynthesizer()
    out = _run(planner, synth, kg, retriever)

    assert kg.calls == [("backup_cras_for_site", {"site_code": "0006"})]
    assert {e["kind"] for e in out["evidence"]} == {"kg", "doc"}
    assert "SOP-MON-001 §3 Visit frequency" in synth.evidence
    assert len(planner.calls) == 2  # planned, saw the evidence, stopped
    assert out["round"] == 2
    assert out["sources"] and all(s.startswith("[") for s in out["sources"])


def test_follow_up_round_chains_calls(retriever):
    planner = ScriptedPlanner(
        {"kg_calls": [{"query": "find_studies", "params": {"condition": "asthma"}}]},
        {"kg_calls": [{"query": "study_sites", "params": {"nct_id": "NCT1"}}]},
    )
    kg = FakeKG()
    out = _run(planner, EchoSynthesizer("Site 0006 [2]."), kg, retriever)
    assert [c[0] for c in kg.calls] == ["find_studies", "study_sites"]
    assert "NCT1" in planner.calls[1]  # round 2 saw round 1's rows
    assert out["sources"] == ["[2] Knowledge Graph: study_sites(nct_id='NCT1')"]


def test_a_plan_that_only_repeats_calls_ends_the_loop(retriever):
    same = {"kg_calls": [{"query": "find_studies", "params": {"condition": "asthma"}}]}
    planner = ScriptedPlanner(same, same, same)
    kg = FakeKG()
    _run(planner, EchoSynthesizer("x"), kg, retriever)
    assert [c[0] for c in kg.calls] == ["find_studies"]
    assert len(planner.calls) == 2


def test_rounds_are_capped(retriever):
    plans = [
        {"kg_calls": [{"query": "cras", "params": {"country": c}}]}
        for c in ("Spain", "Mexico", "Poland", "Argentina")
    ]
    planner, kg = ScriptedPlanner(*plans), FakeKG()
    out = _run(planner, EchoSynthesizer("x"), kg, retriever, max_rounds=3)
    assert [c[1]["country"] for c in kg.calls] == ["Spain", "Mexico", "Poland"]
    assert out["round"] == 3


def test_kg_errors_become_evidence(retriever):
    def broken(name, params):
        raise ValueError("Neo4j says no")

    planner = ScriptedPlanner({"kg_calls": [{"query": "cras", "params": {}}]})
    synth = EchoSynthesizer("Could not read the graph [1].")
    out = _run(planner, synth, broken, retriever)
    assert "ERROR: Neo4j says no" in synth.evidence
    assert out["answer"].startswith("Could not")


def test_empty_plan_answers_without_calling_the_llm(retriever):
    synth = EchoSynthesizer()
    out = _run(ScriptedPlanner({}), synth, FakeKG(), retriever)
    assert "could not find" in out["answer"]
    assert synth.evidence == ""


def test_citations_and_formatting():
    assert cited_numbers("a [2] b [1, 3] c [2]") == [2, 1, 3]
    text = format_answer({"answer": "A [1].", "sources": ["[1] SOP-MON-001 §3 Visit frequency"]})
    assert text.endswith("Sources:\n[1] SOP-MON-001 §3 Visit frequency")


def test_run_query_still_rejects_bad_params_directly():
    # the graph relies on run_query validating too (defence in depth)
    with pytest.raises(ValidationError):
        run_query(None, "site_details", {"site_code": "0006", "extra": 1})  # type: ignore[arg-type]
