"""Default wiring of the knowledge subgraph, and the `query_knowledge` tool for the agent."""

from __future__ import annotations

import atexit
from datetime import date
from functools import lru_cache
from typing import Any

from langchain_core.tools import tool

from trial_ops_copilot.config import get_settings
from trial_ops_copilot.knowledge.graph import build_knowledge_graph, format_answer
from trial_ops_copilot.knowledge.plan import LLMPlanner
from trial_ops_copilot.knowledge.synthesize import LLMSynthesizer


@lru_cache
def default_knowledge_graph():
    """Claude + Neo4j + the RAG index, as configured in .env. Built once per process."""
    from trial_ops_copilot.kg.loader import get_driver
    from trial_ops_copilot.kg.queries import run_query
    from trial_ops_copilot.llm import get_chat_model
    from trial_ops_copilot.rag.embeddings import build_embedder
    from trial_ops_copilot.rag.retriever import Retriever

    s = get_settings()
    llm = get_chat_model(s)
    driver = get_driver()
    embedder = build_embedder(
        s.embeddings_provider, s.embeddings_model, str(s.embeddings_cache_dir)
    )
    retriever = Retriever.load(embedder, s.rag_index_dir)
    atexit.register(retriever.client.close)  # close the embedded Qdrant before interpreter exit
    atexit.register(driver.close)

    def kg_runner(name: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        return run_query(driver, name, params)

    return build_knowledge_graph(LLMPlanner(llm), LLMSynthesizer(llm), kg_runner, retriever)


def ask(question: str, today: date | None = None) -> dict[str, Any]:
    state = {"question": question, "today": (today or date.today()).isoformat()}
    return default_knowledge_graph().invoke(state)


@tool
def query_knowledge(question: str) -> str:
    """Answer a question about clinical-trial operations from the knowledge base, with sources.

    Covers studies and their sites (public ClinicalTrials.gov data), CRAs assigned to each site
    (primary/backup), monitoring visit dates and overdue sites, open protocol deviations, our
    SOPs (visit frequency, deviations, escalation, CRA assignment) and the ICH E6(R3) GCP
    guideline. Pass the user's full question; it is planned and answered in one call.
    """
    return format_answer(ask(question))
