"""The planner: an LLM turns a question into typed retrieval calls (structured output, class 2).

The plan is a Pydantic model, so the LLM cannot invent a query or a parameter:
- each Knowledge Graph call is one of the queries of `kg.queries`, with that query's own
  parameter model (a discriminated union built from the query library, so adding a query
  there makes it plannable here with no other change);
- each document search is a standalone query, optionally restricted to our SOPs or to ICH E6.

The planner runs again after the calls have been executed (at most `max_rounds` times). That
second look lets it chain calls: find the studies first, then ask for the sites of each one.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal, Protocol, Union

from pydantic import BaseModel, Field, create_model

from trial_ops_copilot.kg.queries import QUERIES


def _kg_call_models() -> list[type[BaseModel]]:
    models = []
    for q in QUERIES.values():
        models.append(
            create_model(
                f"KG_{q.name}",
                __doc__=q.description,
                query=(Literal[q.name], Field(description=q.description)),  # type: ignore[valid-type]
                params=(q.params, Field(default_factory=q.params)),
            )
        )
    return models


# One model per query: {"query": "site_details", "params": {"site_code": "0006"}}
KGCall = Annotated[Union[tuple(_kg_call_models())], Field(discriminator="query")]  # noqa: UP007


class DocSearch(BaseModel):
    query: str = Field(
        description="Standalone search query in English, rewritten from the question with no "
        "pronouns or references to earlier turns, e.g. 'How often should monitoring visits be "
        "performed at trial sites?'"
    )
    source: Literal["sop", "ich"] | None = Field(
        None,
        description="'sop' = our internal SOPs (operational rules: visit frequency, deviations, "
        "escalation, CRA assignment); 'ich' = ICH E6(R3) Good Clinical Practice guideline "
        "(regulatory expectations). Omit to search both.",
    )


class Plan(BaseModel):
    """Retrieval calls still needed to answer the question. Empty lists = nothing more to fetch."""

    kg_calls: list[KGCall] = Field(  # type: ignore[valid-type]
        default_factory=list,
        description="Knowledge Graph queries for facts about studies, sites, CRAs and visits.",
    )
    doc_searches: list[DocSearch] = Field(
        default_factory=list,
        description="Searches over SOPs and ICH E6 for rules, procedures and definitions.",
    )


PLANNER_SYSTEM = """\
You plan retrieval for a clinical-operations assistant at a CRO. You never answer the question
yourself: you decide which retrieval calls are needed.

Two sources are available:
1. Knowledge Graph (kg_calls): live operational facts. Studies (public ClinicalTrials.gov data),
   their sites, the CRAs (monitors) assigned to each site as primary or backup, last and next
   monitoring visit dates, open protocol deviations. Pick from the predefined queries only.
2. Documents (doc_searches): our SOPs (internal procedures) and the ICH E6(R3) GCP guideline.
   Use them for rules, thresholds, procedures and definitions.

Guidelines:
- A question can need both sources (e.g. "Is 10 weeks without a visit a problem, and who is
  the backup CRA?" needs the SOP rule AND the site's CRAs from the graph).
- When the question mentions both our SOPs and ICH/GCP, add one doc search per source.
- Write doc search queries as standalone questions, without the user's pronouns.
- Calls run in parallel. If a call needs an id that only another call can return (e.g. the
  sites of studies you have not found yet), request the first call now; you will be asked
  again with its results and can then add the follow-up calls.
- On a follow-up round, request only what is still missing. Never repeat a call that already
  ran. Return empty lists when the evidence is enough to answer.
- Site codes have four digits ("0006"). Today is {today}.
"""


class Planner(Protocol):
    def __call__(self, question: str, evidence_summary: str, today: date) -> Plan: ...


class LLMPlanner:
    """Planner backed by a LangChain chat model with structured output.

    `json_schema` uses Claude's native structured outputs: the response is constrained to the
    Plan schema (forced tool calling, the older method, is not available on Sonnet 5.5).
    """

    def __init__(self, llm: Any):
        self._llm = llm.with_structured_output(Plan, method="json_schema")

    def __call__(self, question: str, evidence_summary: str, today: date) -> Plan:
        user = f"Question: {question}"
        if evidence_summary:
            user += (
                "\n\nCalls already executed and what they returned:\n"
                f"{evidence_summary}\n\nWhat else, if anything, must be retrieved?"
            )
        result = self._llm.invoke(
            [("system", PLANNER_SYSTEM.format(today=today.isoformat())), ("human", user)]
        )
        return result if isinstance(result, Plan) else Plan.model_validate(result)
