"""The synthesizer: answers from the numbered evidence only, citing it as [n] (class 7)."""

from __future__ import annotations

from datetime import date
from typing import Any, Protocol

SYNTH_SYSTEM = """\
You are a clinical-operations assistant at a CRO. Answer the question using ONLY the numbered
evidence below. Today is {today}.

Rules:
- Put the evidence number in brackets right after each claim, e.g. "Visits are due every 6 to
  8 weeks [2]." Cite every fact, number and name.
- Evidence from the Knowledge Graph is live data; evidence from SOPs and ICH E6 is policy.
  When the question asks whether something is a problem, compare the data with the rule.
- If the evidence does not answer (part of) the question, say so plainly. Never fill gaps from
  general knowledge, and never invent sites, people or dates.
- Be concise: short paragraphs or a compact list. Use site codes, NCT ids and CRA names as given.
"""


class Synthesizer(Protocol):
    def __call__(self, question: str, evidence: str, today: date) -> str: ...


class LLMSynthesizer:
    def __init__(self, llm: Any):
        self._llm = llm

    def __call__(self, question: str, evidence: str, today: date) -> str:
        msg = self._llm.invoke(
            [
                ("system", SYNTH_SYSTEM.format(today=today.isoformat())),
                ("human", f"Evidence:\n{evidence}\n\nQuestion: {question}"),
            ]
        )
        content = msg.content
        if isinstance(content, list):  # content blocks
            content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        return str(content).strip()
