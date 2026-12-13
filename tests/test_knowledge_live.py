"""Live smoke test: Claude + Neo4j + RAG index, end to end. Opt-in, it costs a few API calls.

make smoke      # needs ANTHROPIC_API_KEY, `make up kg` and `make rag`
"""

import os
from datetime import date

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("LIVE_SMOKE") != "1", reason="live smoke test: set LIVE_SMOKE=1 (make smoke)"
)


def test_demo_question_3_uses_graph_and_sop():
    from trial_ops_copilot.knowledge.service import ask

    out = ask(
        "Site 0006 had no visit in 10 weeks. Is that a problem, and who is the backup CRA "
        "in that country?",
        today=date(2026, 12, 13),
    )
    sources = "\n".join(out["sources"])
    assert "Ana Ruiz" in out["answer"]
    assert "Knowledge Graph" in sources
    assert "SOP-MON-001" in sources


def test_demo_question_2_cites_sop_and_ich():
    from trial_ops_copilot.knowledge.service import ask

    out = ask("How often should sites be visited according to our SOP and ICH E6?")
    sources = "\n".join(out["sources"])
    assert "SOP-MON-001 §3" in sources
    assert "ICH E6(R3) §3.11.4" in sources
