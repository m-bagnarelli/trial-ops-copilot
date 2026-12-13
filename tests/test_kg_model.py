from kg_fixtures import STUDIES, TODAY

from trial_ops_copilot.ctms import seed as seed_mod
from trial_ops_copilot.ctms.db import connect
from trial_ops_copilot.kg.model import dynamic_rows, phase_label, static_rows


def test_phase_label():
    assert phase_label(["PHASE3"]) == "Phase 3"
    assert phase_label(["PHASE2", "PHASE3"]) == "Phase 2/3"
    assert phase_label([]) == "N/A"
    assert phase_label(["NA"]) == "N/A"


def test_static_rows():
    rows = static_rows(STUDIES)
    assert rows.sponsors == [{"name": "GlaxoSmithKline"}]
    assert len(rows.studies) == 3
    assert len(rows.sites) == 5
    assert {"nct_id": "NCT00000001", "name": "Asthma"} in rows.conditions
    assert rows.studies[1]["phase_label"] == "Phase 2/3"


def test_dynamic_rows_from_ctms():
    conn = connect(":memory:")
    seed_mod.seed(conn, STUDIES, today=TODAY)
    rows = dynamic_rows(conn)
    assert {c["country"] for c in rows.cras} == {"Argentina", "Spain"}
    assert len(rows.site_status) == 5
    assert all(r["last_visit_date"] for r in rows.site_status)
    roles = {(a["site_code"], a["role"]) for a in rows.assignments}
    assert ("0042", "primary") in roles and ("0042", "backup") in roles
