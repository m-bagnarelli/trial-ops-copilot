"""Integration tests against a real (throwaway) Neo4j. Opt-in via NEO4J_TEST_URI."""

from datetime import date, timedelta

import pytest
from kg_fixtures import STUDIES, TODAY

from trial_ops_copilot.ctms import seed as seed_mod
from trial_ops_copilot.ctms.db import connect
from trial_ops_copilot.kg import loader
from trial_ops_copilot.kg.queries import QUERIES, UnknownQueryError, catalog, run_query

DEMO = seed_mod.demo_site_code(STUDIES)

pytestmark = pytest.mark.neo4j


@pytest.fixture
def ctms():
    conn = connect(":memory:")
    seed_mod.seed(conn, STUDIES, today=TODAY)
    return conn


@pytest.fixture
def graph(neo4j_driver, ctms):
    loader.wipe(neo4j_driver)
    loader.load_static(neo4j_driver, STUDIES)
    loader.refresh_dynamic(neo4j_driver, ctms)
    return neo4j_driver


def q(driver, name, **params):
    return run_query(driver, name, params, today=TODAY)


def test_load_counts(graph):
    c = loader.counts(graph)
    assert c["Study"] == 3
    assert c["Site"] == 5
    assert c["Country"] == 2
    assert c["CRA"] == 5  # 3 fictional CRAs in Argentina + 2 in Spain


def test_load_is_idempotent(graph, ctms):
    loader.load_static(graph, STUDIES)
    loader.refresh_dynamic(graph, ctms)
    assert loader.counts(graph)["Site"] == 5
    rels, _, _ = graph.execute_query("MATCH ()-[m:MONITORS]->() RETURN count(m) AS n")
    assert rels[0]["n"] == 10  # primary + backup for each of the 5 sites


def test_demo_q1_phase3_asthma_in_argentina(graph):
    rows = q(graph, "find_studies", condition="asthma", phase="3", country="Argentina")
    assert [r["nct_id"] for r in rows] == ["NCT00000001"]  # completed study excluded
    assert rows[0]["n_sites"] == 2
    sites = q(graph, "study_sites", nct_id="NCT00000001", country="argentina")
    assert [s["site_code"] for s in sites] == ["0041", "0042"]
    assert all(s["primary_cra"] for s in sites)


def test_find_studies_includes_completed_when_asked(graph):
    rows = q(graph, "find_studies", condition="asthma", active_only=False)
    assert {r["nct_id"] for r in rows} == {"NCT00000001", "NCT00000003"}


def test_phase_matches_multi_phase_studies(graph):
    rows = q(graph, "find_studies", phase="PHASE3", country="Spain")
    assert [r["nct_id"] for r in rows] == ["NCT00000002"]


def test_demo_q3_demo_site_is_overdue_with_backup(graph):
    d = q(graph, "site_details", site_code=DEMO.lstrip("0"))[0]  # code is zero-padded
    assert d["country"] == "Argentina"
    assert d["primary_cra"] and d["backup_cra"] and d["primary_cra"] != d["backup_cra"]
    assert d["days_since_visit"] >= seed_mod.DEMO_OVERDUE_WEEKS * 7
    overdue = {r["site_code"] for r in q(graph, "overdue_sites", country="Argentina")}
    assert DEMO in overdue
    backups = q(graph, "backup_cras_for_site", site_code=DEMO)
    assert len(backups) == 3 and {b["country"] for b in backups} == {"Argentina"}


def test_scheduled_visit_removes_site_from_overdue(graph, ctms):
    cra = ctms.execute("SELECT cra_id FROM cras WHERE country='Argentina' LIMIT 1").fetchone()[0]
    ctms.execute(
        "INSERT INTO monitoring_visits (site_code, cra_id, visit_date, visit_type, status) "
        "VALUES (?, ?, ?, 'IMV', 'scheduled')",
        (DEMO, cra, (TODAY + timedelta(days=7)).isoformat()),
    )
    loader.refresh_dynamic(graph, ctms)
    assert DEMO not in {r["site_code"] for r in q(graph, "overdue_sites")}
    assert q(graph, "site_details", site_code=DEMO)[0]["next_visit_date"]


def test_completed_studies_are_never_overdue(graph):
    assert "0044" not in {r["site_code"] for r in q(graph, "overdue_sites", weeks=1)}


def test_cras_workload(graph):
    rows = q(graph, "cras", country="Spain")
    assert len(rows) == 2
    assert sum(r["primary_sites"] for r in rows) == 1


def test_bad_params_and_unknown_query_are_rejected(graph):
    with pytest.raises(UnknownQueryError):
        run_query(graph, "drop_everything")
    with pytest.raises(ValueError):
        run_query(graph, "find_studies", {"cypher": "MATCH (n) DETACH DELETE n"})
    with pytest.raises(ValueError):
        run_query(graph, "overdue_sites", {"weeks": 0})


def test_catalog_lists_every_query():
    names = [c["name"] for c in catalog()]
    assert names == list(QUERIES)
    assert all(c["parameters"]["type"] == "object" for c in catalog())


def test_today_defaults_to_real_date(graph):
    rows = run_query(graph, "site_details", {"site_code": DEMO})
    expected = (date.today() - date.fromisoformat(rows[0]["last_visit_date"])).days
    assert rows[0]["days_since_visit"] == expected
