from datetime import date, timedelta

import pytest

from trial_ops_copilot.ctms import seed as seed_mod
from trial_ops_copilot.ctms.db import connect

TODAY = date(2026, 11, 14)


def fake_studies(n_sites=60):
    countries = ["Argentina", "Spain", "Mexico", "Poland"]
    studies = []
    code = 0
    for i in range(6):
        sites = []
        for _ in range(n_sites // 6):
            code += 1
            sites.append(
                {
                    "site_code": f"{code:04d}",
                    "site_key": f"k{code}",
                    "facility": f"Site {code}",
                    "city": "City",
                    "country": countries[code % 4],
                }
            )
        studies.append(
            {
                "nct_id": f"NCT9{i:07d}",
                "title": f"S{i}",
                "status": "RECRUITING",
                "phases": ["PHASE3"],
                "conditions": ["Asthma"],
                "sites": sites,
            }
        )
    return studies


@pytest.fixture
def conn():
    c = connect(":memory:")
    seed_mod.seed(c, fake_studies(), today=TODAY)
    return c


def test_counts(conn):
    assert conn.execute("SELECT COUNT(*) FROM sites").fetchone()[0] == 60
    assert conn.execute("SELECT COUNT(*) FROM cras").fetchone()[0] == 9
    assert conn.execute("SELECT COUNT(*) FROM protocol_deviations").fetchone()[0] == 6


def test_every_site_has_primary_and_backup_in_same_country(conn):
    rows = conn.execute(
        """SELECT s.site_code, s.country AS site_country, a.role, c.country AS cra_country
           FROM sites s JOIN site_assignments a USING (site_code) JOIN cras c USING (cra_id)"""
    ).fetchall()
    assert len(rows) == 120
    assert all(r["site_country"] == r["cra_country"] for r in rows)


def test_demo_site_is_overdue_and_ana_ruiz_exists(conn):
    last = conn.execute(
        "SELECT MAX(visit_date) FROM monitoring_visits WHERE site_code = ? AND status='completed'",
        (seed_mod.demo_site_code(fake_studies()),),
    ).fetchone()[0]
    weeks = (TODAY - date.fromisoformat(last)).days / 7
    assert weeks >= seed_mod.OVERDUE_AFTER_WEEKS
    assert conn.execute("SELECT 1 FROM cras WHERE name = 'Ana Ruiz'").fetchone()


def test_some_but_not_all_sites_are_overdue(conn):
    limit = (TODAY - timedelta(weeks=seed_mod.OVERDUE_AFTER_WEEKS)).isoformat()
    overdue = conn.execute(
        """SELECT COUNT(*) FROM (SELECT site_code, MAX(visit_date) AS last
           FROM monitoring_visits GROUP BY site_code) WHERE last < ?""",
        (limit,),
    ).fetchone()[0]
    assert 1 <= overdue < 30


def test_cra_data_is_fictional(conn):
    emails = [r[0] for r in conn.execute("SELECT email FROM cras")]
    assert all(e.endswith("@example.com") for e in emails)


def test_seed_is_deterministic():
    a, b = connect(":memory:"), connect(":memory:")
    seed_mod.seed(a, fake_studies(), today=TODAY)
    seed_mod.seed(b, fake_studies(), today=TODAY)
    q = "SELECT site_code, cra_id, visit_date FROM monitoring_visits ORDER BY visit_id"
    assert a.execute(q).fetchall() == b.execute(q).fetchall()


def test_schema_rejects_bad_rows(conn):
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO monitoring_visits (site_code, cra_id, visit_date, visit_type, status) "
            "VALUES ('9999', 'CRA-01', '2026-12-01', 'IMV', 'scheduled')"
        )


def test_emails_strip_accents():
    assert seed_mod._email("Lucía Ferreyra") == "lucia.ferreyra@example.com"
    assert seed_mod._email("Piotr Zieliński") == "piotr.zielinski@example.com"


def test_demo_site_prefers_active_phase3_asthma_in_argentina():
    from kg_fixtures import STUDIES

    assert seed_mod.demo_site_code(STUDIES) == "0041"
