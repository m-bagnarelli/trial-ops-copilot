"""Load the Knowledge Graph into Neo4j.

The static part (studies, sites, conditions...) comes from the public snapshot; the dynamic
part (CRAs, assignments, last visit, open deviations) comes from the CTMS and can be refreshed
on its own with `refresh_dynamic`, e.g. after the MCP server changes the CTMS.

Run:  uv run python -m trial_ops_copilot.kg.loader
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from neo4j import Driver, GraphDatabase

from trial_ops_copilot.config import get_settings
from trial_ops_copilot.ctms.db import connect
from trial_ops_copilot.kg.model import GraphRows, dynamic_rows, static_rows

DEFAULT_SNAPSHOT = Path("data/trials/studies.json")

CONSTRAINTS = [
    "CREATE CONSTRAINT study_id IF NOT EXISTS FOR (n:Study) REQUIRE n.nct_id IS UNIQUE",
    "CREATE CONSTRAINT site_code IF NOT EXISTS FOR (n:Site) REQUIRE n.site_code IS UNIQUE",
    "CREATE CONSTRAINT sponsor_name IF NOT EXISTS FOR (n:Sponsor) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT condition_name IF NOT EXISTS FOR (n:Condition) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT intervention_name IF NOT EXISTS "
    "FOR (n:Intervention) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT country_name IF NOT EXISTS FOR (n:Country) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT cra_id IF NOT EXISTS FOR (n:CRA) REQUIRE n.cra_id IS UNIQUE",
]

STATIC_QUERIES: list[tuple[str, str]] = [
    ("sponsors", "UNWIND $rows AS r MERGE (:Sponsor {name: r.name})"),
    (
        "studies",
        """
        UNWIND $rows AS r
        MERGE (st:Study {nct_id: r.nct_id})
        SET st.title = r.title, st.status = r.status, st.phases = r.phases,
            st.phase_label = r.phase_label, st.enrollment = r.enrollment,
            st.start_date = r.start_date, st.completion_date = r.completion_date
        WITH st, r
        MATCH (sp:Sponsor {name: r.sponsor})
        MERGE (sp)-[:SPONSORS]->(st)
        """,
    ),
    (
        "conditions",
        """
        UNWIND $rows AS r
        MATCH (st:Study {nct_id: r.nct_id})
        MERGE (c:Condition {name: r.name})
        MERGE (st)-[:STUDIES]->(c)
        """,
    ),
    (
        "interventions",
        """
        UNWIND $rows AS r
        MATCH (st:Study {nct_id: r.nct_id})
        MERGE (i:Intervention {name: r.name})
        SET i.type = r.type
        MERGE (st)-[:TESTS]->(i)
        """,
    ),
    (
        "sites",
        """
        UNWIND $rows AS r
        MATCH (st:Study {nct_id: r.nct_id})
        MERGE (s:Site {site_code: r.site_code})
        SET s.facility = r.facility, s.city = r.city
        MERGE (co:Country {name: r.country})
        MERGE (st)-[:CONDUCTED_AT]->(s)
        MERGE (s)-[:LOCATED_IN]->(co)
        """,
    ),
]

DYNAMIC_QUERIES: list[tuple[str, str]] = [
    (
        "cras",
        """
        UNWIND $rows AS r
        MERGE (c:CRA {cra_id: r.cra_id})
        SET c.name = r.name, c.email = r.email
        MERGE (co:Country {name: r.country})
        MERGE (c)-[:BASED_IN]->(co)
        """,
    ),
    (
        "assignments",
        """
        UNWIND $rows AS r
        MATCH (c:CRA {cra_id: r.cra_id}), (s:Site {site_code: r.site_code})
        MERGE (c)-[m:MONITORS]->(s)
        SET m.role = r.role
        """,
    ),
    (
        "site_status",
        """
        UNWIND $rows AS r
        MATCH (s:Site {site_code: r.site_code})
        SET s.last_visit_date = r.last_visit_date,
            s.next_visit_date = r.next_visit_date,
            s.open_deviations = r.open_deviations
        """,
    ),
]


def _run(driver: Driver, queries: list[tuple[str, str]], rows: GraphRows, database: str) -> None:
    for attr, cypher in queries:
        data = getattr(rows, attr)
        if data:
            driver.execute_query(cypher, rows=data, database_=database)


def load_static(driver: Driver, studies: list[dict], database: str = "neo4j") -> None:
    for c in CONSTRAINTS:
        driver.execute_query(c, database_=database)
    _run(driver, STATIC_QUERIES, static_rows(studies), database)


def refresh_dynamic(driver: Driver, conn: sqlite3.Connection, database: str = "neo4j") -> None:
    """Replace CRA assignments and site status with what the CTMS says now."""
    driver.execute_query("MATCH (:CRA)-[m:MONITORS]->(:Site) DELETE m", database_=database)
    _run(driver, DYNAMIC_QUERIES, dynamic_rows(conn), database)


def wipe(driver: Driver, database: str = "neo4j") -> None:
    driver.execute_query("MATCH (n) DETACH DELETE n", database_=database)


def counts(driver: Driver, database: str = "neo4j") -> dict[str, int]:
    records, _, _ = driver.execute_query(
        "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label",
        database_=database,
    )
    return {r["label"]: r["n"] for r in records}


def get_driver() -> Driver:
    s = get_settings()
    return GraphDatabase.driver(
        s.neo4j_uri,
        auth=(s.neo4j_user, s.neo4j_password.get_secret_value()),
        # e.g. "property next_visit_date not in the database" when no visit is scheduled yet
        notifications_min_severity="OFF",
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    ap.add_argument("--db", type=Path, default=None, help="CTMS path (default: from settings)")
    ap.add_argument("--dynamic-only", action="store_true", help="only refresh from the CTMS")
    args = ap.parse_args(argv)

    db_path = args.db or get_settings().ctms_db_path
    with get_driver() as driver:
        driver.verify_connectivity()
        if not args.dynamic_only:
            wipe(driver)
            load_static(driver, json.loads(args.snapshot.read_text()))
        with connect(db_path) as conn:
            refresh_dynamic(driver, conn)
        print("Knowledge Graph loaded: " + ", ".join(f"{k}={v}" for k, v in counts(driver).items()))


if __name__ == "__main__":
    main()
