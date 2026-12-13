"""CTMS write actions: business rules (direct calls) and the MCP contract (MCP client)."""

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest
from mcp import Client

from trial_ops_copilot.ctms.db import connect, init_schema
from trial_ops_copilot.mcp_actions import actions
from trial_ops_copilot.mcp_actions.actions import ActionError, business_days_between
from trial_ops_copilot.mcp_actions.server import build_server

TODAY = date(2026, 12, 14)  # a Monday


def make_ctms(path: Path | str) -> sqlite3.Connection:
    conn = connect(path)
    init_schema(conn)
    conn.execute("INSERT INTO studies VALUES ('NCT1', 'Asthma study', 'PHASE3')")
    for code, country in [("0006", "Argentina"), ("0007", "Argentina"), ("0101", "Spain")]:
        conn.execute(
            "INSERT INTO sites VALUES (?, ?, 'NCT1', 'Hospital', 'City', ?)",
            (code, f"k{code}", country),
        )
    for cra_id, name, country in [
        ("CRA-01", "Ana Ruiz", "Argentina"),
        ("CRA-02", "Lucía Ferreyra", "Argentina"),
        ("CRA-03", "Martín Sosa", "Argentina"),
        ("CRA-04", "Carmen López", "Spain"),
    ]:
        conn.execute(
            "INSERT INTO cras VALUES (?, ?, ?, ?, 1)",
            (cra_id, name, f"{cra_id}@example.com", country),
        )
    for site, cra, role in [
        ("0006", "CRA-02", "primary"),
        ("0006", "CRA-01", "backup"),
        ("0007", "CRA-02", "primary"),
        ("0101", "CRA-04", "primary"),
    ]:
        conn.execute(
            "INSERT INTO site_assignments VALUES (?, ?, ?, '2026-01-01')", (site, cra, role)
        )
    conn.commit()
    return conn


@pytest.fixture
def conn():
    with closing(make_ctms(":memory:")) as c:
        yield c


# --- rules -------------------------------------------------------------------------------


def test_schedule_visit_happy_path(conn):
    r = actions.schedule_monitoring_visit(conn, "6", "ana ruiz", date(2026, 12, 22), today=TODAY)
    assert (r.site_code, r.cra_id, r.visit_type, r.status) == ("0006", "CRA-01", "IMV", "scheduled")
    assert r.warnings == []  # backup CRA of the site, 6 business days ahead
    row = conn.execute(
        "SELECT * FROM monitoring_visits WHERE visit_id = ?", (r.visit_id,)
    ).fetchone()
    assert row["visit_date"] == "2026-12-22"


@pytest.mark.parametrize(
    ("site", "cra", "day", "match"),
    [
        ("0006", "Ana Ruiz", date(2026, 12, 1), "in the past"),
        ("0006", "Carmen López", date(2026, 12, 22), "based in Spain"),
        ("9999", "Ana Ruiz", date(2026, 12, 22), "Unknown site"),
        ("0006", "Nobody", date(2026, 12, 22), "Unknown CRA"),
    ],
)
def test_schedule_visit_rules(conn, site, cra, day, match):
    with pytest.raises(ActionError, match=match):
        actions.schedule_monitoring_visit(conn, site, cra, day, today=TODAY)


def test_schedule_visit_warnings_and_double_booking(conn):
    r = actions.schedule_monitoring_visit(conn, "0006", "CRA-03", date(2026, 12, 16), today=TODAY)
    assert any("business day" in w for w in r.warnings)
    assert any("neither the primary nor the backup" in w for w in r.warnings)
    with pytest.raises(ActionError, match="already has a visit"):
        actions.schedule_monitoring_visit(conn, "0006", "CRA-01", date(2026, 12, 16), today=TODAY)


def test_ambiguous_cra_name_asks_for_id(conn):
    with pytest.raises(ActionError, match="several CRAs"):
        actions.schedule_monitoring_visit(conn, "0006", "a", date(2026, 12, 22), today=TODAY)


def test_log_deviation_and_follow_up_warnings(conn):
    first = actions.log_protocol_deviation(
        conn, "0006", "Visit out of window", "major", today=TODAY, reported_by="CRA-01"
    )
    assert first.reported_by == "Ana Ruiz" and first.open_deviations_at_site == 1
    assert any("CAPA" in w for w in first.warnings)
    second = actions.log_protocol_deviation(conn, "0006", "IP excursion", "major", today=TODAY)
    assert any("every 4 weeks" in w for w in second.warnings)
    critical = actions.log_protocol_deviation(conn, "0007", "Dosing error", "critical", today=TODAY)
    assert any("24 hours" in w for w in critical.warnings)
    late = actions.log_protocol_deviation(
        conn, "0007", "Old", "minor", today=TODAY, identified_on=date(2026, 12, 1)
    )
    assert any("more than 5 business days" in w for w in late.warnings)
    with pytest.raises(ActionError, match="future"):
        actions.log_protocol_deviation(
            conn, "0007", "x", "minor", today=TODAY, identified_on=date(2027, 1, 1)
        )


def test_assign_cra_rules(conn):
    r = actions.assign_cra(conn, "0006", "Martín Sosa", "backup", today=TODAY)
    assert r.previous_cra == "Ana Ruiz"
    assert any("Hand-over" in w for w in r.warnings)
    with pytest.raises(ActionError, match="different people"):
        actions.assign_cra(conn, "0006", "CRA-02", "backup", today=TODAY)
    with pytest.raises(ActionError, match="already the backup"):
        actions.assign_cra(conn, "0006", "CRA-03", "backup", today=TODAY)
    with pytest.raises(ActionError, match="both CRAs must be based"):
        actions.assign_cra(conn, "0006", "CRA-04", "primary", today=TODAY)


def test_assign_primary_warns_about_workload(conn):
    # Lucía already has 2 primary sites; Ana and Martín have none
    actions.assign_cra(conn, "0006", "Martín Sosa", "backup", today=TODAY)
    r = actions.assign_cra(conn, "0006", "CRA-01", "primary", today=TODAY)
    assert r.previous_cra == "Lucía Ferreyra" and not any("fewer" in w for w in r.warnings)
    conn.execute("INSERT INTO sites VALUES ('0008', 'k8', 'NCT1', 'H', 'C', 'Argentina')")
    r = actions.assign_cra(conn, "0008", "CRA-02", "primary", today=TODAY)
    assert any("fewer primary sites" in w for w in r.warnings)


def test_reassign_all_primary_sites(conn):
    # Lucía (CRA-02) is primary of 0006 and 0007; Martín takes both
    r = actions.reassign_cra(conn, "Lucía Ferreyra", "CRA-03", today=TODAY)
    assert r.reassigned_sites == ["0006", "0007"] and r.skipped_sites == []
    assert any("Hand-over" in w for w in r.warnings)
    rows = conn.execute("SELECT site_code FROM site_assignments WHERE cra_id = 'CRA-03'")
    assert [x[0] for x in rows] == ["0006", "0007"]


def test_reassign_skips_sites_that_break_a_rule(conn):
    # Ana is already backup of 0006, so she cannot become its primary
    r = actions.reassign_cra(conn, "CRA-02", "Ana Ruiz", today=TODAY)
    assert r.reassigned_sites == ["0007"]
    assert [s.site_code for s in r.skipped_sites] == ["0006"]
    assert "primary and backup must differ" in r.skipped_sites[0].reason


def test_reassign_errors(conn):
    with pytest.raises(ActionError, match="same person"):
        actions.reassign_cra(conn, "CRA-02", "Lucía Ferreyra", today=TODAY)
    with pytest.raises(ActionError, match="no sites as backup"):
        actions.reassign_cra(conn, "CRA-03", "CRA-01", today=TODAY, role="backup")
    with pytest.raises(ActionError, match="not the primary CRA of: 0101"):
        actions.reassign_cra(conn, "CRA-02", "CRA-03", today=TODAY, site_codes=["0101"])
    spain = actions.reassign_cra(conn, "CRA-04", "CRA-03", today=TODAY)
    assert spain.reassigned_sites == [] and "Spain" in spain.skipped_sites[0].reason


def test_business_days():
    assert business_days_between(date(2026, 12, 18), date(2026, 12, 21)) == 1  # Fri -> Mon
    assert business_days_between(TODAY, date(2026, 12, 21)) == 5


# --- MCP contract ------------------------------------------------------------------------


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def server(tmp_path):
    db = tmp_path / "ctms.db"
    make_ctms(db).close()
    writes: list[Path] = []
    srv = build_server(db, today=lambda: TODAY, on_write=writes.append)
    srv.writes = writes  # type: ignore[attr-defined]
    srv.db = db  # type: ignore[attr-defined]
    return srv


@pytest.mark.anyio
async def test_lists_three_write_tools_with_schemas(server):
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {
        "schedule_monitoring_visit",
        "log_protocol_deviation",
        "assign_cra",
        "reassign_cra",  # Stage 7
    }
    visit = tools["schedule_monitoring_visit"]
    assert set(visit.input_schema["required"]) == {"site_code", "cra", "visit_date"}
    assert visit.input_schema["properties"]["visit_date"]["format"] == "date"
    assert "warnings" in visit.output_schema["properties"]
    assert visit.annotations.read_only_hint is False
    severity = tools["log_protocol_deviation"].input_schema["properties"]["severity"]
    assert severity["enum"] == ["minor", "major", "critical"]


@pytest.mark.anyio
async def test_call_writes_ctms_and_refreshes_kg(server):
    async with Client(server) as client:
        res = await client.call_tool(
            "schedule_monitoring_visit",
            {"site_code": "0006", "cra": "Ana Ruiz", "visit_date": "2026-12-22"},
        )
    assert not res.is_error
    assert res.structured_content["cra_id"] == "CRA-01"
    assert server.writes == [server.db]
    with closing(connect(server.db)) as conn:
        assert conn.execute("SELECT count(*) FROM monitoring_visits").fetchone()[0] == 1


@pytest.mark.anyio
async def test_rule_violation_is_a_tool_error_and_writes_nothing(server):
    async with Client(server) as client:
        res = await client.call_tool(
            "schedule_monitoring_visit",
            {"site_code": "0006", "cra": "Carmen López", "visit_date": "2026-12-22"},
        )
    assert res.is_error
    assert "SOP-MON-001" in res.content[0].text
    assert server.writes == []


@pytest.mark.anyio
async def test_invalid_arguments_are_rejected(server):
    async with Client(server) as client:
        res = await client.call_tool(
            "log_protocol_deviation",
            {"site_code": "0006", "description": "x", "severity": "catastrophic"},
        )
    assert res.is_error
    assert server.writes == []
