"""Build the Knowledge Graph rows from the public study snapshot and the CTMS.

Graph model
-----------
(:Sponsor)-[:SPONSORS]->(:Study)
(:Study)-[:STUDIES]->(:Condition)
(:Study)-[:TESTS]->(:Intervention)
(:Study)-[:CONDUCTED_AT]->(:Site)-[:LOCATED_IN]->(:Country)
(:CRA)-[:BASED_IN]->(:Country)
(:CRA)-[:MONITORS {role: 'primary'|'backup'}]->(:Site)      dynamic, from the CTMS

Site properties `last_visit_date` and `open_deviations` are also dynamic (from the CTMS).

This module is pure Python (no Neo4j), so it can be unit-tested.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GraphRows:
    """Rows ready for UNWIND-based loading, one list per node or relationship type."""

    sponsors: list[dict[str, Any]] = field(default_factory=list)
    studies: list[dict[str, Any]] = field(default_factory=list)
    conditions: list[dict[str, Any]] = field(default_factory=list)  # {nct_id, name}
    interventions: list[dict[str, Any]] = field(default_factory=list)  # {nct_id, name, type}
    sites: list[dict[str, Any]] = field(default_factory=list)
    cras: list[dict[str, Any]] = field(default_factory=list)
    assignments: list[dict[str, Any]] = field(default_factory=list)  # {site_code, cra_id, role}
    site_status: list[dict[str, Any]] = field(default_factory=list)  # dynamic site properties


def phase_label(phases: list[str]) -> str:
    """["PHASE2", "PHASE3"] -> "Phase 2/3"; [] or ["NA"] -> "N/A"."""
    nums = [p.replace("PHASE", "") for p in phases if p.startswith("PHASE")]
    return f"Phase {'/'.join(nums)}" if nums else "N/A"


def static_rows(studies: list[dict[str, Any]]) -> GraphRows:
    """Nodes and relationships that come from the public snapshot."""
    rows = GraphRows()
    sponsors: set[str] = set()
    for s in studies:
        sponsors.add(s["sponsor"])
        rows.studies.append(
            {
                "nct_id": s["nct_id"],
                "title": s["title"],
                "sponsor": s["sponsor"],
                "status": s["status"],
                "phases": s.get("phases") or [],
                "phase_label": phase_label(s.get("phases") or []),
                "enrollment": s.get("enrollment"),
                "start_date": s.get("start_date"),
                "completion_date": s.get("completion_date"),
            }
        )
        for c in s.get("conditions", []):
            rows.conditions.append({"nct_id": s["nct_id"], "name": c})
        for i in s.get("interventions", []):
            if i.get("name"):
                rows.interventions.append(
                    {"nct_id": s["nct_id"], "name": i["name"], "type": i.get("type", "")}
                )
        for site in s["sites"]:
            rows.sites.append(
                {
                    "site_code": site["site_code"],
                    "nct_id": s["nct_id"],
                    "facility": site["facility"],
                    "city": site["city"],
                    "country": site["country"],
                }
            )
    rows.sponsors = [{"name": n} for n in sorted(sponsors)]
    return rows


def dynamic_rows(conn: sqlite3.Connection) -> GraphRows:
    """CRAs, assignments and per-site status read from the CTMS (refreshed after actions)."""
    rows = GraphRows()
    rows.cras = [
        dict(r)
        for r in conn.execute(
            "SELECT cra_id, name, email, country FROM cras WHERE active = 1 ORDER BY cra_id"
        )
    ]
    rows.assignments = [
        dict(r)
        for r in conn.execute(
            "SELECT site_code, cra_id, role FROM site_assignments ORDER BY site_code, role"
        )
    ]
    rows.site_status = [
        dict(r)
        for r in conn.execute(
            """
            SELECT s.site_code,
                   (SELECT MAX(visit_date) FROM monitoring_visits v
                     WHERE v.site_code = s.site_code AND v.status = 'completed')
                     AS last_visit_date,
                   (SELECT MIN(visit_date) FROM monitoring_visits v
                     WHERE v.site_code = s.site_code AND v.status = 'scheduled')
                     AS next_visit_date,
                   (SELECT COUNT(*) FROM protocol_deviations d
                     WHERE d.site_code = s.site_code AND d.status = 'open')
                     AS open_deviations
            FROM sites s ORDER BY s.site_code
            """
        )
    ]
    return rows
