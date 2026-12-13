"""Parametrized query library over the Knowledge Graph.

The LLM never writes Cypher. It picks a query by name and fills its typed parameters; the
code validates them and runs fixed Cypher. Each query has a description that the informational
subgraph (Stage 4) shows to the LLM, so adding a query here makes it available there.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from neo4j import Driver, RoutingControl
from pydantic import BaseModel, Field, field_validator

# Routine visits are due every 8 weeks (data/docs/sops/SOP-MON-001, section 3.2).
DEFAULT_OVERDUE_WEEKS = 8

Phase = Literal["PHASE1", "PHASE2", "PHASE3", "PHASE4"]


class _Params(BaseModel):
    model_config = {"extra": "forbid"}


class FindStudiesParams(_Params):
    condition: str | None = Field(None, description="Disease, e.g. 'asthma' or 'COPD'")
    phase: Phase | None = Field(None, description="Trial phase")
    country: str | None = Field(None, description="Country with at least one site")
    active_only: bool = Field(True, description="Exclude completed studies")

    @field_validator("phase", mode="before")
    @classmethod
    def _norm_phase(cls, v: Any) -> Any:
        # Accept "3", "phase 3", "Phase3"
        if isinstance(v, str | int):
            digits = "".join(ch for ch in str(v) if ch.isdigit())
            return f"PHASE{digits}" if digits else v
        return v


class StudySitesParams(_Params):
    nct_id: str = Field(description="ClinicalTrials.gov id, e.g. NCT05757102")
    country: str | None = None


class SiteCodeParams(_Params):
    site_code: str = Field(description="Four-digit site code, e.g. '0042'")

    @field_validator("site_code", mode="before")
    @classmethod
    def _pad(cls, v: Any) -> Any:
        s = str(v).strip()
        return s.zfill(4) if s.isdigit() else s


class OverdueSitesParams(_Params):
    country: str | None = None
    weeks: int = Field(DEFAULT_OVERDUE_WEEKS, ge=1, le=52, description="Weeks without a visit")


class CrasParams(_Params):
    country: str | None = Field(None, description="Only CRAs based in this country")
    name: str | None = Field(None, description="Part of a CRA name")


@dataclass(frozen=True)
class KGQuery:
    name: str
    description: str
    params: type[_Params]
    cypher: str


QUERIES: dict[str, KGQuery] = {
    q.name: q
    for q in [
        KGQuery(
            name="find_studies",
            description="Studies filtered by condition, phase and/or country, with their sites "
            "in that country.",
            params=FindStudiesParams,
            cypher="""
            MATCH (st:Study)-[:CONDUCTED_AT]->(s:Site)-[:LOCATED_IN]->(co:Country)
            WHERE ($country IS NULL OR toLower(co.name) = toLower($country))
              AND ($phase IS NULL OR $phase IN st.phases)
              AND (NOT $active_only OR st.status <> 'COMPLETED')
              AND ($condition IS NULL OR EXISTS {
                    MATCH (st)-[:STUDIES]->(c:Condition)
                    WHERE toLower(c.name) CONTAINS toLower($condition) })
            OPTIONAL MATCH (sp:Sponsor)-[:SPONSORS]->(st)
            WITH st, sp, collect(DISTINCT co.name) AS countries, count(DISTINCT s) AS n_sites
            OPTIONAL MATCH (st)-[:STUDIES]->(c:Condition)
            RETURN st.nct_id AS nct_id, st.title AS title, st.phase_label AS phase,
                   st.status AS status, sp.name AS sponsor, collect(DISTINCT c.name) AS conditions,
                   countries, n_sites
            ORDER BY nct_id
            """,
        ),
        KGQuery(
            name="study_sites",
            description="Sites of one study (optionally in one country) with their primary CRA, "
            "last visit and open deviations.",
            params=StudySitesParams,
            cypher="""
            MATCH (st:Study {nct_id: $nct_id})-[:CONDUCTED_AT]->(s:Site)-[:LOCATED_IN]->(co:Country)
            WHERE $country IS NULL OR toLower(co.name) = toLower($country)
            OPTIONAL MATCH (p:CRA)-[:MONITORS {role: 'primary'}]->(s)
            RETURN s.site_code AS site_code, s.facility AS facility, s.city AS city,
                   co.name AS country, p.name AS primary_cra, s.last_visit_date AS last_visit_date,
                   duration.inDays(date(s.last_visit_date), date($today)).days AS days_since_visit,
                   s.open_deviations AS open_deviations
            ORDER BY site_code
            """,
        ),
        KGQuery(
            name="site_details",
            description="Everything about one site: study, location, primary and backup CRA, "
            "last and next visit, open deviations.",
            params=SiteCodeParams,
            cypher="""
            MATCH (st:Study)-[:CONDUCTED_AT]->(s:Site {site_code: $site_code})
                  -[:LOCATED_IN]->(co:Country)
            OPTIONAL MATCH (p:CRA)-[:MONITORS {role: 'primary'}]->(s)
            OPTIONAL MATCH (b:CRA)-[:MONITORS {role: 'backup'}]->(s)
            RETURN s.site_code AS site_code, s.facility AS facility, s.city AS city,
                   co.name AS country, st.nct_id AS nct_id, st.title AS study_title,
                   st.phase_label AS phase, p.name AS primary_cra, b.name AS backup_cra,
                   s.last_visit_date AS last_visit_date,
                   duration.inDays(date(s.last_visit_date), date($today)).days AS days_since_visit,
                   s.next_visit_date AS next_visit_date, s.open_deviations AS open_deviations
            """,
        ),
        KGQuery(
            name="overdue_sites",
            description="Sites of active studies whose last completed visit is older than N "
            "weeks (default 8, as in SOP-MON-001) and with no visit scheduled.",
            params=OverdueSitesParams,
            cypher="""
            MATCH (st:Study)-[:CONDUCTED_AT]->(s:Site)-[:LOCATED_IN]->(co:Country)
            WHERE ($country IS NULL OR toLower(co.name) = toLower($country))
              AND st.status <> 'COMPLETED'
              AND s.next_visit_date IS NULL
              AND duration.inDays(date(s.last_visit_date), date($today)).days > $weeks * 7
            OPTIONAL MATCH (p:CRA)-[:MONITORS {role: 'primary'}]->(s)
            RETURN s.site_code AS site_code, co.name AS country, st.nct_id AS nct_id,
                   p.name AS primary_cra, s.last_visit_date AS last_visit_date,
                   duration.inDays(date(s.last_visit_date), date($today)).days AS days_since_visit
            ORDER BY days_since_visit DESC
            """,
        ),
        KGQuery(
            name="backup_cras_for_site",
            description="CRAs who could cover a site: every CRA in the site's country, with "
            "their role at this site (primary, backup or 'not assigned') and their current "
            "number of primary sites (workload).",
            params=SiteCodeParams,
            cypher="""
            MATCH (s:Site {site_code: $site_code})-[:LOCATED_IN]->(co:Country)
                  <-[:BASED_IN]-(c:CRA)
            OPTIONAL MATCH (c)-[m:MONITORS]->(s)
            OPTIONAL MATCH (c)-[:MONITORS {role: 'primary'}]->(other:Site)
            RETURN c.cra_id AS cra_id, c.name AS name, co.name AS country,
                   coalesce(m.role, 'not assigned') AS role_at_site,
                   count(DISTINCT other) AS primary_sites
            ORDER BY primary_sites ASC, name
            """,
        ),
        KGQuery(
            name="cras",
            description="CRAs (optionally by country or name) with how many sites they monitor "
            "as primary and as backup.",
            params=CrasParams,
            cypher="""
            MATCH (c:CRA)-[:BASED_IN]->(co:Country)
            WHERE ($country IS NULL OR toLower(co.name) = toLower($country))
              AND ($name IS NULL OR toLower(c.name) CONTAINS toLower($name))
            OPTIONAL MATCH (c)-[m:MONITORS]->(:Site)
            RETURN c.cra_id AS cra_id, c.name AS name, c.email AS email, co.name AS country,
                   sum(CASE m.role WHEN 'primary' THEN 1 ELSE 0 END) AS primary_sites,
                   sum(CASE m.role WHEN 'backup' THEN 1 ELSE 0 END) AS backup_sites
            ORDER BY name
            """,
        ),
    ]
}


class UnknownQueryError(KeyError):
    pass


def run_query(
    driver: Driver,
    name: str,
    params: dict[str, Any] | None = None,
    *,
    today: date | None = None,
    database: str = "neo4j",
) -> list[dict[str, Any]]:
    """Validate `params` against the query's model and run it. Returns plain dicts."""
    try:
        q = QUERIES[name]
    except KeyError:
        raise UnknownQueryError(f"Unknown KG query '{name}'. Known: {sorted(QUERIES)}") from None
    validated = q.params.model_validate(params or {}).model_dump()
    records, _, _ = driver.execute_query(
        q.cypher,
        validated | {"today": (today or date.today()).isoformat()},
        database_=database,
        routing_=RoutingControl.READ,
    )
    return [r.data() for r in records]


def catalog() -> list[dict[str, Any]]:
    """Name, description and JSON schema of every query (what the LLM gets to choose from)."""
    return [
        {"name": q.name, "description": q.description, "parameters": q.params.model_json_schema()}
        for q in QUERIES.values()
    ]
