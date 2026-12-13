"""MCP action server: the ONLY component that writes to the CTMS (class 13).

It publishes the functions of actions.py as MCP tools. The SDK builds each tool's contract
(name, description, JSON schema of inputs and output) from the type hints and docstrings, so
any MCP client can discover and call them: the copilot agent (Stage 6), VS Code / Copilot,
Claude Desktop or the MCP Inspector. Adding a tool here makes it available to the agent with
no change to the agent (demo step 6).

After every successful write the dynamic part of the Knowledge Graph is refreshed from the
CTMS, so the next question sees the new visit, deviation or assignment.

Run:  uv run python -m trial_ops_copilot.mcp_actions      (http://localhost:8001/mcp)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from trial_ops_copilot.ctms.db import connect
from trial_ops_copilot.mcp_actions import actions
from trial_ops_copilot.mcp_actions.actions import (
    ActionError,
    CraAssigned,
    CraReassigned,
    DeviationLogged,
    Role,
    Severity,
    VisitScheduled,
    VisitType,
)

log = logging.getLogger(__name__)

SiteCode = Annotated[str, Field(description="Four-digit site code, e.g. '0006'")]
CraRef = Annotated[str, Field(description="CRA id ('CRA-01') or full name ('Ana Ruiz')")]
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


def refresh_knowledge_graph(db_path: Path) -> None:
    """Best effort: reload CRA assignments, visit dates and deviation counts into Neo4j."""
    from trial_ops_copilot.kg.loader import get_driver, refresh_dynamic

    try:
        with get_driver() as driver, closing(connect(db_path)) as conn:
            refresh_dynamic(driver, conn)
    except Exception as exc:  # Neo4j down must not undo a committed CTMS write
        log.warning("CTMS updated but the Knowledge Graph was not refreshed: %s", exc)


def build_server(
    db_path: Path,
    today: Callable[[], date] = date.today,
    on_write: Callable[[Path], None] | None = refresh_knowledge_graph,
) -> MCPServer:
    mcp = MCPServer(
        "trial-ops-actions",
        instructions=(
            "Write actions on the clinical trial management system (CTMS) of a CRO. Every call "
            "is checked against our SOPs; read the warnings in each result and tell the user."
        ),
    )

    def run(fn: Callable, *args, **kwargs):
        try:
            with closing(connect(db_path)) as conn:
                result = fn(conn, *args, today=today(), **kwargs)
        except ActionError as exc:
            raise ToolError(str(exc)) from exc
        if on_write:
            on_write(db_path)
        return result

    @mcp.tool(annotations=WRITE)
    def schedule_monitoring_visit(
        site_code: SiteCode,
        cra: CraRef,
        visit_date: Annotated[date, Field(description="Visit date, ISO format YYYY-MM-DD")],
        visit_type: Annotated[
            VisitType, Field(description="SIV initiation, IMV interim (default), COV close-out")
        ] = "IMV",
        notes: Annotated[str | None, Field(description="Optional note for the visit")] = None,
    ) -> VisitScheduled:
        """Schedule a monitoring visit at a site with a CRA.

        Fails if the date is in the past, the CRA is based in another country, or the site
        already has a visit that day. Resolve relative dates ("next Tuesday") before calling.
        """
        return run(
            actions.schedule_monitoring_visit,
            site_code,
            cra,
            visit_date,
            visit_type=visit_type,
            notes=notes,
        )

    @mcp.tool(annotations=WRITE)
    def log_protocol_deviation(
        site_code: SiteCode,
        description: Annotated[str, Field(description="What happened, in one or two sentences")],
        severity: Annotated[
            Severity,
            Field(
                description="minor: no impact on safety/rights/data; major: may affect them; "
                "critical: significant impact or suspected misconduct (SOP-DEV-002 §3)"
            ),
        ],
        identified_on: Annotated[
            date | None, Field(description="Date identified (YYYY-MM-DD); default today")
        ] = None,
        reported_by: Annotated[str | None, Field(description="CRA id or name")] = None,
    ) -> DeviationLogged:
        """Record a protocol deviation at a site, with its severity.

        The result reminds follow-up duties from the SOPs (CTM notice for critical ones, CAPA
        plan, increased monitoring when a site accumulates major deviations).
        """
        return run(
            actions.log_protocol_deviation,
            site_code,
            description,
            severity,
            identified_on=identified_on,
            reported_by=reported_by,
        )

    @mcp.tool(annotations=WRITE)
    def assign_cra(
        site_code: SiteCode,
        cra: CraRef,
        role: Annotated[Role, Field(description="'primary' or 'backup'")],
    ) -> CraAssigned:
        """Assign a CRA to a site as primary or backup, replacing the current one in that role.

        The CRA must be based in the site's country, and primary and backup must be different
        people (SOP-ACT-003 §2).
        """
        return run(actions.assign_cra, site_code, cra, role)

    @mcp.tool(annotations=WRITE)
    def reassign_cra(
        from_cra: Annotated[str, Field(description="CRA who hands the sites over (id or name)")],
        to_cra: Annotated[str, Field(description="CRA who takes them (id or name)")],
        role: Annotated[Role, Field(description="Which assignments move")] = "primary",
        site_codes: Annotated[
            list[str] | None,
            Field(description="Only these sites; omit to move all of from_cra's sites"),
        ] = None,
    ) -> CraReassigned:
        """Hand over a CRA's sites to another CRA, e.g. when a CRA goes on leave.

        Moves every site where from_cra has the given role (or only site_codes). Sites in
        another country, or where to_cra already has the other role, are skipped with the
        reason (SOP-ACT-003 §2).
        """
        return run(actions.reassign_cra, from_cra, to_cra, role=role, site_codes=site_codes)

    return mcp
