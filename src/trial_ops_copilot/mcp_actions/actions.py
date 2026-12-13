"""CTMS write actions with the business rules of our SOPs. Plain Python, no MCP here.

The MCP server (server.py) only publishes these functions. Keeping the rules here means they
are tested directly, and every client (agent, VS Code, MCP Inspector) gets the same checks.

Rules enforced (hard errors) and reminded (warnings in the result):
- schedule_monitoring_visit (SOP-MON-001 §5): no date in the past; the CRA must be active and
  based in the site's country; no second visit for the same site and day.
  Warning: site notified less than 5 business days ahead; CRA not assigned to the site.
- log_protocol_deviation (SOP-DEV-002 §4-5): not identified in the future.
  Warnings: critical -> tell the CTM within 24 h; >= 2 open major -> monitor every 4 weeks.
- assign_cra (SOP-ACT-003 §2): same country; primary and backup must be different people.
  Warning: another eligible CRA has fewer primary sites (workload balance).
"""

from __future__ import annotations

import sqlite3
import unicodedata
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field

VisitType = Literal["SIV", "IMV", "COV"]
Severity = Literal["minor", "major", "critical"]
Role = Literal["primary", "backup"]
NOTICE_BUSINESS_DAYS = 5


class ActionError(ValueError):
    """A rule was broken. The message says which one and how to fix the call."""


# --- results (become the tools' output schemas) ------------------------------------------


class VisitScheduled(BaseModel):
    visit_id: int
    site_code: str
    cra_id: str
    cra_name: str
    visit_date: date
    visit_type: VisitType
    status: Literal["scheduled"] = "scheduled"
    warnings: list[str] = Field(default_factory=list)


class DeviationLogged(BaseModel):
    deviation_id: int
    site_code: str
    severity: Severity
    identified_on: date
    reported_by: str | None
    open_deviations_at_site: int
    warnings: list[str] = Field(default_factory=list)


class CraAssigned(BaseModel):
    site_code: str
    role: Role
    cra_id: str
    cra_name: str
    previous_cra: str | None
    warnings: list[str] = Field(default_factory=list)


# --- lookups ---------------------------------------------------------------------------


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower().strip()


def _site(conn: sqlite3.Connection, site_code: str) -> sqlite3.Row:
    code = site_code.strip().zfill(4) if site_code.strip().isdigit() else site_code.strip()
    row = conn.execute("SELECT * FROM sites WHERE site_code = ?", (code,)).fetchone()
    if row is None:
        raise ActionError(f"Unknown site '{site_code}'. Site codes have four digits, e.g. '0006'.")
    return row


def _cra(conn: sqlite3.Connection, cra: str) -> sqlite3.Row:
    """Find a CRA by id ("CRA-01") or by name, ignoring case and accents."""
    rows = conn.execute("SELECT * FROM cras").fetchall()
    by_id = [r for r in rows if r["cra_id"].lower() == cra.strip().lower()]
    if by_id:
        return by_id[0]
    matches = [r for r in rows if _fold(cra) in _fold(r["name"])]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ActionError(f"Unknown CRA '{cra}'. Use a CRA id like 'CRA-01' or a full name.")
    names = ", ".join(f"{r['name']} ({r['cra_id']})" for r in matches)
    raise ActionError(f"'{cra}' matches several CRAs: {names}. Use the CRA id.")


def _role_at(conn: sqlite3.Connection, site_code: str, cra_id: str) -> str | None:
    row = conn.execute(
        "SELECT role FROM site_assignments WHERE site_code = ? AND cra_id = ?",
        (site_code, cra_id),
    ).fetchone()
    return row["role"] if row else None


def business_days_between(start: date, end: date) -> int:
    days, d = 0, start
    while d < end:
        d += timedelta(days=1)
        if d.weekday() < 5:
            days += 1
    return days


# --- actions ---------------------------------------------------------------------------


def schedule_monitoring_visit(
    conn: sqlite3.Connection,
    site_code: str,
    cra: str,
    visit_date: date,
    today: date,
    visit_type: VisitType = "IMV",
    notes: str | None = None,
) -> VisitScheduled:
    site = _site(conn, site_code)
    c = _cra(conn, cra)
    if visit_date < today:
        raise ActionError(
            f"{visit_date} is in the past (today is {today}). SOP-MON-001 §5.2: visits cannot "
            "be scheduled in the past."
        )
    if not c["active"]:
        raise ActionError(f"{c['name']} ({c['cra_id']}) is not an active CRA.")
    if c["country"] != site["country"]:
        raise ActionError(
            f"{c['name']} is based in {c['country']} but site {site['site_code']} is in "
            f"{site['country']}. SOP-MON-001 §5.2: the CRA must be based in the site's country "
            "(unless the CTM approves it in writing)."
        )
    clash = conn.execute(
        "SELECT visit_id FROM monitoring_visits WHERE site_code = ? AND visit_date = ? "
        "AND status = 'scheduled'",
        (site["site_code"], visit_date.isoformat()),
    ).fetchone()
    if clash:
        raise ActionError(
            f"Site {site['site_code']} already has a visit scheduled on {visit_date} "
            f"(visit {clash['visit_id']})."
        )

    warnings = []
    notice = business_days_between(today, visit_date)
    if notice < NOTICE_BUSINESS_DAYS:
        warnings.append(
            f"Only {notice} business day(s) of notice: SOP-MON-001 §5.3 asks to notify the site "
            f"at least {NOTICE_BUSINESS_DAYS} business days in advance."
        )
    if _role_at(conn, site["site_code"], c["cra_id"]) is None:
        warnings.append(f"{c['name']} is neither the primary nor the backup CRA of this site.")

    cur = conn.execute(
        "INSERT INTO monitoring_visits (site_code, cra_id, visit_date, visit_type, status, notes) "
        "VALUES (?, ?, ?, ?, 'scheduled', ?)",
        (site["site_code"], c["cra_id"], visit_date.isoformat(), visit_type, notes),
    )
    conn.commit()
    return VisitScheduled(
        visit_id=cur.lastrowid,
        site_code=site["site_code"],
        cra_id=c["cra_id"],
        cra_name=c["name"],
        visit_date=visit_date,
        visit_type=visit_type,
        warnings=warnings,
    )


def log_protocol_deviation(
    conn: sqlite3.Connection,
    site_code: str,
    description: str,
    severity: Severity,
    today: date,
    identified_on: date | None = None,
    reported_by: str | None = None,
) -> DeviationLogged:
    site = _site(conn, site_code)
    identified = identified_on or today
    if identified > today:
        raise ActionError(f"identified_on {identified} is in the future (today is {today}).")
    if not description.strip():
        raise ActionError("The deviation needs a description.")
    reporter = _cra(conn, reported_by) if reported_by else None

    cur = conn.execute(
        "INSERT INTO protocol_deviations (site_code, reported_on, description, severity, "
        "status, reported_by) VALUES (?, ?, ?, ?, 'open', ?)",
        (
            site["site_code"],
            identified.isoformat(),
            description.strip(),
            severity,
            reporter["cra_id"] if reporter else None,
        ),
    )
    conn.commit()
    open_rows = conn.execute(
        "SELECT severity FROM protocol_deviations WHERE site_code = ? AND status = 'open'",
        (site["site_code"],),
    ).fetchall()
    open_major = sum(r["severity"] == "major" for r in open_rows)

    warnings = []
    if severity == "critical":
        warnings.append(
            "Critical deviation: communicate it to the CTM within 24 hours "
            "(SOP-DEV-002 §4.2) and escalate to the Project Director (SOP-ESC-004)."
        )
    if severity in ("major", "critical"):
        warnings.append(
            "A CAPA plan must be agreed with the site within 15 business days (SOP-DEV-002 §5.1)."
        )
    if open_major >= 2:
        warnings.append(
            f"The site now has {open_major} open major deviations: increase "
            "monitoring to every 4 weeks (SOP-MON-001 §3.3)."
        )
    if business_days_between(identified, today) > 5:
        warnings.append(
            "Recorded more than 5 business days after it was identified (SOP-DEV-002 §4.2)."
        )

    return DeviationLogged(
        deviation_id=cur.lastrowid,
        site_code=site["site_code"],
        severity=severity,
        identified_on=identified,
        reported_by=reporter["name"] if reporter else None,
        open_deviations_at_site=len(open_rows),
        warnings=warnings,
    )


def assign_cra(
    conn: sqlite3.Connection, site_code: str, cra: str, role: Role, today: date
) -> CraAssigned:
    site = _site(conn, site_code)
    c = _cra(conn, cra)
    if not c["active"]:
        raise ActionError(f"{c['name']} ({c['cra_id']}) is not an active CRA.")
    if c["country"] != site["country"]:
        raise ActionError(
            f"{c['name']} is based in {c['country']} but site {site['site_code']} is in "
            f"{site['country']}. SOP-ACT-003 §2.2: both CRAs must be based in the site's country."
        )
    current = _role_at(conn, site["site_code"], c["cra_id"])
    if current == role:
        raise ActionError(f"{c['name']} is already the {role} CRA of site {site['site_code']}.")
    if current is not None:
        raise ActionError(
            f"{c['name']} is the {current} CRA of site {site['site_code']}: primary and backup "
            f"must be different people. Assign someone else as {current} first."
        )

    prev = conn.execute(
        "SELECT c.name FROM site_assignments a JOIN cras c USING (cra_id) "
        "WHERE a.site_code = ? AND a.role = ?",
        (site["site_code"], role),
    ).fetchone()
    conn.execute(
        "INSERT INTO site_assignments (site_code, cra_id, role, assigned_on) VALUES (?, ?, ?, ?) "
        "ON CONFLICT (site_code, role) DO UPDATE SET cra_id = excluded.cra_id, "
        "assigned_on = excluded.assigned_on",
        (site["site_code"], c["cra_id"], role, today.isoformat()),
    )
    conn.commit()

    warnings = []
    if role == "primary":
        rows = conn.execute(
            "SELECT c.cra_id, c.name, count(a.site_code) AS n FROM cras c "
            "LEFT JOIN site_assignments a ON a.cra_id = c.cra_id AND a.role = 'primary' "
            "WHERE c.country = ? AND c.active = 1 GROUP BY c.cra_id",
            (site["country"],),
        ).fetchall()
        load = {r["cra_id"]: r["n"] for r in rows}
        names = {r["cra_id"]: r["name"] for r in rows}
        lightest = min(load, key=lambda k: load[k])
        before = load[c["cra_id"]] - 1  # primary sites before this assignment
        if before > load[lightest]:
            warnings.append(
                f"{names[lightest]} has fewer primary sites ({load[lightest]}) than {c['name']} "
                f"({before} before this one). SOP-ACT-003 §2.3 prefers the CRA with the fewest."
            )
    if prev:
        warnings.append(
            f"Hand-over: {prev['name']} passes open action items and deviations to {c['name']} "
            "within 10 business days (SOP-ACT-003 §2.4)."
        )

    return CraAssigned(
        site_code=site["site_code"],
        role=role,
        cra_id=c["cra_id"],
        cra_name=c["name"],
        previous_cra=prev["name"] if prev else None,
        warnings=warnings,
    )


# --- Stage 7: added to the MCP server only; the agent picks it up with no change ----------


class SiteSkipped(BaseModel):
    site_code: str
    reason: str


class CraReassigned(BaseModel):
    from_cra: str
    to_cra: str
    role: Role
    reassigned_sites: list[str]
    skipped_sites: list[SiteSkipped] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def reassign_cra(
    conn: sqlite3.Connection,
    from_cra: str,
    to_cra: str,
    today: date,
    role: Role = "primary",
    site_codes: list[str] | None = None,
) -> CraReassigned:
    """Hand over a CRA's sites (all of them in `role`, or only `site_codes`) to another CRA.

    Typical use: a CRA goes on leave. Each site follows the same rules as assign_cra; sites
    that break one are skipped with the reason, the rest move in one transaction.
    """
    src, dst = _cra(conn, from_cra), _cra(conn, to_cra)
    if src["cra_id"] == dst["cra_id"]:
        raise ActionError("from_cra and to_cra are the same person.")
    if not dst["active"]:
        raise ActionError(f"{dst['name']} ({dst['cra_id']}) is not an active CRA.")

    held = [
        r["site_code"]
        for r in conn.execute(
            "SELECT site_code FROM site_assignments WHERE cra_id = ? AND role = ? "
            "ORDER BY site_code",
            (src["cra_id"], role),
        )
    ]
    if site_codes:
        wanted = [_site(conn, s)["site_code"] for s in site_codes]
        not_held = [s for s in wanted if s not in held]
        if not_held:
            raise ActionError(f"{src['name']} is not the {role} CRA of: {', '.join(not_held)}.")
        held = wanted
    if not held:
        raise ActionError(f"{src['name']} has no sites as {role} CRA.")

    moved: list[str] = []
    skipped: list[SiteSkipped] = []
    with conn:  # one transaction: all valid sites move, or none on an unexpected error
        for code in held:
            site = _site(conn, code)
            if site["country"] != dst["country"]:
                skipped.append(
                    SiteSkipped(
                        site_code=code,
                        reason=(
                            f"site in {site['country']}, {dst['name']} based in {dst['country']} "
                            "(SOP-ACT-003 §2.2)"
                        ),
                    )
                )
                continue
            other = _role_at(conn, code, dst["cra_id"])
            if other is not None:
                skipped.append(
                    SiteSkipped(
                        site_code=code,
                        reason=(
                            f"{dst['name']} is already the {other} CRA there; primary and "
                            "backup must differ (SOP-ACT-003 §2.1)"
                        ),
                    )
                )
                continue
            conn.execute(
                "UPDATE site_assignments SET cra_id = ?, assigned_on = ? "
                "WHERE site_code = ? AND role = ?",
                (dst["cra_id"], today.isoformat(), code, role),
            )
            moved.append(code)

    warnings = []
    if moved:
        warnings.append(
            f"Hand-over: {src['name']} passes open action items and deviations of "
            f"{len(moved)} site(s) to {dst['name']} within 10 business days (SOP-ACT-003 §2.4)."
        )
    if skipped:
        warnings.append(
            f"{len(skipped)} site(s) were not reassigned and still need a {role} CRA decision."
        )
    return CraReassigned(
        from_cra=src["name"],
        to_cra=dst["name"],
        role=role,
        reassigned_sites=moved,
        skipped_sites=skipped,
        warnings=warnings,
    )
