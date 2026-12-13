"""Seed the simulated CTMS from the public study snapshot plus fictional CRAs.

Everything person-related here is invented. The seed is deterministic (fixed random seed and
a reference date), so the demo and the tests always see the same data.

Run:  uv run python -m trial_ops_copilot.ctms.seed
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import unicodedata
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from trial_ops_copilot.ctms.db import connect, init_schema

DEFAULT_SNAPSHOT = Path("data/trials/studies.json")
DEFAULT_DB = Path("data/ctms/ctms.db")

# The demo script talks about one site, always made overdue (10 weeks without a visit):
# the first Argentine site of an active phase 3 asthma study (see `demo_site_code`).
DEMO_COUNTRY = "Argentina"
DEMO_CONDITION = "asthma"
DEMO_OVERDUE_WEEKS = 10
# Routine visits are due every 8 weeks (see data/docs/sops/SOP-MON-001).
OVERDUE_AFTER_WEEKS = 8

# Fictional CRA names per country. "Ana Ruiz" is used by the demo script.
FICTIONAL_CRAS: dict[str, list[str]] = {
    "Argentina": ["Ana Ruiz", "Martín Sosa", "Lucía Ferreyra"],
    "Spain": ["Carmen Vidal", "Javier Ortega"],
    "Mexico": ["Sofía Herrera", "Diego Ramírez"],
    "Poland": ["Katarzyna Nowak", "Piotr Zieliński"],
}
FALLBACK_NAMES = ["Alex Morgan", "Sam Taylor", "Jordan Lee"]


def _email(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return ascii_name.replace(" ", ".") + "@example.com"


def demo_site_code(studies: list[dict[str, Any]]) -> str:
    """Site used by the demo script: the lowest-coded site in DEMO_COUNTRY of an active
    phase 3 study about DEMO_CONDITION. Falls back to the lowest site code overall."""
    candidates = [
        site["site_code"]
        for s in studies
        if s["status"] != "COMPLETED"
        and "PHASE3" in (s.get("phases") or [])
        and any(DEMO_CONDITION in c.lower() for c in s.get("conditions", []))
        for site in s["sites"]
        if site["country"] == DEMO_COUNTRY
    ]
    if candidates:
        return min(candidates)
    return min(site["site_code"] for s in studies for site in s["sites"])


def seed(
    conn: sqlite3.Connection,
    studies: list[dict[str, Any]],
    today: date,
    rng_seed: int = 42,
) -> dict[str, int]:
    """Fill an empty CTMS. Returns row counts per table."""
    rng = random.Random(rng_seed)
    init_schema(conn)
    demo_code = demo_site_code(studies)

    # Studies and sites from the public snapshot
    for s in studies:
        conn.execute(
            "INSERT INTO studies (nct_id, title, phase) VALUES (?, ?, ?)",
            (s["nct_id"], s["title"], ", ".join(s.get("phases") or []) or None),
        )
        for site in s["sites"]:
            conn.execute(
                "INSERT INTO sites (site_code, site_key, nct_id, facility, city, country) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    site["site_code"],
                    site["site_key"],
                    s["nct_id"],
                    site["facility"],
                    site["city"],
                    site["country"],
                ),
            )

    # Fictional CRAs for every country present
    countries = sorted({site["country"] for s in studies for site in s["sites"]})
    cras_by_country: dict[str, list[str]] = {}
    n = 0
    for country in countries:
        names = FICTIONAL_CRAS.get(country, FALLBACK_NAMES)
        for name in names:
            n += 1
            cra_id = f"CRA-{n:02d}"
            conn.execute(
                "INSERT INTO cras (cra_id, name, email, country) VALUES (?, ?, ?, ?)",
                (cra_id, name, _email(name), country),
            )
            cras_by_country.setdefault(country, []).append(cra_id)

    # Assignments: primary round-robin within the country, backup = next CRA in that country
    sites = conn.execute("SELECT site_code, country FROM sites ORDER BY site_code").fetchall()
    counters: dict[str, int] = {}
    primary_of: dict[str, str] = {}
    for row in sites:
        pool = cras_by_country[row["country"]]
        i = counters.get(row["country"], 0)
        counters[row["country"]] = i + 1
        primary = pool[i % len(pool)]
        primary_of[row["site_code"]] = primary
        assigned_on = (today - timedelta(days=rng.randint(120, 400))).isoformat()
        conn.execute(
            "INSERT INTO site_assignments VALUES (?, ?, 'primary', ?)",
            (row["site_code"], primary, assigned_on),
        )
        if len(pool) > 1:
            backup = pool[(i + 1) % len(pool)]
            conn.execute(
                "INSERT INTO site_assignments VALUES (?, ?, 'backup', ?)",
                (row["site_code"], backup, assigned_on),
            )

    # Visit history: SIV long ago, then routine IMVs. ~15% of sites end up overdue.
    for row in sites:
        code, cra = row["site_code"], primary_of[row["site_code"]]
        if code == demo_code:
            weeks_since_last = DEMO_OVERDUE_WEEKS
        elif rng.random() < 0.15:
            weeks_since_last = rng.randint(OVERDUE_AFTER_WEEKS + 1, 14)
        else:
            weeks_since_last = rng.randint(1, OVERDUE_AFTER_WEEKS - 1)
        last = today - timedelta(weeks=weeks_since_last, days=rng.randint(0, 3))
        history = [last - timedelta(weeks=7 * k) for k in range(rng.randint(1, 3), -1, -1)]
        siv = history[0] - timedelta(weeks=8)
        conn.execute(
            "INSERT INTO monitoring_visits (site_code, cra_id, visit_date, visit_type, status) "
            "VALUES (?, ?, ?, 'SIV', 'completed')",
            (code, cra, siv.isoformat()),
        )
        for d in history:
            conn.execute(
                "INSERT INTO monitoring_visits (site_code, cra_id, visit_date, visit_type, status)"
                " VALUES (?, ?, ?, 'IMV', 'completed')",
                (code, cra, d.isoformat()),
            )

    # A few open deviations
    examples = [
        ("Informed consent signed after the first study procedure", "major"),
        ("Visit 4 performed out of the protocol window (+3 days)", "minor"),
        ("Temperature excursion in IMP storage not reported within 24 h", "major"),
        ("Missing source document for concomitant medication", "minor"),
    ]
    for row in rng.sample(list(sites), k=min(6, len(sites))):
        desc, sev = rng.choice(examples)
        conn.execute(
            "INSERT INTO protocol_deviations (site_code, reported_on, description, severity, "
            "reported_by) VALUES (?, ?, ?, ?, ?)",
            (
                row["site_code"],
                (today - timedelta(days=rng.randint(3, 60))).isoformat(),
                desc,
                sev,
                primary_of[row["site_code"]],
            ),
        )

    conn.commit()
    tables = ["studies", "sites", "cras", "site_assignments", "monitoring_visits"]
    tables.append("protocol_deviations")
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--today", type=date.fromisoformat, default=date.today())
    args = ap.parse_args(argv)

    if not args.snapshot.exists():
        raise SystemExit(
            f"{args.snapshot} not found. Run `uv run python -m trial_ops_copilot.data.ctgov` first."
        )
    if args.db.exists():
        args.db.unlink()  # always rebuild from scratch
    studies = json.loads(args.snapshot.read_text())
    with connect(args.db) as conn:
        counts = seed(conn, studies, today=args.today)
    print(f"Seeded {args.db}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"Demo site (overdue on purpose): {demo_site_code(studies)}")


if __name__ == "__main__":
    main()
