"""Fetch study-level data from the public ClinicalTrials.gov API (v2) and normalize it.

Only study-level and site-level fields are kept. Contacts, investigators and any other
person-level fields are dropped on purpose: every person in this project is fictional.

Run:  uv run python -m trial_ops_copilot.data.ctgov
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import httpx

API_URL = "https://clinicaltrials.gov/api/v2/studies"

DEFAULT_SPONSOR = "GlaxoSmithKline"
DEFAULT_CONDITIONS = ("asthma", "COPD")
DEFAULT_COUNTRIES = ("Argentina", "Spain", "Mexico", "Poland")
DEFAULT_STATUSES = (
    "RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "NOT_YET_RECRUITING",
    "ENROLLING_BY_INVITATION",
    "COMPLETED",
)
# Completed studies older than this are dropped to keep the demo graph small and recent.
DEFAULT_MIN_START_YEAR = 2020
DEFAULT_OUTPUT = Path("data/trials/studies.json")

# The only fields requested from the API. No contacts, officials or other personal data.
FIELDS = (
    "NCTId,BriefTitle,OverallStatus,Phase,StartDate,CompletionDate,LeadSponsorName,"
    "Condition,InterventionName,InterventionType,EnrollmentCount,"
    "LocationFacility,LocationCity,LocationCountry,LocationStatus"
)


def fetch_raw_studies(
    sponsor: str,
    condition: str,
    statuses: Iterable[str],
    client: httpx.Client,
    page_size: int = 100,
) -> Iterator[dict[str, Any]]:
    """Yield raw study records for one condition, following nextPageToken."""
    params: dict[str, Any] = {
        "query.spons": sponsor,
        "query.cond": condition,
        "filter.overallStatus": ",".join(statuses),
        "fields": FIELDS,
        "pageSize": page_size,
        "format": "json",
    }
    while True:
        resp = client.get(API_URL, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        yield from payload.get("studies", [])
        token = payload.get("nextPageToken")
        if not token:
            return
        params["pageToken"] = token


def site_key(nct_id: str, facility: str, city: str, country: str, ordinal: int = 1) -> str:
    """Stable identifier for a site within a study.

    Sponsors often list several sites with the same generic name in the same city
    (e.g. "GSK Investigational Site", Madrid), so `ordinal` tells them apart.
    """
    raw = f"{nct_id}|{facility}|{city}|{country}|{ordinal}".lower()
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def normalize_study(raw: dict[str, Any], countries: Iterable[str]) -> dict[str, Any] | None:
    """Keep study-level fields and the sites located in `countries`.

    Returns None when the study has no site in those countries.
    """
    wanted = {c.lower() for c in countries}
    p = raw.get("protocolSection", {})
    ident = p.get("identificationModule", {})
    status = p.get("statusModule", {})
    design = p.get("designModule", {})
    sponsor = p.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {})
    conditions = p.get("conditionsModule", {}).get("conditions", [])
    interventions = p.get("armsInterventionsModule", {}).get("interventions", [])
    locations = p.get("contactsLocationsModule", {}).get("locations", [])

    nct_id = ident.get("nctId")
    if not nct_id:
        return None

    sites = []
    seen: dict[tuple[str, str, str], int] = {}
    for loc in locations:
        country = loc.get("country", "")
        if country.lower() not in wanted:
            continue
        facility = loc.get("facility") or "Unnamed site"
        city = loc.get("city", "")
        ordinal = seen.get((facility, city, country), 0) + 1
        seen[(facility, city, country)] = ordinal
        sites.append(
            {
                "site_key": site_key(nct_id, facility, city, country, ordinal),
                "facility": facility,
                "city": city,
                "country": country,
                "status": loc.get("status"),
            }
        )
    if not sites:
        return None

    return {
        "nct_id": nct_id,
        "title": ident.get("briefTitle", ""),
        "sponsor": sponsor.get("name", ""),
        "status": status.get("overallStatus"),
        "phases": design.get("phases", []),
        "enrollment": design.get("enrollmentInfo", {}).get("count"),
        "start_date": status.get("startDateStruct", {}).get("date"),
        "completion_date": status.get("completionDateStruct", {}).get("date"),
        "conditions": conditions,
        "interventions": [
            {"name": i.get("name", ""), "type": i.get("type", "")} for i in interventions
        ],
        "sites": sorted(sites, key=lambda s: (s["country"], s["city"], s["facility"])),
    }


def assign_site_codes(studies: list[dict[str, Any]]) -> None:
    """Give every site a short human-friendly code ("0001", "0002", ...) in a stable order."""
    all_sites = sorted(
        (site for study in studies for site in study["sites"]),
        key=lambda s: (s["country"], s["city"], s["facility"], s["site_key"]),
    )
    for n, site in enumerate(all_sites, start=1):
        site["site_code"] = f"{n:04d}"


def keep_study(study: dict[str, Any], sponsor: str | None, min_start_year: int | None) -> bool:
    """Lead sponsor must match exactly (the API search also matches collaborators), and
    completed studies must have started in or after `min_start_year`."""
    if sponsor and study["sponsor"].lower() != sponsor.lower():
        return False
    if min_start_year and study["status"] == "COMPLETED":
        start = study.get("start_date") or ""
        return start[:4].isdigit() and int(start[:4]) >= min_start_year
    return True


def build_snapshot(
    raw_studies: Iterable[dict[str, Any]],
    countries: Iterable[str],
    sponsor: str | None = None,
    min_start_year: int | None = None,
) -> list[dict[str, Any]]:
    countries = list(countries)
    by_id: dict[str, dict[str, Any]] = {}
    for raw in raw_studies:
        study = normalize_study(raw, countries)
        if study and keep_study(study, sponsor, min_start_year):
            by_id[study["nct_id"]] = study  # the same study can match several conditions
    studies = sorted(by_id.values(), key=lambda s: s["nct_id"])
    assign_site_codes(studies)
    return studies


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sponsor", default=DEFAULT_SPONSOR)
    ap.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    ap.add_argument("--countries", nargs="+", default=list(DEFAULT_COUNTRIES))
    ap.add_argument("--statuses", nargs="+", default=list(DEFAULT_STATUSES))
    ap.add_argument("--min-start-year", type=int, default=DEFAULT_MIN_START_YEAR)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args(argv)

    with httpx.Client() as client:
        raw: list[dict[str, Any]] = []
        for cond in args.conditions:
            raw.extend(fetch_raw_studies(args.sponsor, cond, args.statuses, client))

    studies = build_snapshot(raw, args.countries, args.sponsor, args.min_start_year)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(studies, indent=2, ensure_ascii=False) + "\n")
    n_sites = sum(len(s["sites"]) for s in studies)
    print(f"Wrote {len(studies)} studies and {n_sites} sites to {args.output}")


if __name__ == "__main__":
    main()
