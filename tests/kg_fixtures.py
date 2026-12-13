"""A small, hand-made snapshot that exercises every KG query."""

from datetime import date

TODAY = date(2026, 12, 13)


def site(code, country, city="City"):
    return {
        "site_code": code,
        "site_key": f"k{code}",
        "facility": f"Hospital {code}",
        "city": city,
        "country": country,
    }


STUDIES = [
    {
        "nct_id": "NCT00000001",
        "title": "Asthma phase 3 study",
        "sponsor": "GlaxoSmithKline",
        "status": "RECRUITING",
        "phases": ["PHASE3"],
        "enrollment": 300,
        "start_date": "2025-01",
        "completion_date": "2027-01",
        "conditions": ["Asthma"],
        "interventions": [{"name": "Drug A", "type": "DRUG"}],
        "sites": [site("0041", "Argentina", "Buenos Aires"), site("0042", "Argentina", "Rosario")],
    },
    {
        "nct_id": "NCT00000002",
        "title": "COPD phase 2/3 study",
        "sponsor": "GlaxoSmithKline",
        "status": "ACTIVE_NOT_RECRUITING",
        "phases": ["PHASE2", "PHASE3"],
        "conditions": ["Pulmonary Disease, Chronic Obstructive"],
        "interventions": [{"name": "Drug B", "type": "DRUG"}],
        "sites": [site("0043", "Argentina"), site("0101", "Spain", "Madrid")],
    },
    {
        "nct_id": "NCT00000003",
        "title": "Old completed asthma study",
        "sponsor": "GlaxoSmithKline",
        "status": "COMPLETED",
        "phases": ["PHASE3"],
        "conditions": ["Asthma"],
        "interventions": [],
        "sites": [site("0044", "Argentina")],
    },
]
