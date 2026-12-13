import json
from pathlib import Path

import httpx

from trial_ops_copilot.data import ctgov

FIXTURE = Path(__file__).parent / "fixtures" / "ctgov_page.json"
COUNTRIES = ["Argentina", "Spain"]
PERSON_KEYS = {"contacts", "centralContacts", "overallOfficials", "email", "phone"}


def raw_studies():
    return json.loads(FIXTURE.read_text())["studies"]


def all_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from all_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from all_keys(v)


def test_keeps_only_sites_in_wanted_countries():
    studies = ctgov.build_snapshot(raw_studies(), COUNTRIES)
    assert [s["nct_id"] for s in studies] == ["NCT90000001", "NCT90000002"]  # US-only dropped
    a = studies[0]
    assert {site["country"] for site in a["sites"]} == {"Argentina"}
    assert len(a["sites"]) == 2


def test_normalized_fields():
    a = ctgov.build_snapshot(raw_studies(), COUNTRIES)[0]
    assert a["phases"] == ["PHASE3"]
    assert a["sponsor"] == "GlaxoSmithKline"
    assert a["enrollment"] == 420
    assert a["interventions"] == [{"name": "Drug X", "type": "DRUG"}]


def test_no_person_level_fields_survive():
    studies = ctgov.build_snapshot(raw_studies(), COUNTRIES)
    assert not PERSON_KEYS & set(all_keys(studies))
    assert "Real Person" not in json.dumps(studies)
    assert "Site Contact" not in json.dumps(studies)


def test_site_codes_are_sequential_and_stable():
    first = ctgov.build_snapshot(raw_studies(), COUNTRIES)
    second = ctgov.build_snapshot(list(reversed(raw_studies())), COUNTRIES)
    codes = [s["site_code"] for st in first for s in st["sites"]]
    assert sorted(codes) == ["0001", "0002", "0003", "0004"]
    by_key = lambda snap: {s["site_key"]: s["site_code"] for st in snap for s in st["sites"]}  # noqa: E731
    assert by_key(first) == by_key(second)


def test_fetch_follows_pagination():
    pages = [
        {"studies": [{"id": 1}], "nextPageToken": "abc"},
        {"studies": [{"id": 2}]},
    ]
    seen_tokens = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_tokens.append(request.url.params.get("pageToken"))
        assert request.url.params["query.spons"] == "GlaxoSmithKline"
        assert "Location" in request.url.params["fields"]
        assert "Contact" not in request.url.params["fields"]
        return httpx.Response(200, json=pages[len(seen_tokens) - 1])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    got = list(ctgov.fetch_raw_studies("GlaxoSmithKline", "asthma", ["RECRUITING"], client))
    assert got == [{"id": 1}, {"id": 2}]
    assert seen_tokens == [None, "abc"]


def test_same_named_sites_in_same_city_get_distinct_keys():
    b = ctgov.build_snapshot(raw_studies(), COUNTRIES)[1]
    assert len(b["sites"]) == 2
    assert len({s["site_key"] for s in b["sites"]}) == 2


def test_filters_by_lead_sponsor_and_start_year():
    keep = ctgov.build_snapshot(raw_studies(), COUNTRIES, "GlaxoSmithKline", 2020)
    assert [s["nct_id"] for s in keep] == ["NCT90000001", "NCT90000002"]
    old_dropped = ctgov.build_snapshot(raw_studies(), COUNTRIES, "GlaxoSmithKline", 2022)
    assert [s["nct_id"] for s in old_dropped] == ["NCT90000001"]  # active studies always kept
    other = ctgov.build_snapshot(raw_studies(), COUNTRIES, "Someone Else", None)
    assert other == []
