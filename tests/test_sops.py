from pathlib import Path

SOPS = Path(__file__).parents[1] / "data" / "docs" / "sops"


def test_sops_exist_and_are_marked_fictional():
    files = sorted(SOPS.glob("SOP-*.md"))
    assert len(files) >= 4
    for f in files:
        text = f.read_text()
        assert text.startswith("# SOP-")
        assert "Fictional procedure" in text


def test_monitoring_sop_matches_seed_rule():
    from trial_ops_copilot.ctms.seed import OVERDUE_AFTER_WEEKS

    text = (SOPS / "SOP-MON-001_monitoring_visits.md").read_text()
    assert f"more than **{OVERDUE_AFTER_WEEKS} weeks**" in text
