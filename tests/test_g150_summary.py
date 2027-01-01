"""Public aggregates are sufficient to reproduce the headline numbers offline."""

from statistics import mean, stdev

import pytest

from scripts import check_g150_summary as report


def test_ratio_pools_observations_not_period_averages():
    rows = [
        {"n": "1", "sum_x": "2", "sum_x_squared": "4"},
        {"n": "2", "sum_x": "8", "sum_x_squared": "34"},
    ]
    values = [2, 3, 5]
    assert report.ratio(rows, "n", "x") == pytest.approx(
        (3, mean(values), mean(values) / stdev(values))
    )
    with pytest.raises(ValueError):
        report.ratio(rows[:1], "n", "x")


def test_published_metrics(capsys):
    report.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Rank IC 0.1121 | ICIR 0.5812 | positive 86/120 (71.67%)"
    assert [line.split() for line in lines[2:]] == [
        ["g150", "25.71%", "29.91%", "1.055"],
        ["equal", "19.13%", "12.91%", "1.269"],
        ["inverse", "17.87%", "10.33%", "1.271"],
        ["gmv", "15.04%", "7.28%", "1.233"],
        ["msr", "23.50%", "23.22%", "1.154"],
    ]


def test_duplicate_month_fails_closed(monkeypatch):
    ic, accounts = report.read("ic.csv"), report.read("monthly.csv")
    accounts[-1] = accounts[-6].copy()
    monkeypatch.setattr(report, "read", {"ic.csv": ic, "monthly.csv": accounts}.__getitem__)
    with pytest.raises(ValueError, match="month"):
        report.main()
