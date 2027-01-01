"""Synthetic coverage checks. No market archives or network."""

import gzip
import json

import numpy as np
import pandas as pd

from scripts import audit_early_market_history as audit


def test_missing_shares_are_not_filled_from_future_or_unverified_legacy_records():
    dates = pd.bdate_range(end="2020-01-02", periods=241).strftime("%Y-%m-%d").tolist()
    codes = ["sh.600000", "sh.600001", "sh.600002", "sh.600003"]
    bars = np.ones((len(codes), len(dates), 9))
    bars[:, :, 8] = 0
    event = dict(notice=dates[1], change=dates[1], effective=dates[1], shares=100, listed=80)
    book = {c: [event] for c in codes}
    book[codes[0]] = [dict(event, notice=dates[-1])]
    book[codes[1]] = [dict(event, effective="2020-01-03")]
    bad = np.zeros(bars.shape[:2], dtype=bool)
    bad[:3, -2] = True
    result = audit.signal_check(codes, dates, bars, bad, book, {}, {codes[0]: [event]})
    first = result["2020"]
    assert first["share_status"] == {"ok": 2, "no_disclosure": 2}
    assert first["as_is"] == first["blocked_rights"] == 1
    assert result["fully_covered_by_legacy"] == result["still_missing"] == 1


def test_eligibility_does_not_use_records_after_signal():
    dates = pd.bdate_range(end="2020-01-03", periods=242).strftime("%Y-%m-%d").tolist()
    codes = [f"sh.60000{i}" for i in range(5)]
    bars = np.ones((5, len(dates), 9))
    bars[:, :, 8] = 0
    bars[0, -1, 7] = 0
    bars[1, -2, 8] = 1
    bars[2, -120, 7] = 0
    bars[3, 0, 3] = np.nan
    result = audit.signal_check(
        codes,
        dates,
        bars,
        np.zeros(bars.shape[:2], dtype=bool),
        {c: [] for c in codes},
        {codes[4]: dates[-2]},
        {},
    )
    assert result["2020"]["examples"] == [codes[0]]


def test_snapshot_keeps_suspended_stock_and_detects_absent_code(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.raw, "ROOT", tmp_path)
    folder = tmp_path / "research/short_term_reversal_v2/bundle_2026-11-05_retry1"
    folder.mkdir(parents=True)
    day = "2019-12-31"
    rows = [["sh.600000", "0"], ["sz.000001", "1"], ["sh.000001", "1"]]
    with gzip.open(folder / "universe.json.gz", "wt") as f:
        json.dump(dict(start=day, end=day, rows=rows), f)
    result = audit.snapshot(["sh.600000", "sz.000001"], [day], np.array([[0], [np.nan]]))
    assert result["observed"] == 1
    assert result["missing"] == ["sz.000001"]
    assert result["status_diff"] == 0
