from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

from qtrade.backtest.smc_entry_quality import (
    FEATURES,
    PRIMARY,
    confirmation_information,
    opening_information,
    post_entry_outcome,
    study_period,
    summarize,
)
from qtrade.backtest.smc_trade_review import attribute_run

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def signal_fixture():
    v2 = module("v2_fixtures", "tests/test_research_smc_v2.py")
    rows, days, index = v2.fixture()
    signal = v2.run(rows, days, index, end=days[141])["signals"][0]
    bars = {r["session_date"]: {r["vendor_code"]: r} for r in rows}
    return signal, days, bars, {r["date"]: r for r in index}


def cycle_fixture(mode="stop"):
    fixture = module("review_fixtures", "tests/test_smc_trade_review.py")
    raw, scans, bars = fixture.fixture(mode)
    review = attribute_run(raw, scans, bars, {})
    return review["cycles"][0], fixture.DAYS, bars


def outcome(cycle, days, bars, events=None, delistings=None):
    return post_entry_outcome(cycle, days, bars, events or [], delistings or {}, days[-1])


def test_features_reproduce_causal_signal_and_have_explicit_timing():
    s, days, bars, bench = signal_fixture()
    before = copy.deepcopy((s, days, bars, bench))
    info = confirmation_information(s, days, bars, [], bench)
    assert info["prefix_signal_matches"] and info["available_at"] == days[141] + "_after_close"
    assert info["prior_completed_week_end"] == days[139]
    assert info["price_history_last"] == days[141]
    assert info["values"]["old_high5_margin"] < 0
    assert info["values"]["confirmation_age"] == 1
    assert set(info["values"]) == set(FEATURES)
    assert (s, days, bars, bench) == before


def test_future_bars_events_and_end_of_entry_day_cannot_change_features():
    s, days, bars, bench = signal_fixture()
    original = confirmation_information(s, days, bars, [], bench)

    class PastOnly(dict):
        def get(self, day, *args):
            assert day <= s["confirmed_on"], "future data accessed"
            return super().get(day, *args)

        def __getitem__(self, day):
            assert day <= s["confirmed_on"], "future data accessed"
            return super().__getitem__(day)

    events = [{"code": s["code"], "ex_date": days[145]}]
    assert confirmation_information(s, days, PastOnly(bars), events, PastOnly(bench)) == original


@pytest.mark.parametrize("field", ["confirmation_close", "high5", "stop_reference"])
def test_forged_archived_feature_rejected(field):
    s, days, bars, bench = signal_fixture()
    s[field] *= 1.01
    with pytest.raises(ValueError, match="causal prefix"):
        confirmation_information(s, days, bars, [], bench)


def test_volume_baseline_excludes_confirmation_volume():
    s, days, bars, bench = signal_fixture()
    bars[s["confirmed_on"]][s["code"]]["volume"] *= 3
    info = confirmation_information(s, days, bars, [], bench)
    assert info["values"]["volume_vs_prior20"] == pytest.approx(3.)


def test_opening_features_read_only_open_and_not_preceding_close():
    s, days, bars, bench = signal_fixture()

    class OpenOnly(dict):
        def __getitem__(self, key):
            assert key == "open", "entry-day future/status data accessed"
            return super().__getitem__(key)

    got = opening_information(s, OpenOnly(open=108.))
    assert got["open"] == 108. and not got["is_preceding_close_feature"]
    assert "opening" in got["available_at"]
    assert got["gap_atr"] == pytest.approx((108.-s["confirmation_close"])/s["confirmation_atr14"])


@pytest.mark.parametrize("row", [None, {}, {"open": 0}, {"open": float("nan")}])
def test_unknown_open_never_becomes_zero_price(row):
    s, *_ = signal_fixture()
    assert opening_information(s, row) == {"status": "unknown", "reason": "missing_or_invalid_open"}


def test_closed_loss_before_first_sale_and_exit_ordering_separate():
    c, days, bars = cycle_fixture()
    got = outcome(c, days, bars)
    assert got["classification"] == PRIMARY
    assert got["last"] == days[1] and got["sessions"] == 1
    assert not got["close_reached_1r"] and not got["high_reached_1r"]
    bars[days[2]][c["code"]]["high"] = 100
    other = outcome(c, days, bars)
    assert other["max_high_gain_r"] == got["max_high_gain_r"]
    assert other["classification"] == PRIMARY
    assert other["first_sale_ordering"]["status"] == "high_1r_before_or_after_sale_unknown"


def test_open_exit_cannot_use_any_exit_day_price():
    c, days, bars = cycle_fixture("T1")
    assert c["exits"][0]["phase"] == "open"
    original = outcome(c, days, bars)
    bars.pop(c["exits"][0]["date"])
    assert outcome(c, days, bars) == original
    assert original["first_sale_ordering"]["status"] == "opening_exit_bar_excluded"


def test_high_only_1r_is_not_close_1r():
    c, days, bars = cycle_fixture()
    bars[c["opened"]][c["code"]]["high"] = 11.
    got = outcome(c, days, bars)
    assert got["high_reached_1r"] and not got["close_reached_1r"]
    assert got["classification"] == PRIMARY


def test_exact_1r_is_reached_not_rounding_based_on_display():
    c, days, bars = cycle_fixture()
    c["entry_price"], c["signal"]["stop_reference"] = 10., 9.5
    bars[c["opened"]][c["code"]].update(close=10.5, high=10.6)
    got = outcome(c, days, bars)
    assert got["max_close_gain_r"] == 1. and got["classification"] == "closed_loss_close_reached_1r"
    bars[c["opened"]][c["code"]]["close"] = 10.499999
    assert outcome(c, days, bars)["classification"] == PRIMARY


@pytest.mark.parametrize("issue", ["missing", "halt", "coordinate", "action", "delisting", "nan"])
def test_unknown_path_is_not_low_excursion(issue):
    c, days, bars = cycle_fixture()
    events, delistings = [], {}
    row = bars[c["opened"]][c["code"]]
    if issue == "missing":
        bars.pop(c["opened"])
    elif issue == "halt":
        row["vendor_trade_status"] = "0"
    elif issue == "coordinate":
        row["preclose"] = 5.
    elif issue == "action":
        events = [{"code": c["code"], "ex_date": c["opened"]}]
    elif issue == "delisting":
        delistings = {c["code"]: c["opened"]}
    else:
        row["close"] = float("nan")
    got = outcome(c, days, bars, events, delistings)
    assert got["classification"] == "closed_loss_path_unknown" and got["max_close_gain_r"] is None


def test_open_trade_not_classified_as_completed_failure():
    c, days, bars = cycle_fixture("open")
    assert c["net_pnl"] < 0
    got = outcome(c, days, bars)
    assert got["classification"] == "open_right_censored" and got["right_censored"]


def test_first_partial_sale_stops_whole_size_excursion_window():
    c, days, bars = cycle_fixture("partial")
    first = c["exits"][0]["date"]
    got = outcome(c, days, bars)
    for d in days:
        if d >= first:
            bars[d][c["code"]].update(high=100.)
    changed = outcome(c, days, bars)
    assert got["max_close_gain_r"] == changed["max_close_gain_r"]
    assert got["max_high_gain_r"] == changed["max_high_gain_r"]
    assert got["last"] < first


def test_short_no_early_break_is_unknown_not_false():
    c, days, bars = cycle_fixture()
    c["signal"]["confirmation_high"] = 9.
    assert outcome(c, days, bars)["early_close_below_confirmation_first3"] is None


def test_win_and_flat_are_kept_as_comparators():
    c, days, bars = cycle_fixture()
    c["net_pnl"] = 1.
    assert outcome(c, days, bars)["classification"] == "closed_win"
    c["net_pnl"] = 0.
    assert outcome(c, days, bars)["classification"] == "closed_flat"


def test_signal_and_trade_denominators_preserved_and_no_account_rerun(monkeypatch):
    import pandas as pd

    import qtrade.backtest.smc_accounting as accounting
    s, days, bars, bench = signal_fixture()
    rows = [bars[d][s["code"]] for d in days]
    raw = accounting.run_smc_accounting({s["code"]: pd.DataFrame(rows)}, [], {}, [s], days,
                                       start=days[0], end=days[143])
    before = copy.deepcopy(raw)
    def forbidden(*args, **kwargs):
        raise AssertionError("No new account backtest in diagnosis")
    monkeypatch.setattr(accounting, "run_smc_accounting", forbidden)
    got = study_period([{"signals": [s]}], raw, days, bars, [], {}, bench)
    assert got["summary"]["signals"] == 1 and got["account_backtests"] == 0
    assert got["records"][0]["group"] == "open_right_censored"
    assert raw == before


def test_empty_group_and_missing_features_are_not_zero_returns():
    assert summarize([])["net_pnl"] is None
    r = {"code": "x", "confirmed_on": "2020-01-02", "entered": None, "post_entry_outcome": None,
         "known_at_confirmation": {"values": {k: 0. if k == "old_high5_margin" else None for k in FEATURES}}}
    got = summarize([r])
    assert got["features"]["return5"] == {"n": 0, "missing": 1, "median": None, "min": None, "max": None}
    assert got["net_pnl"] is None


@pytest.mark.parametrize("mode", ["rejected", "boundary"])
def test_unfilled_signal_kept_without_fictional_trade_pnl(mode):
    import pandas as pd

    from qtrade.backtest.smc_accounting import run_smc_accounting

    s, days, bars, bench = signal_fixture()
    if mode == "rejected":
        # A valid prior-close signal can still be rejected for an excessive opening gap.
        bars[days[142]][s["code"]]["open"] = 120.
        bars[days[142]][s["code"]]["high"] = 121.
    end = days[141] if mode == "boundary" else days[143]
    rows = [bars[d][s["code"]] for d in days]
    raw = run_smc_accounting({s["code"]: pd.DataFrame(rows)}, [], {}, [s], days, start=days[0], end=end)
    got = study_period([{"signals": [s]}], raw, days, bars, [], {}, bench)
    r = got["records"][0]
    assert r["post_entry_outcome"] is None and r["group"] == "not_filled"
    assert got["groups"]["not_filled"]["net_pnl"] is None
    assert got["summary"]["signals"] == 1 and got["summary"]["entry_dates"] == 0
    if mode == "boundary":
        assert r["observed_at_entry_open"] == {"status": "unknown", "reason": "period_boundary"}
    else:
        assert r["execution_status"] == "rejected"


def test_duplicate_signals_rejected_before_diagnosis():
    s, days, bars, bench = signal_fixture()
    with pytest.raises(ValueError, match="duplicate"):
        study_period([{"signals": [s, s]}], {}, days, bars, [], {}, bench)


def test_unknown_exit_day_does_not_make_pre_sale_path_unknown():
    c, days, bars = cycle_fixture()
    bars.pop(c["exits"][0]["date"])
    got = outcome(c, days, bars)
    assert got["status"] == "complete"
    assert got["first_sale_ordering"]["status"] == "unknown_exit_bar"


def test_prepare_cannot_decode_data_scan_or_trade(monkeypatch):
    import qtrade.backtest.smc_accounting as accounting
    import qtrade.data.research_dataset as dataset
    import qtrade.strategies.research_smc_v2 as strategy

    def forbidden(*args, **kwargs):
        raise AssertionError("prepare must only pin definitions/inputs")
    monkeypatch.setattr(accounting, "run_smc_accounting", forbidden)
    monkeypatch.setattr(dataset, "load_reviewed_cohort", forbidden)
    monkeypatch.setattr(strategy, "scan_symbol", forbidden)
    runner = module("quality_runner", "scripts/study_smc_entry_quality.py")
    protocol = runner.prepare_protocol()
    assert not protocol["parameter_search"] and protocol["account_backtests"] == 0
