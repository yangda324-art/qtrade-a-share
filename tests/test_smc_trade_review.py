from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from qtrade.backtest.smc_accounting import run_smc_accounting
from qtrade.backtest.smc_trade_review import attribute_run, compare_setups, held_path

CODE = "sh.600000"
DAYS = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"]


def fixture(mode="stop"):
    rows = [dict(session_date=d, vendor_code=CODE, adjustflag="3", open=10., high=10.1, low=9.9,
                 close=10., preclose=10., volume=1000000, amount=10000000, vendor_trade_status="1",
                 vendor_is_st="0", observed_activity_blocked=False) for d in DAYS]
    if mode == "stop":
        rows[2].update(low=9.4)
    elif mode == "partial":
        rows[1].update(volume=20000)
        rows[2].update(low=9.4)
    elif mode == "T1":
        rows[1].update(low=9.4)
    elif mode == "profit":
        rows[2].update(open=10.5, high=10.8, low=10.4, close=10.7)
        rows[3].update(open=10.8, high=11.7, low=10.7, close=11.5, preclose=10.7)
        rows[4].update(open=11.4, high=11.5, low=11.3, close=11.4, preclose=11.5)
        rows[5].update(open=11.4, high=11.5, low=11.3, close=11.4, preclose=11.4)
    intent = dict(code=CODE, confirmed_on=DAYS[0], earliest_entry_session=DAYS[1], sweep_date=DAYS[0],
                  confirmation_close=10., confirmation_atr14=1., stop_reference=9.5, high5=10.2,
                  confirmation_high=10.1, kind="historical_research_intent_not_order")
    result = run_smc_accounting({CODE: pd.DataFrame(rows)}, [], {}, [intent], DAYS, start=DAYS[0], end=DAYS[-1])
    return result, [{"signals": [intent]}], {d: {CODE: r} for d, r in zip(DAYS, rows, strict=True)}


@pytest.mark.parametrize("mode", ["stop", "partial", "T1", "profit", "open"])
def test_original_cycle_nav_fees_and_trigger_slippage_reconcile(mode):
    raw, signals, bars = fixture(mode)
    original = copy.deepcopy((raw, signals, bars))
    result = attribute_run(raw, signals, bars, {})
    assert result["bridge"]["net_pnl"] == pytest.approx(raw["final_account"]["net_assets"] - 100000)
    assert result["bridge"]["slippage"] == pytest.approx(raw["modeled_slippage"])
    assert result["closed"]["count"] == raw["counts"]["round_trips"]
    assert result["daily_accounts_reconciled"] == len(DAYS)
    assert (raw, signals, bars) == original
    if mode == "stop":
        assert result["bridge"]["slippage"] < 20  # The stop/open difference is price loss, not slippage.
        assert result["cycles"][0]["terminal_reason"] == "stop"
    if mode == "open":
        assert result["cycles"][0]["closed"] is None
        assert result["cycles"][0]["ending_value"] > 0


@pytest.mark.parametrize("fault", ["attempt_count", "attempt_identity", "reference", "fees", "nav", "unknown", "action"])
def test_inconsistent_or_unsupported_archives_fail_closed(fault):
    raw, signals, bars = fixture()
    if fault == "attempt_count":
        raw["attempts"].pop()
    elif fault == "attempt_identity":
        raw["attempts"][0]["code"] = "sh.600001"
    elif fault == "reference":
        raw["attempts"][-1]["reference"] = "8"
    elif fault == "fees":
        raw["fees"] += 1
    elif fault == "nav":
        raw["daily_accounts"][-1]["net_assets"] += 1
    elif fault == "unknown":
        raw["performance"] = None
    else:
        raw["journal"].append({"kind": "dividend_paid"})
    with pytest.raises(ValueError):
        attribute_run(raw, signals, bars, {})


def test_exit_day_extremes_and_future_prices_are_excluded_from_path():
    raw, signals, bars = fixture()
    cycle = attribute_run(raw, signals, bars, {})["cycles"][0]
    original = held_path(cycle, DAYS, bars, {})
    bars[DAYS[2]][CODE]["high"] = 1000
    bars[DAYS[-1]][CODE]["close"] = 1000
    assert held_path(cycle, DAYS, bars, {}) == original
    assert original["last"] == DAYS[1]


def test_incomplete_three_day_window_is_not_false_no_failure_label():
    raw, signals, bars = fixture()
    signals[0]["signals"][0]["confirmation_high"] = 9.
    cycle = attribute_run(raw, signals, bars, {})["cycles"][0]
    assert cycle["path"]["close_below_confirmation_within_first3"] is None
    bars[DAYS[1]][CODE]["vendor_trade_status"] = "0"
    assert held_path(cycle, DAYS, bars, {})["status"] == "missing_or_halted_path"


def test_same_setup_match_requires_code_and_sweep_not_only_code():
    raw, signals, bars = fixture()
    cycles = attribute_run(raw, signals, bars, {})["cycles"]
    assert compare_setups(cycles, signals, raw)[0]["relation"] == "v1_same_sweep_filled"
    signals[0]["signals"][0]["sweep_date"] = DAYS[1]
    assert compare_setups(cycles, signals, raw)[0]["relation"] == "v1_no_signal_for_same_sweep"


def test_preparation_does_not_scan_or_rerun_strategy(monkeypatch):
    import qtrade.backtest.smc_accounting as accounting
    import qtrade.strategies.research_smc_v2 as strategy

    def forbidden(*args, **kwargs):
        raise AssertionError("No strategy execution during attribution")

    monkeypatch.setattr(accounting, "run_smc_accounting", forbidden)
    monkeypatch.setattr(strategy, "scan_symbol", forbidden)
    path = Path(__file__).resolve().parents[1] / "scripts/review_smc_trades.py"
    spec = importlib.util.spec_from_file_location("smc_review_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    protocol = runner.prepare_protocol()
    assert not protocol["strategy_rerun"] and not protocol["hypothesis_search"]
