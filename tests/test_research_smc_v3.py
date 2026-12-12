from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from statistics import fmean

import pandas as pd
import pytest

from qtrade.backtest.smc_accounting import run_smc_accounting
from qtrade.backtest.smc_event_edge import core_observations
from qtrade.strategies import research_smc as original
from qtrade.strategies import research_smc_trace as trace
from qtrade.strategies import research_smc_v2 as v2
from qtrade.strategies import research_smc_v3 as v3

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    spec = importlib.util.spec_from_file_location("v3_fixture", ROOT / "tests/test_research_smc_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fixture()


def run(rows, days, index, **kw):
    return v3.scan_symbol(rows[0]["vendor_code"], rows, days, index, **kw)


def test_shared_thresholds_helpers_and_sweep_day_confirmation():
    rows, days, index = fixture()
    before = copy.deepcopy((rows, index, original.RULES))
    for name in ("RULES", "_bar", "_trend", "_week", "benchmark_regime"):
        assert getattr(v3, name) is getattr(v2, name)
    result = run(rows, days, index, end=days[140])
    s = result["signals"][0]
    assert s["confirmed_on"] == s["sweep_date"] == days[140]
    assert s["confirmation_close"] == 107.3 < s["sweep_high"]
    assert s["confirmation_level"] == s["l20"] < s["confirmation_close"]
    assert s["earliest_entry_session"] == days[141]
    assert s["confirmation_rule"] == v3.CONFIRMATION_RULE
    assert s["entry_expiry"] == "next_session_only"
    assert not v2.scan_symbol(rows[0]["vendor_code"], rows, days, index, end=days[140])["signals"]
    assert result["pending_at_end"] is None and result["orders"] == []
    assert (rows, index, original.RULES) == before


def test_atr_uses_new_confirmation_time_not_prior_atr_or_later_confirmation():
    rows, days, index = fixture()
    s = run(rows, days, index, end=days[140])["signals"][0]
    expected = fmean(original._bar(r)[0]["tr"] for r in rows[127:141])
    assert s["confirmation_atr14"] == pytest.approx(expected)
    assert s["confirmation_atr14"] != s["sweep_atr_prior14"]
    assert s["stop_reference"] == pytest.approx(rows[140]["low"] - .5 * expected)
    assert s["trend"]["prior_week_end"] == days[139]
    assert s["benchmark"]["close"] == index[140]["close"]


@pytest.mark.parametrize("fault", ["ex", "halt", "st", "missing", "reference", "amount", "benchmark", "daily", "weekly"])
def test_existing_filters_still_block_at_sweep_close(fault):
    rows, days, index = fixture()
    kw = {}
    if fault == "ex":
        kw["ex_dates"] = {days[140]}
    elif fault == "halt":
        rows[140]["vendor_trade_status"] = "0"
    elif fault == "st":
        rows[140]["vendor_is_st"] = "1"
    elif fault == "missing":
        rows.pop(140)
    elif fault == "reference":
        rows[140]["preclose"] -= 1
    elif fault == "amount":
        for r in rows[120:140]:
            r["amount"] = 1.
    elif fault == "benchmark":
        index.pop(140)
    elif fault == "daily":
        rows[140].update(open=104., close=104.5, low=104., high=107.5)
    else:
        # A prior suspension resets the complete-week window without changing
        # current shape data, so weekly gating must remain effective.
        rows[110]["vendor_trade_status"] = "0"
    assert not run(rows, days, index, end=days[140], **kw)["signals"]


def test_declined_sweep_does_not_wait_for_later_benchmark_recovery():
    rows, days, index = fixture()
    index[140].update(open=900., close=900., low=899., high=901.)
    result = run(rows, days, index, end=days[141])
    assert not result["signals"]
    assert any(e["kind"] == "confirmation_filtered" and "benchmark_not_above_ma" in e["reasons"]
               for e in result["events"])
    assert v2.scan_symbol(rows[0]["vendor_code"], rows, days, index, end=days[141])["signals"]


def test_prefix_invariance_including_later_lower_low_and_corporate_actions():
    rows, days, index = fixture()
    full = run(rows, days, index)
    for k in (139, 140, 141, 150):
        prefix = run(rows[:k+1], days, index[:k+1], end=days[k])
        assert prefix["signals"] == [s for s in full["signals"] if s["confirmed_on"] <= days[k]]
        assert prefix["events"] == [e for e in full["events"] if e["date"] <= days[k]]
    old = run(rows, days, index, end=days[140])
    rows[141]["low"] = 1.
    index[141]["close"] = 1.
    assert run(rows, days, index, end=days[140], ex_dates={days[145]}) == old


def test_core_shape_and_original_trend_oracle_agree_without_pending_gate():
    rows, days, index = fixture()
    # Consecutive fresh sweeps are allowed by immediate confirmation. This is
    # not pyramid permission; the accounting engine rejects an already held buy.
    rows[141]["low"] = 105.2
    code = rows[0]["vendor_code"]
    good = set()

    def observe(r):
        if r["phase"] == "trend" and not r["reasons"]:
            good.add(r["date"])

    trace.scan_symbol(code, rows, days, index, observe=observe)
    regime = original.benchmark_regime(days, index)
    expected = {r["date"] for r in core_observations(code, rows, days, set())
                if r["sweep"] and r["date"] in good and regime[r["date"]]["eligible"]}
    result = run(rows, days, index)
    assert {s["confirmed_on"] for s in result["signals"]} == expected
    assert {days[140], days[141]} <= expected
    account = run_smc_accounting({code: pd.DataFrame(rows)}, [], {}, result["signals"], days,
                                 start=days[0], end=days[143])
    assert sum(j["kind"] == "fill" and j["side"] == "buy" for j in account["journal"]) == 1
    assert account["counts"]["rejections"]["already_held_or_pending_entitlement"] == 1


def test_original_risk_T1_stop_and_retry_apply_to_v3_intent():
    rows, days, index = fixture()
    s = run(rows, days, index, end=days[140])["signals"][0]
    code = s["code"]
    rows[141]["low"] = s["stop_reference"] - .1
    result = run_smc_accounting({code: pd.DataFrame(rows)}, [], {}, [s], days, start=days[0], end=days[143])
    fills = [j for j in result["journal"] if j["kind"] == "fill"]
    assert fills[0]["date"] == days[141] and fills[0]["side"] == "buy"
    assert fills[1]["date"] == days[142] and fills[1]["side"] == "sell"
    assert result["counts"]["rejections"]["T1_or_bonus_listing_lock"] == 1
    assert original.entry_constraints(s, days[142], 107.)["reason"] == "not_exact_next_session"
    assert original.entry_constraints(s, days[141], 120.)["reason"] == "gap_above_chase_limit"
    rejected = {**s, "stop_reference": 90.}
    result = run_smc_accounting({code: pd.DataFrame(rows)}, [], {}, [rejected], days, start=days[0], end=days[143])
    assert result["counts"]["rejections"] == {"stop_distance_too_wide": 1}
    assert result["counts"]["fills"] == 0


def test_final_calendar_signal_never_fills_at_the_confirmation_close():
    rows, days, index = fixture()
    rows, days, index = rows[:141], days[:141], index[:141]
    s = run(rows, days, index)["signals"][0]
    assert s["earliest_entry_session"] is None
    result = run_smc_accounting({s["code"]: pd.DataFrame(rows)}, [], {}, [s], days, start=days[0], end=days[-1])
    assert result["counts"]["fills"] == 0


@pytest.mark.parametrize("fault", ["duplicate", "adjustment", "code", "order", "calendar", "budget"])
def test_input_guards_remain_fail_closed(fault):
    rows, days, index = fixture()
    if fault == "duplicate":
        rows.insert(1, rows[0])
    elif fault == "adjustment":
        rows[0]["adjustflag"] = "2"
    elif fault == "code":
        rows[-1]["vendor_code"] = "sh.600999"
    elif fault == "order":
        rows.reverse()
    elif fault == "calendar":
        days.reverse()
    else:
        rows *= 10
    with pytest.raises(ValueError):
        run(rows, days, index)
