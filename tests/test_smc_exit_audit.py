from copy import deepcopy

import pandas as pd
import pytest

from qtrade.backtest.cohort_attribution import index_bars
from qtrade.backtest.smc_accounting import run_smc_accounting
from qtrade.backtest.smc_exit_audit import audit_cycle

CODE = "sh.600000"


def fixture(kind="ma"):
    days = pd.bdate_range("2024-01-02", periods=90).strftime("%Y-%m-%d").tolist()
    rows = [dict(session_date=d, vendor_code=CODE, adjustflag="3", open=10., high=10.1,
                 low=9.9, close=10., preclose=10., volume=1000000, amount=10000000,
                 vendor_trade_status="1", vendor_is_st="0", observed_activity_blocked=False) for d in days]
    if kind == "ma":
        rows[65]["close"] = 9.95
    elif kind == "T1":
        rows[62]["low"] = 9.4
    elif kind == "stop":
        rows[63].update(low=9.4, high=11.7)
    elif kind == "targets":
        rows[63].update(open=10.5, low=10.4, high=10.8, close=10.7)
        rows[64].update(open=10.8, low=10.7, high=11.7, close=11.5)
    elif kind in {"limit_retry", "halt_retry"}:
        rows[62]["low"] = 9.4
        if kind == "limit_retry":
            rows[63].update(open=9., low=9.)
        else:
            rows[63].update(vendor_trade_status="0", observed_activity_blocked=True)
    elif kind == "partial":
        rows[62]["volume"] = 20000
        rows[63]["low"] = 9.4
    elif kind != "time":
        raise ValueError(kind)
    for i in range(1, len(rows)):
        rows[i]["preclose"] = rows[i - 1]["close"]
    signal = dict(code=CODE, confirmed_on=days[61], earliest_entry_session=days[62], confirmation_close=10.,
                  confirmation_atr14=1., stop_reference=9.5, kind="historical_research_intent_not_order")
    frames = {CODE: pd.DataFrame(rows)}
    result = run_smc_accounting(frames, [], {}, [signal], days, start=days[60], end=days[-1])
    buy = next(j for j in result["journal"] if j["side"] == "buy")
    sells = [j for j in result["journal"] if j["side"] == "sell"]
    assert sum(s["quantity"] for s in sells) == buy["quantity"]
    cycle = dict(code=CODE, opened=buy["date"], closed=sells[-1]["date"], signal=signal,
                 entry_quantity=buy["quantity"], net_pnl=result["completed_trade_pnls"][0])
    return dict(cycle=cycle, result=result, calendar=days, by_day=index_bars(frames), events=[], delistings={})


@pytest.mark.parametrize("kind", ["ma", "T1", "stop", "targets", "limit_retry", "halt_retry", "partial", "time"])
def test_unchanged_engine_paths_match_independent_daily_audit(kind):
    data = fixture(kind)
    before = deepcopy(data)
    audit = audit_cycle(**data)
    assert audit["status"] == "verified_under_frozen_model"
    assert not audit["findings"]
    assert data == before
    if kind == "ma":
        decision, sale = audit["daily"][-2:]
        assert decision["expected_decisions"][0]["exit"] == "ma60"
        assert decision["expected_attempts"] == []
        assert sale["expected_attempts"][0]["phase"] == "open"
        assert decision["ma60"] == pytest.approx((59 * 10 + 9.95) / 60)
        assert not sale["intraday_position_present"]
    if kind == "T1":
        assert audit["daily"][0]["expected_attempts"][-1]["reason"] == "T1_or_bonus_listing_lock"
        assert audit["daily"][1]["pending_at_open"] == "stop"
    if kind == "stop":
        assert audit["daily"][-1]["touches_while_held"] == dict(stop=True, target2=True, target3=True)
        assert audit["daily"][-1]["expected_decisions"][0]["exit"] == "stop"
    if kind == "partial":
        assert audit["daily"][-2]["expected_attempts"][0]["status"] == "partial"
        assert audit["daily"][-1]["expected_attempts"][0]["desired"] == 700
    if kind == "time":
        assert audit["daily"][-2]["holding_session"] == 20
        assert audit["daily"][-1]["holding_session"] == 21


@pytest.mark.parametrize("problem", ["missed_ma", "same_day_close_fill", "wrong_price", "wrong_quantity", "duplicate_attempt",
                                      "lost_retry", "missed_target", "inventory", "wrong_pnl"])
def test_detects_corrupted_archived_behavior(problem):
    data = fixture("T1" if problem == "lost_retry" else "ma")
    result, days = data["result"], data["calendar"]
    if problem == "missed_ma":
        result["exit_decisions"] = []
    elif problem == "same_day_close_fill":
        result["attempts"][-1]["date"] = days[65]
    elif problem == "wrong_price":
        result["journal"][-1]["price"] = "10.02"
    elif problem == "wrong_quantity":
        result["attempts"][-1]["filled"] -= 100
    elif problem == "duplicate_attempt":
        result["attempts"].append(dict(result["attempts"][-1]))
    elif problem == "lost_retry":
        result["attempts"].pop()
    elif problem == "missed_target":
        data["by_day"][days[63]][CODE]["high"] = 11.05
    elif problem == "inventory":
        next(s for s in result["daily_accounts"] if s["date"] == days[62])["positions"][0]["quantity"] += 100
    elif problem == "wrong_pnl":
        data["cycle"]["net_pnl"] += 1
    audit = audit_cycle(**data)
    assert audit["status"] == "mismatch"
    assert audit["findings"]


def test_no_future_high_or_close_used_after_open_exit():
    data = fixture()
    first = audit_cycle(**data)
    closed = data["cycle"]["closed"]
    data["by_day"][closed][CODE].update(high=100, close=100)
    second = audit_cycle(**data)
    assert second["status"] == "verified_under_frozen_model"
    assert first["max_held_high_r"] == second["max_held_high_r"]
    assert first["peak_close"] == second["peak_close"]
    assert second["daily"][-1]["touches_while_held"] is None
    assert second["daily"][-1]["expected_decisions"] == []


@pytest.mark.parametrize("kind", ["ex_date", "record_date", "delisting", "coordinate", "unknown_nav", "rules", "future"])
def test_unsupported_scope_fails_closed(kind):
    data = fixture()
    day = data["calendar"][63]
    if kind == "ex_date":
        data["events"] = [dict(code=CODE, ex_date=day, record_date=data["calendar"][61])]
    elif kind == "record_date":
        data["events"] = [dict(code=CODE, record_date=day, ex_date=data["calendar"][-1])]
    elif kind == "delisting":
        data["delistings"][CODE] = day
    elif kind == "coordinate":
        data["by_day"][day][CODE]["preclose"] = 5
    elif kind == "unknown_nav":
        next(s for s in data["result"]["daily_accounts"] if s["date"] == day)["net_assets"] = None
    elif kind == "rules":
        data["result"]["rules"] = {**data["result"]["rules"], "maximum_holding_sessions": 10}
    elif kind == "future":
        data["calendar"].append("2025-01-02")
    with pytest.raises(ValueError):
        audit_cycle(**data)


def test_ma_resets_on_pre_entry_halt_not_filled_with_old_prices():
    data = fixture()
    day = data["calendar"][60]
    data["by_day"][day][CODE].update(vendor_trade_status="0", observed_activity_blocked=True)
    audit = audit_cycle(**data)
    assert audit["status"] == "mismatch"
    assert audit["daily"][0]["ma60"] is None
    assert audit["daily"][-1]["expected_decisions"] == []
