from __future__ import annotations

import copy
from decimal import Decimal as D

import pandas as pd
import pytest

from qtrade.backtest.smc_accounting import run_smc_accounting
from qtrade.risk.smc_historical import checked_intraday_sell, prior_capacity

CODE = "sh.600000"
DAYS = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"]


def bar(day, code=CODE, **changes):
    return dict(session_date=day, vendor_code=code, adjustflag="3", open=10., high=10.1,
                low=9.9, close=10., preclose=10., volume=1000000, amount=10000000,
                vendor_trade_status="1", vendor_is_st="0", observed_activity_blocked=False) | changes


def intent(code=CODE, confirmed=DAYS[0], due=DAYS[1], **changes):
    return dict(code=code, confirmed_on=confirmed, earliest_entry_session=due,
                confirmation_close=10., confirmation_atr14=1., stop_reference=9.5,
                kind="historical_research_intent_not_order") | changes


def event(**changes):
    return dict(event_id="action", code=CODE, record_date=DAYS[1], ex_date=DAYS[2],
                cash_pay_date=DAYS[4], bonus_listing_date=DAYS[4], cash_per_share_before_tax=0.,
                bonus_per_share=0., capitalization_per_share=0.1) | changes


def run(rows=None, events=None, intents=None, **kwargs):
    rows = rows if rows is not None else [bar(d) for d in DAYS]
    return run_smc_accounting({CODE: pd.DataFrame(rows)}, events or [], kwargs.pop("delistings", {}),
        [intent()] if intents is None else intents, DAYS, start=DAYS[0], end=kwargs.pop("end", DAYS[-1]), **kwargs)


def fills(result, side=None):
    return [j for j in result["journal"] if j["kind"] == "fill" and (side is None or j["side"] == side)]


def test_next_open_risk_lot_fee_and_no_input_mutation():
    rows = [bar(d) for d in DAYS]
    original = copy.deepcopy(rows)
    result = run(rows)
    buy = fills(result)[0]
    assert buy["date"] == DAYS[1] and buy["price"] == "10.01" and buy["quantity"] == 900
    assert D(buy["notional"]) <= D(15000)
    assert (D(buy["price"]) - D("9.5")) * buy["quantity"] <= D(500)
    assert result["final_account"]["cash"] == pytest.approx(100000 - 9009 - float(buy["fee"]))
    assert result["final_account"]["positions"][0]["quantity"] == 900
    assert result["fees"] > 0 and result["modeled_slippage"] == 9
    assert rows == original


def test_T1_stop_is_pending_and_retries_at_next_open_despite_recovery():
    rows = [bar(d, low=9.4) if d == DAYS[1] else bar(d) for d in DAYS]
    result = run(rows)
    assert result["attempts"][1]["reason"] == "T1_or_bonus_listing_lock"
    assert fills(result, "sell")[0]["date"] == DAYS[2]
    assert len(fills(result, "sell")) == 1
    assert result["counts"]["round_trips"] == 1
    assert not result["pending_holdings"]


def test_same_day_profit_and_stop_uses_stop_and_gap_uses_open():
    rows = [bar(d) for d in DAYS]
    rows[2] = bar(DAYS[2], open=9.3, low=9.2, high=11.7, close=10.)
    result = run(rows)
    sell = fills(result, "sell")[0]
    assert sell["price"] == "9.30" and sell["quantity"] == 900
    assert result["exit_decisions"][0]["exit"] == "stop"
    assert not any(x["exit"].startswith("target") for x in result["exit_decisions"])


@pytest.mark.parametrize("blocked", ["limit", "halt"])
def test_failed_stop_retries_once_each_day_and_does_not_disappear(blocked):
    rows = [bar(d) for d in DAYS]
    rows[1]["low"] = 9.4
    rows[2] = bar(DAYS[2], open=9., low=9., high=10., close=10.) if blocked == "limit" else bar(
        DAYS[2], vendor_trade_status="0", observed_activity_blocked=True)
    result = run(rows)
    assert not any(f["date"] == DAYS[2] for f in fills(result, "sell"))
    assert len([a for a in result["attempts"] if a["date"] == DAYS[2] and a["side"] == "sell"]) == 1
    # A halt also blocks the next day's prior-volume capacity.
    assert fills(result, "sell")[0]["date"] == DAYS[3 if blocked == "limit" else 4]


def test_partial_exit_retries_remainder_and_daily_volume_cap_is_shared():
    rows = [bar(d) for d in DAYS]
    rows[1]["volume"] = 20000
    rows[2]["low"] = 9.4
    result = run(rows)
    assert [f["quantity"] for f in fills(result, "sell")] == [200, 700]
    assert [f["date"] for f in fills(result, "sell")] == [DAYS[2], DAYS[3]]
    assert result["attempts"][1]["status"] == "partial"


def test_two_profit_targets_and_cap_across_both_slices():
    rows = [bar(d) for d in DAYS]
    rows[1]["volume"] = 60000
    rows[2] = bar(DAYS[2], open=10.5, high=11.7, low=10.4, close=11., preclose=10.)
    rows[3] = bar(DAYS[3], open=11., high=11.1, low=10.9, close=11., preclose=11.)
    # Target references above today's 10% limit must not be assumed filled.
    blocked = run(rows, end=DAYS[2])
    assert not fills(blocked, "sell")
    # A normal next day's larger reference makes both targets eligible.
    rows[2] = bar(DAYS[2], open=10.5, high=10.8, low=10.4, close=10.7)
    rows[2]["volume"] = 60000
    rows[3] = bar(DAYS[3], open=10.8, high=11.7, low=10.7, close=11.5, preclose=10.7)
    rows[4] = bar(DAYS[4], open=11.4, high=11.5, low=11.3, close=11.4, preclose=11.5)
    rows[5] = bar(DAYS[5], open=11.4, high=11.5, low=11.3, close=11.4, preclose=11.4)
    result = run(rows)
    assert [f["quantity"] for f in fills(result, "sell")] == [400, 200, 300]
    assert [f["date"] for f in fills(result, "sell")] == [DAYS[3], DAYS[3], DAYS[4]]


def test_tiny_half_is_skipped_not_an_illegal_odd_lot_partial_sale():
    rows = [bar(d) for d in DAYS]
    rows[0]["volume"] = 10000
    result = run(rows)
    assert fills(result)[0]["quantity"] == 100
    assert result["pending_holdings"][CODE]["half_done"]


def test_cash_dividend_reference_and_receivable_do_not_create_fake_loss_or_stop():
    rows = [bar(d) if d < DAYS[2] else bar(d, open=9., high=9.1, low=8.9, close=9., preclose=9.) for d in DAYS]
    result = run(rows, [event(cash_per_share_before_tax=1., capitalization_per_share=0., bonus_listing_date=None)])
    before, ex = result["daily_accounts"][1:3]
    assert ex["receivables"] == 900 and ex["cash"] == before["cash"]
    assert ex["net_assets"] == pytest.approx(before["net_assets"] - 180)
    assert result["coordinate_adjustments"][0]["stop"] == "8.55"
    assert not fills(result, "sell")
    assert result["final_account"]["receivables"] == 0
    assert result["final_account"]["cash"] == pytest.approx(before["cash"] + 900)


def test_bonus_listing_lock_full_exit_retries_and_preserves_odd_lot():
    rows = [bar(d) if d < DAYS[2] else bar(d, open=9.09, high=9.2, low=8.5, close=9.09, preclose=9.09) for d in DAYS]
    rows[3]["low"] = 9.
    result = run(rows, [event()])
    assert [f["quantity"] for f in fills(result, "sell")] == [900, 90]
    assert [f["date"] for f in fills(result, "sell")] == [DAYS[2], DAYS[4]]
    assert result["coordinate_adjustments"][0]["quantity_after"] == 990
    assert result["counts"]["round_trips"] == 1
    assert any(a["reason"] == "T1_or_bonus_listing_lock" for a in result["attempts"])


def test_sold_original_shares_do_not_lose_future_bonus_claim():
    rows = [bar(d) for d in DAYS]
    rows[2]["low"] = 9.4
    for i in range(3, len(rows)):
        rows[i] = bar(DAYS[i], open=9.09, high=9.2, low=9., close=9.09, preclose=9.09)
    result = run(rows, [event(ex_date=DAYS[3])])
    assert [f["quantity"] for f in fills(result, "sell")] == [900, 90]
    assert result["counts"]["round_trips"] == 1
    assert not result["pending_holdings"]


@pytest.mark.parametrize("issue", ["missing", "delist", "fraction", "coordinate"])
def test_unknown_holdings_never_become_zero_value_or_certified_return(issue):
    rows, events, delistings = [bar(d) for d in DAYS], [], {}
    if issue == "missing":
        rows.pop(2)
    elif issue == "delist":
        delistings = {CODE: DAYS[2]}
    elif issue == "fraction":
        events = [event(capitalization_per_share=0.001)]
    else:
        rows[2]["preclose"] = 9.8
    result = run(rows, events, delistings=delistings)
    assert result["performance"] is None
    assert result["first_unknown_valuation_date"] == DAYS[2]
    assert not fills(result, "sell")
    assert result["final_account"]["positions"]


def test_entry_on_ex_date_or_coordinate_change_is_rejected_not_retried():
    rows = [bar(d) for d in DAYS]
    result = run(rows, [event(record_date=DAYS[0], ex_date=DAYS[1])])
    assert not fills(result)
    assert len(result["attempts"]) == 1
    assert result["attempts"][0]["reason"] == "entry_price_coordinate_unknown"


def test_future_events_and_future_bars_cannot_change_prefix():
    rows = [bar(d) for d in DAYS]
    a = run(rows, end=DAYS[2])
    changed = copy.deepcopy(rows)
    changed[-1]["low"] = 1.
    b = run(changed, [event(record_date=DAYS[3], ex_date=DAYS[4])], end=DAYS[2])
    assert a == b


def test_entry_sizing_does_not_use_same_day_volume_or_close():
    rows = [bar(d) for d in DAYS]
    a = run(rows, end=DAYS[1])
    rows[1].update(volume=1, close=10.05)
    b = run(rows, end=DAYS[1])
    assert fills(a) == fills(b)


def test_time_exit_is_after_twentieth_close_not_same_day():
    days = pd.bdate_range("2020-02-03", periods=25).strftime("%Y-%m-%d").tolist()
    rows = pd.DataFrame([bar(d) for d in days])
    result = run_smc_accounting({CODE: rows}, [], {}, [intent(confirmed=days[0], due=days[1])],
                                days, start=days[0], end=days[-1])
    assert result["exit_decisions"][0] == {"date": days[20], "code": CODE, "exit": "time20"}
    assert fills(result, "sell")[0]["date"] == days[21]


def test_close_below_MA60_exits_next_open():
    days = pd.bdate_range("2020-02-03", periods=70).strftime("%Y-%m-%d").tolist()
    rows = [bar(d) for d in days]
    rows[63].update(close=9.95)
    rows[64].update(preclose=9.95)
    result = run_smc_accounting({CODE: pd.DataFrame(rows)}, [], {},
        [intent(confirmed=days[61], due=days[62])], days, start=days[60], end=days[-1])
    assert result["exit_decisions"][0]["exit"] == "ma60"
    assert result["exit_decisions"][0]["date"] == days[63]
    assert fills(result, "sell")[0]["date"] == days[64]


def test_bad_timing_duplicate_and_budget_fail_closed():
    with pytest.raises(ValueError, match="timing"):
        run(intents=[intent(due=DAYS[2])])
    with pytest.raises(ValueError, match="duplicate"):
        run(intents=[intent(), intent()])
    with pytest.raises(ValueError, match="period"):
        run(end="2025-01-01")


def test_intraday_guards_and_capacity_do_not_use_today_liquidity():
    assert prior_capacity(bar(DAYS[0], volume=float("nan"))) == 0
    assert prior_capacity(None) == 0
    assert checked_intraday_sell(CODE, DAYS[1], bar(DAYS[1]), D(11))[1] == "trigger_reference_outside_bar"
    assert checked_intraday_sell(CODE, DAYS[1], bar(DAYS[1], low=-1), D(10))[1] == "invalid_intraday_ohlc"


def test_journal_independently_reconciles_cash_inventory_and_nav():
    rows = [bar(d) if d < DAYS[2] else bar(d, open=9., high=9.1, low=8.9, close=9., preclose=9.) for d in DAYS]
    result = run(rows, [event(cash_per_share_before_tax=1., capitalization_per_share=0., bonus_listing_date=None)])
    cash, qty, receivable, tax = D(100000), 0, D(0), D(0)
    for snapshot in result["daily_accounts"]:
        for j in [j for j in result["journal"] if j["date"] == snapshot["date"]]:
            if j["kind"] == "fill":
                direction = 1 if j["side"] == "buy" else -1
                qty += direction * j["quantity"]
                cash -= direction * D(j["notional"]) + D(j["fee"])
            elif j["kind"] == "ex_entitlement":
                qty += j["whole_shares"]
                receivable += D(j["cash_receivable"])
                tax += D(j["tax_reserve"])
            elif j["kind"] == "dividend_paid":
                cash += D(j["cash"])
                receivable -= D(j["cash"])
        close = next(r["close"] for r in rows if r["session_date"] == snapshot["date"])
        assert snapshot["cash"] == pytest.approx(float(cash))
        assert snapshot["net_assets"] == pytest.approx(float(cash + qty * D(str(close)) + receivable - tax))


def test_intraday_sale_proceeds_cannot_fund_same_day_opening_entries():
    codes = [f"sh.60000{i}" for i in range(8)]
    frames = {c: pd.DataFrame([bar(d, code=c, low=9.95, high=10.4 if d == DAYS[2] else 10.1)
                               for d in DAYS]) for c in codes}
    intents = [intent(c, stop_reference=9.9) for c in codes[:7]]
    intents.append(intent(codes[-1], confirmed=DAYS[1], due=DAYS[2], stop_reference=9.9))
    result = run_smc_accounting(frames, [], {}, intents, DAYS, start=DAYS[0], end=DAYS[-1])
    buys = fills(result, "buy")
    assert [j["quantity"] for j in buys] == [1400] * 7 + [100]
    assert any(j["date"] == DAYS[2] for j in fills(result, "sell"))
    day_journal = [j for j in fills(result) if j["date"] == DAYS[2]]
    assert day_journal[0]["side"] == "buy"


def test_unknown_valuation_blocks_new_risk_not_only_final_metrics():
    other = "sh.600001"
    frames = {CODE: pd.DataFrame([bar(d) for d in DAYS if d != DAYS[2]]),
              other: pd.DataFrame([bar(d, code=other) for d in DAYS])}
    result = run_smc_accounting(frames, [], {}, [intent(), intent(other, confirmed=DAYS[1], due=DAYS[2])],
                                DAYS, start=DAYS[0], end=DAYS[-1])
    assert len(fills(result)) == 1
    assert result["attempts"][-1]["reason"] == "account_valuation_uncertain_no_new_risk"


def test_STAR_minimum_and_full_lot_exit():
    code = "sh.688001"
    rows = [bar(d, code=code) for d in DAYS]
    rows[0]["volume"] = 10000
    a = run_smc_accounting({code: pd.DataFrame(rows)}, [], {}, [intent(code)], DAYS, start=DAYS[0], end=DAYS[-1])
    assert not fills(a)
    rows[0]["volume"] = 20000
    rows[2]["low"] = 9.4
    b = run_smc_accounting({code: pd.DataFrame(rows)}, [], {}, [intent(code)], DAYS, start=DAYS[0], end=DAYS[-1])
    assert [j["quantity"] for j in fills(b)] == [200, 200]


def test_pending_profit_upgrades_to_stop_on_next_open_gap():
    rows = [bar(d) for d in DAYS]
    rows[1]["volume"] = 0
    rows[2].update(high=11.1, close=10.5)
    rows[3].update(open=9.5, high=9.6, low=9.4, close=9.5, preclose=10.5)
    rows[4].update(open=9.5, high=9.6, low=9.4, close=9.5, preclose=9.5)
    rows[5].update(open=9.5, high=9.6, low=9.4, close=9.5, preclose=9.5)
    result = run(rows)
    assert result["exit_decisions"][-1]["exit"] == "stop"
    assert fills(result, "sell")[0]["quantity"] == 900


def test_entry_limit_queue_and_excess_gap_expire_instead_of_chasing():
    rows = [bar(d) for d in DAYS]
    rows[1].update(open=11., high=11., low=10., close=10.)
    result = run(rows)
    assert not fills(result) and len(result["attempts"]) == 1
    assert result["attempts"][0]["reason"] == "opening_price_limit_queue_unknown"


def test_actual_filled_prefix_invariant_to_later_prices_and_events():
    rows = [bar(d) for d in DAYS]
    rows[1]["low"] = 9.4
    short = run(rows, end=DAYS[2])
    rows[-1]["low"] = 5.
    long = run(rows, [event(record_date=DAYS[3], ex_date=DAYS[4])])
    assert short["journal"] == [j for j in long["journal"] if j["date"] <= DAYS[2]]
    assert short["daily_accounts"] == long["daily_accounts"][:3]


def test_final_calendar_signal_is_unexecuted_not_a_last_close_fill():
    result = run(intents=[intent(confirmed=DAYS[-1], due=None)])
    assert not fills(result)
    assert result["counts"]["entry_intents"] == 0
