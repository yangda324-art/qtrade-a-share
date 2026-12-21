"""Synthetic fixtures only. No research archives or network needed."""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from qtrade.backtest.size_diversification import audit, checks, widen
from qtrade.backtest.swing_runoff import replay_reserved


def test_expand_does_not_reorder_ties_or_accept_late_disclosures():
    names = [f"sh.60{i:04}" for i in range(21)]
    day = "2023-03-01"
    rows = {
        c: dict(status="ok", notice="2023-02-28", effective=day, total="5", float=str(22 - i))
        for i, c in reversed(list(enumerate(names)))
    }
    original = {day: names[:10], "2023-03-15": []}
    plan = widen(original, {day: rows}, "small_total")
    assert plan == {day: names[:20], "2023-03-15": []}
    assert (
        widen(original | {day: names[::-1][:10]}, {day: rows}, "small_float")[day]
        == names[::-1][:20]
    )
    with pytest.raises(ValueError, match="Top ten"):
        widen(original, {day: rows}, "small_float")
    rows[names[15]]["notice"] = day
    with pytest.raises(ValueError, match="point-in-time"):
        widen(original, {day: rows}, "small_total")


def test_twenty_slots_use_four_percent_and_top_up_once():
    days = [
        d.isoformat()
        for i in range(27)
        if (d := date(2023, 2, 1) + timedelta(days=i)).weekday() < 5
    ]
    names = [f"sh.60{i:04}" for i in range(20)]
    tape = {
        d: {
            c: dict(
                vendor_trade_status="1",
                observed_activity_blocked=False,
                open=10,
                preclose=10,
                close=10,
                volume=10000000,
                vendor_is_st="0",
            )
            for c in names
        }
        for d in days
    }
    tape[days[1]][names[0]]["volume"] = 100000
    stats, ledger = replay_reserved(
        tape, [], {}, days, days[1], days[-1], {days[1]: names, days[11]: []}, staggered_entry=True
    )
    stats["total_cost"] = round(sum(stats["costs"].values()), 2)
    first, extra, exit_fill = [e for e in ledger["journal"] if e["code"] == names[0]]
    assert (first["quantity"], extra["quantity"], exit_fill["quantity"]) == (1000, 12900, 13900)
    assert first["date"] == days[2] and extra["date"] == days[3]
    topups = [a for a in ledger["attempts"] if a.get("topup")]
    assert len(topups) == 1
    assert Decimal(topups[0]["remainder"]) == 140000 - Decimal(first["notional"]) - Decimal(
        first["fee"]
    )
    assert audit(ledger, stats, tape, set(), 20)["peak_held"] == 20
    topups[0]["remainder"] = "270000"
    with pytest.raises(ValueError, match="top-up"):
        audit(ledger, stats, tape, set(), 20)


def stats(income=0.1, dd=0.20, sharpe=0.8, share=0.7, remaining=1):
    top = {"3": dict(net_share=share, remaining=remaining)}
    return dict(
        annualized=income,
        net=income * 3500000,
        drawdown=dd,
        sharpe=sharpe,
        audit=dict(concentration=dict(top=top)),
    )


def test_acceptance_uses_unrounded_bounds_and_fails_closed():
    assert all(checks(stats(), stats(0.09, share=0.65)).values())
    worse = checks(stats(), stats(0.0899999, 0.2000001, 0.7999999, 0.6500001, 0))
    assert [name for name, v in worse.items() if v] == ["valid"]
    assert not all(checks(stats(), stats(share=None, sharpe=None)).values())
    assert not all(checks(stats(), {"invalid": "unsettled_claim"}).values())
