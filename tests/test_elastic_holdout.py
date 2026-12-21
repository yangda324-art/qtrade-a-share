"""No market data, network or fitted coefficients required."""

import os
from decimal import Decimal

import pandas as pd
import pytest

from qtrade.backtest.batch_swing import batch_replay
from qtrade.backtest.monthly_selection import economic_label
from qtrade.data.research_dividends import FIELDS
from qtrade.data.research_holdout_inputs import corporate_events, eligible, parse_reports
from qtrade.execution.historical_account import historical_fee
from qtrade.risk.research_rules import limit_fraction

STAGED = bool(os.environ.get("QTRADE_HOLDOUT_PATCH"))


@pytest.mark.parametrize("year", [2025, 2026])
def test_label_period(year: int) -> None:
    c = "sh.600001"
    days = [f"{year}-12-{day}" for day in ("29", "30", "31")]
    rows = {
        d: dict(
            vendor_code=c,
            session_date=d,
            adjustflag="3",
            open=10,
            close=10,
            preclose=10,
            vendor_trade_status="1",
            vendor_is_st="0",
            observed_activity_blocked=False,
        )
        for d in days
    }
    outcome = economic_label(c, *days, days[1:], rows, [])
    if STAGED and year == 2025:
        assert outcome["return"] == 0, outcome["reason"]
    else:
        assert outcome["reason"] == "invalid_label_window"


def test_scope() -> None:
    for day in ["2026-01-05"] if STAGED else ["2025-01-02", "2026-01-05"]:
        with pytest.raises(ValueError):
            limit_fraction("sh.600001", day, False)
        with pytest.raises(ValueError):
            historical_fee(day, Decimal(10000), "buy")


@pytest.mark.skipif(not STAGED, reason="2025 only in staged copy")
def test_staged_open_and_costs() -> None:
    dates = pd.bdate_range("2025-12-01", periods=20).strftime("%Y-%m-%d").tolist()
    codes = [f"sh.60{i:04}" for i in range(20)]
    for code, st, expected in [
        ("sh.600001", False, ".10"),
        ("sz.000001", True, ".05"),
        ("sz.300001", False, ".2"),
        ("sh.688001", True, ".2"),
    ]:
        assert limit_fraction(code, dates[0], st) == Decimal(expected)
    tape = {
        d: {
            c: dict(
                open=10,
                close=10,
                preclose=10,
                volume=2000000,
                vendor_trade_status="1",
                vendor_is_st="0",
                observed_activity_blocked=False,
            )
            for c in codes
        }
        for d in dates
    }
    tape["2025-11-28"] = {}
    tape[dates[0]][codes[0]]["volume"] = 100000
    tape[dates[1]][codes[1]]["open"] = 11
    tape[dates[11]][codes[0]]["open"] = 9
    stats, ledger = batch_replay(
        tape, [], {}, ["2025-11-28", *dates], dates, {dates[0]: codes, dates[10]: []}
    )
    assert stats["missed"]["opening_price_limit_queue_unknown"] == 2 and stats["retry"] == 1
    orders = [r for r in ledger["journal"] if r["code"] == codes[0]]
    assert [r["quantity"] for r in orders] == [1000, 12900, 13900]
    assert Decimal(orders[0]["fee"]) == Decimal("6.60")
    assert Decimal(orders[-1]["fee"]) == Decimal("105.64")


def test_differential_reference_is_not_investor_cash() -> None:
    code = "sh.600001"
    frame = pd.DataFrame(
        {"session_date": ["2024-12-31", "2025-01-02"], "close": [20, 19], "preclose": [20, 19.1]}
    )
    pay = dict(fields=FIELDS, code=code, year=2025, rows=[])
    item = dict(code=code, ex="2025-01-02", url="mock")
    review = dict(
        missing=[dict(item, pay=item["ex"], record="2024-12-31", notice="2024-12-27", cash=1)],
        differential=[dict(item, participating=90, total=100)],
    )
    assert corporate_events(code, frame, [], pay, review)[0]["cash_per_share_before_tax"] == 1
    with pytest.raises(ValueError, match="reference"):
        corporate_events(code, frame, [], pay, dict(review, differential=[]))


def test_reject_incomplete_history_or_pages() -> None:
    with pytest.raises(ValueError):
        eligible(["2025-01-02"], {}, {})
    with pytest.raises(ValueError):
        parse_reports({"success": True, "result": {"pages": 2}}, [], equity=True)
