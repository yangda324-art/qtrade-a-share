from __future__ import annotations

from decimal import Decimal as D

import pytest

from qtrade.backtest import etf_bos
from scripts.run_etf_bos_cohort import ARMS, Basket, replay_marks, run_arm, select_strict
from tests.test_etf_bos_volume import CONFIRM, PRIOR, bar, intent


def test_entry_budget_and_volume_filter_preserve_the_frozen_engine() -> None:
    buy = bar("2026-01-06T10:05", "10", "10.01", "9.98", "9.98", volume=1_000)
    sell = bar("2026-01-06T10:10", "10.10", "10.11", "10.10", "10.10")
    bars = (PRIOR, CONFIRM, buy, sell)
    vol_up = intent(volumes=(1_000_000, 1_500_000, 2_000_000))
    vol_down = intent(volumes=(1_000_000, 3_000_000, 2_000_000))
    ledger = run_arm(bars, (vol_up,), ARMS[0])
    (trade,) = ledger["trades"]
    assert trade["entry"]["quantity"] == 9_900
    assert trade["fees"] == D("49.75")
    assert trade["modeled_slippage"] == D("99.495")
    assert trade["net_pnl"] == D("840.755")
    assert not run_arm(bars, (vol_up,), ARMS[1])["trades"]
    assert run_arm(bars, (vol_down,), ARMS[1])["trades"][0]["net_pnl"] == trade["net_pnl"]
    assert D("10000") == etf_bos.ENTRY_BUDGET

    marks, positions, audit = replay_marks(bars, ledger)
    assert positions == [0, 0, D("98802"), 0]
    assert marks == [D("100000"), D("100000"), D("99727.75"), D("100840.755")]
    assert audit["buy"].above_entire_bar == 1
    assert audit["buy"].max_fraction == D("9.9")
    assert audit["sell"].above_one_pct == 0


def test_portfolio_sums_cash_and_marks_instead_of_averaging_drawdowns() -> None:
    bars = (
        PRIOR,
        CONFIRM,
        bar("2026-01-06T10:05", "10", "10.01", "9.98", "9.98"),
        bar("2026-01-06T10:10", "10.10", "10.11", "10.10", "10.10"),
    )
    active = run_arm(bars, (intent(volumes=(1_000_000, 1_500_000, 2_000_000)),), ARMS[0])
    inactive = run_arm(bars, (), ARMS[0])
    basket = Basket(tuple(b.end for b in bars))
    basket.add(bars, active)
    basket.add(bars, inactive)
    report = basket.report()
    assert report["metrics"]["n_trades"] == 1
    assert report["traded_asset_count"] == 1
    assert report["initial_cash"] == 200_000
    assert report["final_cash"] == D("200840.755")
    assert report["selected_signals"] == 1
    assert report["intraday_drawdown_at_5m_close"] == D("-0.00136125")
    assert len(report["daily_equity"]) == 3
    assert sum(period["net_pnl"] for period in report["periods"].values()) == D("840.755")


def test_inventory_uses_only_the_exact_strict_cohort_with_distinct_benchmarks() -> None:
    strict = [
        {
            "amount_volume_warning": False,
            "benchmark": f"benchmark-{i}",
            "symbol": f"{510000 + i}.SH",
            "bars": 10224,
        }
        for i in range(34)
    ]
    reference = dict(strict[0], amount_volume_warning=True, symbol="518880.SH")
    inventory = {
        "schema": "etf_t0_minute_archive_inventory_v1",
        "strict_no_amount_volume_warning": 34,
        "scope": {
            "start_date": "2026-01-05",
            "end_date": "2026-11-20",
            "expected_sessions": 213,
            "provider": "BaoStock",
            "frequency": "5min",
            "adjustflag": "3",
            "timezone": "Asia/Shanghai",
            "expected_bars_per_session": 48,
            "expected_bars_per_etf": 10224,
        },
        "archives": [reference, *strict],
        "strict_symbols": [entry["symbol"] for entry in strict],
    }
    assert select_strict(inventory) == strict
    strict[-1]["benchmark"] = strict[0]["benchmark"]
    with pytest.raises(ValueError, match="34 strict"):
        select_strict(inventory)
