"""Offline synthetic checks for Phase 7. No historical accounts are modified."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest import ashare_vol_target as bt
from scripts.vol_workspace import experiment, rh


def rotation(fixed: bool = True) -> None:
    from qtrade.backtest import batch_swing as b
    from qtrade.backtest import size_diversification as audit

    days = pd.bdate_range("2023-03-01", periods=68).strftime("%Y-%m-%d").tolist()
    codes = [f"sh.60{i:04}" for i in range(40)]
    tape = {
        d: {
            c: dict(
                open=10,
                close=10,
                preclose=10,
                vendor_trade_status="1",
                vendor_is_st="0",
                observed_activity_blocked=False,
                volume=20000000,
            )
            for c in codes
        }
        for d in days
    }
    tape["2023-02-28"] = {}

    def trial(names, cap=0.8):
        plan = {days[0]: names[:20], days[20]: names[20:], days[40]: names[:20], days[60]: []}
        extra = {"caps": {d: cap for d, v in plan.items() if v}} if fixed else {}
        stats, book = b.batch_replay(tape, [], {}, ["2023-02-28", *days], days, plan, **extra)
        stats.update(total_cost=round(sum(stats["costs"].values()), 2), unpaid=0)
        assert audit.audit(book, stats, tape, set(), 20)["peak_held"] <= 20
        assert not book["marks"][-1]["market_value"]
        return book

    log = trial(codes)

    def weights(book):
        return [m["market_value"] / m["net_assets"] for m in book["marks"]]

    w = weights(log)
    print("corrected" if fixed else "original", [round(w[k], 6) for k in (2, 21, 22, 42)])
    assert w[2] > 0.79 and w[21] < 0.01 and w[42] > 0.79
    if not fixed:
        assert w[22] < 0.01
        return
    assert w[22] > 0.79
    assert trial(codes[:20][::-1] + codes[20:][::-1])["journal"] == log["journal"]
    assert 0.39 < weights(trial(codes, 0.4))[22] < 0.401
    tape[days[0]][codes[0]]["volume"] = 100000
    tape[days[1]][codes[1]]["open"] = 11
    tape[days[21]][codes[2]]["open"] = 9
    tape[days[20]][codes[3]]["volume"] = 100000
    tape[days[22]][codes[20]]["open"] = 11
    tape[days[21]][codes[21]]["vendor_trade_status"] = "0"
    log = trial(codes)

    def orders(i, side="buy"):
        return [
            (days.index(a["date"]), a["quantity"])
            for a in log["attempts"]
            if a["side"] == side and a["code"] == codes[i] and a["date"] < days[40]
        ]

    assert orders(0) == [(1, 1000), (2, 12900)]
    assert orders(1) == [(1, 0)]
    assert orders(2, "sell") == [(21, 0), (22, 13900)]
    assert orders(3, "sell") == [(21, 1000), (22, 12900)]
    assert orders(20)[-1] == (22, 0) and orders(21) == [(21, 0)]
    for code in codes:
        owned = 0
        for m in log["marks"]:
            fills = [
                a
                for a in log["journal"]
                if a["code"] == code and a["date"] == m["date"] and a["kind"] == "fill"
            ]
            sold = sum(a["quantity"] for a in fills if a["side"] == "sell")
            assert sold <= owned
            owned += sum(a["quantity"] for a in fills if a["side"] == "buy") - sold
        assert owned == 0
    assert weights(log)[22] < 0.74


def test_rotation():
    rh.launch(["-c", "import runpy;runpy.run_path('tests/test_ashare_vol.py')['rotation'](False)"])
    experiment("import runpy;runpy.run_path('tests/test_ashare_vol.py')['rotation']()")


def test_risk_forecast_uses_no_future_values():
    frame = pd.DataFrame(
        dict(
            signal=[1, 3, 5, 7],
            entry=[2, 4, 6, 8],
            exit=[3, 5, 7, 9],
            cohort=0,
            scheduled=True,
            volatility=np.array([0.16, 0.2, 0, 0.24]) / bt.SCALE,
        )
    )
    with pytest.raises(ValueError, match="Overlapping"):
        bt.forecasts(frame.iloc[:2], frame.iloc[2:])
    risk = bt.forecasts(frame.iloc[:1], frame.iloc[2:])
    np.testing.assert_allclose(risk.cap, [0.8, 0.5])
    np.testing.assert_allclose(risk.reference, 0.16)
    assert bt.rank_corr([1, 2, 2, 3], [4, 2, 2, 0])[0] == pytest.approx(-1)


def test_path_entitlements_and_halt():
    bars = np.ones((20, 21, 9))
    cash = np.zeros((20, 21))
    mult = np.ones_like(cash)
    gross = np.zeros(20)
    bars[:, :, 0] = 10
    cash[:, 0] = 5
    mult[:, 0] = 2
    cash[:, 2] = 2
    mult[:, 2] = 2
    bars[:, 2:, 0] = 4
    bars[0, 3, [0, 4, 7]] = [0, 4, 0]
    paths = bt.open_paths(bars, cash, mult, gross)
    assert bt.realized(paths, 18) == (0, 20)
    gross[0] = 0.01
    with pytest.raises(ValueError, match="Terminal"):
        bt.open_paths(bars, cash, mult, gross)
    gross[0] = np.nan
    with pytest.raises(ValueError, match="coverage"):
        bt.open_paths(bars, cash, mult, gross)


def test_ranking_alone_cannot_pass_the_risk_gate():
    # Correct ordering but a persistent error ten times the actual range.
    dates = [
        d.strftime("%Y-%m-%d")
        for year, count in ((2024, 44), (2025, 44), (2026, 32))
        for d in pd.bdate_range(f"{year}-01-02", periods=count, freq="5B")
    ]
    k = np.arange(len(dates))
    actual = np.linspace(0.15, 0.16, len(dates))
    frame = pd.DataFrame(
        dict(
            signal=dates,
            entry=k,
            exit=k + 4,
            cohort=k % 4,
            scheduled=k % 4 == 0,
            actual=actual,
            forecast=actual + 0.10,
            reference=0.155,
            ols=actual,
            ridge=actual,
            elastic=actual,
        )
    )
    _, result = bt.evaluate(frame)
    assert not result["passed"]
    assert [key for key, good in result["checks"].items() if not good] == ["mae"]
    frame.loc[0, "exit"] = 5
    with pytest.raises(ValueError, match="nonoverlapping"):
        bt.evaluate(frame)
