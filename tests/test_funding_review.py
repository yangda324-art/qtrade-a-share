"""Only synthetic evidence: no phase-8 historical replays or network calls."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.funding_review import account_legs, benchmarks, utilization, verdict
from scripts.replay_funding_review import open_slot
from scripts.report_funding_review import segment


def test_one_start_per_pair(tmp_path):
    open_slot(tmp_path, "2025", "ridge", {})
    with pytest.raises(FileExistsError):
        open_slot(tmp_path, "2025", "ridge", {})
    with pytest.raises(ValueError):
        open_slot(tmp_path, "2023", "ridge", {})


def test_matched_cash_and_runoff_after_market_exit():
    legs = [
        ("a", "night", {}, 100.0),
        ("a", "day", {"x": 40.0}, 100.0),
        ("b", "night", {"x": 50.0}, 110.0),
        ("b", "day", {"x": 10.0}, 100.0),
        ("c", "night", {"x": 10.0}, 100.0),
        ("c", "day", {}, 100.0),
    ]
    refs = {(d, k): (0.02, [0.06], {"x": 0}) for d, k, _, _ in legs[1:5]}
    df, lost = benchmarks(legs, refs, "b")
    assert lost == 0
    assert df.market.tolist() == pytest.approx([0.02, 0.02, 0])
    assert df.matched.tolist() == pytest.approx([0.008, (1 + 0.02 * 50 / 110) * 1.002 - 1, 0.002])
    assert df["style"].tolist() == pytest.approx([0.024, (1 + 0.06 * 50 / 110) * 1.006 - 1, 0.006])
    refs["c", "night"] = (0.02, [0.06], {})
    assert benchmarks(legs, refs, "b")[1] == pytest.approx(10 / 110)
    del refs["b", "day"]
    with pytest.raises(ValueError, match="Uncovered"):
        benchmarks(legs, refs, "b")


def test_cell_returns_use_start_values():
    pool, cells, _ = segment(
        np.array([1, 2, 3]), np.array([0, 0.15, 0.02]), np.array([0, 0, 5]), {}
    )
    assert pool == pytest.approx(0.06)
    assert cells[[0, 5]].tolist() == pytest.approx([0.10, 0.02])


def test_cash_claim_and_order_clock():
    events = [
        dict(date="a", kind="fill", side="buy", quantity=100, notional=1000, fee=5),
        dict(
            date="b", kind="ex_entitlement", whole_shares=100, cash_receivable=100, tax_reserve=20
        ),
        dict(date="c", kind="fill", side="sell", quantity=200, notional=1200, fee=5),
    ]
    book = dict(
        marks=[
            dict(date="a", market_value=1100, net_assets=3500095),
            dict(date="b", market_value=1200, net_assets=3500275),
            dict(date="c", market_value=0, net_assets=3500270),
        ],
        journal=[e | dict(code="s") for e in events],
    )
    stats = dict(cycles=1, win_rate=1, net=270, delisted_cycles=0)
    legs, _ = account_legs(book, stats, {"s": {"a": (10, 11), "b": (5, 6), "c": (6, 6)}})
    assert legs[0][2] == {}
    assert legs[2][2] == {"s": 1100}
    assert legs[3][2:] == ({"s": 1000}, 3500075)
    assert legs[-1][2] == {}


def test_exposure_includes_full_year_but_rebalance_gap_does_not():
    x = pd.Series([0] + [0.8] * 20 + [0.1] * 20 + [0] * 4, index=[f"{i:02}" for i in range(45)])
    s = utilization(x, dict.fromkeys(["00", "20", "40"]))
    assert s["gap"] == pytest.approx(0.7)
    assert s["inactive_days"] == 5 and s["active"] == pytest.approx(0.45)


def test_decision_distinguishes_full_years_and_risk_gates():
    table = pd.DataFrame(
        {
            "year": ["2024", "2025", "2026"],
            "model": "test",
            "version": "new",
            "exposure": 0.72,
            "return": [0.14, 0.18, -0.1],
            "sharpe": 1.1,
            "excess": [0.08, 0.07, -0.3],
            "independent": [0.05, 0.04, -0.4],
            "unmatched": 0.0,
            "drawdown": 0.20,
        }
    )
    assert verdict(table)["decision"] == "showcase"
    table.loc[2, "unmatched"] = 0.011
    assert verdict(table)["decision"] == "research"
    table.loc[2, "drawdown"] = 0.25001
    assert verdict(table)["decision"] == "stop"
    with pytest.raises(ValueError):
        verdict(table.iloc[:2])
