"""No archive is needed. Run the ledger cases in the staged Phase 21 workspace."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from qtrade.backtest import batch_swing as b
from qtrade.backtest import g150_rebalance as reb
from qtrade.backtest import size_diversification as audit


@pytest.fixture
def risk():
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from qtrade.strategies import research_g150_mpt

    return research_g150_mpt


def test_history_stops_at_signal_and_books_announced_rights_only(risk):
    names = [str(i) for i in range(20)]
    p = SimpleNamespace(
        codes=names,
        dates=[str(i).zfill(3) for i in range(124)],
        bars=np.ones((20, 124, 9)),
        cash=np.zeros((20, 124)),
        multiplier=np.ones((20, 124)),
        anomalies=np.zeros((20, 124), bool),
    )
    p.bars[0, 1:, 3] = 0.45
    p.cash[0, 1] = 0.10
    p.multiplier[0, 1] = 2
    p.bars[1, 9, 7] = 0
    known = {("0", "001"): "000"}
    x, info = risk.returns(p, "120", names, known)
    assert x[0, 0] == 0 and info["missing"] == 2
    assert np.isnan(risk.returns(p, "120", names, {("0", "001"): "121"})[0][0, 0])
    p.bars[:, 121:, :] = 1e6
    np.testing.assert_equal(x, risk.returns(p, "120", names, known)[0])
    with pytest.raises(ValueError):
        risk.returns(p, "119", names, known)


def test_constraints_minimum_and_permutation(risk):
    raw = np.random.default_rng(21).normal(size=(120, 20)) * np.linspace(0.001, 0.06, 20)
    w, cov, info = risk.estimate(raw)
    assert not info["fallback"]
    rev = risk.estimate(raw[:, ::-1])[0]
    for key, v in w.items():
        assert v.min() >= 0.02 - 1e-9 and v.max() <= 0.06 + 1e-9 and abs(v.sum() - 0.8) < 1e-9
        np.testing.assert_allclose(v, rev[key][::-1], atol=1e-7)
        assert w["minimum"] @ cov @ w["minimum"] <= v @ cov @ v + 1e-12
    raw[:31, 1] = np.nan
    assert risk.estimate(raw)[2]["fallback"]
    np.testing.assert_allclose(risk.minimum(np.eye(20)), 0.04)


def test_invalid_targets():
    names = [str(i) for i in range(20)]
    schedule = {"a": names, "b": []}
    w = dict.fromkeys(names, 0.04)
    reb.validate(schedule, {"a": w})
    for bad in ({}, {"a": w | {"1": 0.07, "0": 0.01}}, {"a": w | {"1": 0.05}}):
        with pytest.raises(ValueError):
            reb.validate(schedule, bad)


def test_matched_exposure_is_not_levered(risk):
    from scripts.report_g150_mpt import matched

    example = {
        "a": (np.array([0.8, 0.6]), np.array([-0.08, 0.06])),
        "b": (np.array([0.4, 0.0]), np.array([-0.04, 0.0])),
    }
    comparison = matched(example)
    assert comparison["a"] == comparison["b"]
    assert comparison["a"]["common_dd"] == pytest.approx(0.04)


def test_all_six_gates_are_required(risk):
    import pandas as pd

    from scripts.report_g150_mpt import decision

    base = pd.DataFrame(
        {
            "return": [0.2, 0.3, 0.9],
            "drawdown": [0.3, 0.2, 0.1],
            "sharpe": 1.0,
            "annual_vol": 0.25,
            "exposure": 0.65,
        },
        index=["2024", "2025", "2026"],
    )
    trial = base.assign(drawdown=base.drawdown - 0.04, sharpe=1.11, annual_vol=0.22)
    assert decision(base, trial)["passed"]
    trial.loc["2024", "return"] = 0.1
    assert not decision(base, trial)["checks"]["retention"]
    with pytest.raises(ValueError):
        decision(base, trial.iloc[:2])


@pytest.mark.skipif(
    "weights" not in inspect.signature(b.batch_replay).parameters,
    reason="requires isolated Phase 21 patch",
)
@pytest.mark.parametrize("blocked", [True, False])
def test_rebalance_trim_funding_and_exit(blocked):
    dates = [f"2024-{1 + i // 20:02}-{i % 20 + 1:02}" for i in range(49)]
    names = [f"sh.60{i:04}" for i in range(21)]
    d, e, exit_day = dates[0], dates[20], dates[40]
    plan = {d: names[:20], e: names[:19] + names[20:], exit_day: []}
    weights = {t: dict.fromkeys(c, 0.04) for t, c in plan.items() if c}
    weights[e].update({names[0]: 0.02, names[1]: 0.06})
    tape = {
        t: {
            c: dict(
                open=10,
                close=10,
                preclose=10,
                vendor_trade_status="1",
                vendor_is_st="0",
                observed_activity_blocked=False,
                volume=4000000,
            )
            for c in names
        }
        for t in dates
    }
    tape["2023-12-29"] = {}
    tape[e][names[0]]["volume"] = 100000
    if blocked:
        tape[dates[21]][names[19]]["open"] = 9
    stats, book = b.batch_replay(
        tape, [], {}, ["2023-12-29", *dates], dates, plan, caps={d: 0.8, e: 0.8}, weights=weights
    )
    stats.update(unpaid=0, total_cost=round(sum(stats["costs"].values()), 2))
    check = audit.audit(book, stats, tape, set(), 20)
    assert check["peak_held"] == 20 and check["topups"] >= 1
    trims = [v for v in book["attempts"] if v.get("trim")]
    assert [v["date"] for v in trims] == dates[21:23]
    assert trims[0]["quantity"] == 1000 and sum(v["quantity"] for v in trims) < 13900
    buys = [
        v
        for v in book["journal"]
        if v["kind"] == "fill" and v["side"] == "buy" and v["date"] == dates[21]
    ]
    prev = book["marks"][20]
    change = -13900 if blocked else 0
    room = 0.8 * (prev["net_assets"] + change) - (prev["market_value"] + change)
    spent = sum(float(x["notional"]) + float(x["fee"]) for x in buys)
    assert 0 <= room - spent < 1010
    assert not any(x["code"] == names[20] for x in buys)
    assert any(
        v["code"] == names[1] and v["quantity"] > 0 and v.get("topup") for v in book["attempts"]
    )
    assert book["marks"][-1]["market_value"] == 0
