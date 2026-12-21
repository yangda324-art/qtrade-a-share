"""No archive, broker or network required."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.turnover_alpha import (
    decision,
    evaluate_scores,
    paired_interval,
    return_spreads,
)
from qtrade.strategies.research_turnover import (
    characteristics,
    design,
    forecast,
    slopes,
    training_weights,
)
from scripts.study_turnover_alpha import annual_plan, settle_year


def test_formation_handles_cash_bonus_and_volume_not_stock_splits_as_losses():
    days = [f"2023-01-{i:02}" for i in range(1, 22)]
    c = "sz.000001"
    history = {d: {c: dict(close=10, preclose=10, volume=100, adjustflag="3")} for d in days}
    history[days[-1]][c].update(close=4.5, volume=200, preclose=4.5)
    actions = {
        (c, days[-1]): dict(
            announcement_date=days[-2], share_multiplier=2, cash_per_share_before_tax=1
        )
    }
    cap = dict(
        status="ok",
        shares=4000,
        listed=2000,
        total="18000",
        float="9000",
        notice=days[-2],
        effective=days[-1],
    )
    r = characteristics(c, days, history, actions, cap)
    assert r["R"] == 0 and r["V"] == 0 and r["T"] == pytest.approx(0.1)
    assert r["recent_change"]
    for changed in [dict(notice=days[-1]), dict(effective="2023-02-01"), dict(listed=3000)]:
        with pytest.raises(ValueError):
            characteristics(c, days, history, actions, cap | changed)
    with pytest.raises(ValueError, match="ex-date"):
        characteristics(c, days, history, {}, cap)


def test_both_size_exposures_removed_and_holdout_does_not_change_forecasts():
    rng = np.random.default_rng(88)
    raw = pd.DataFrame(rng.normal(size=(60, 5)), columns=["R", "T", "V", "total", "listed"])
    x = design(raw)
    assert np.allclose(raw[["total", "listed"]].rank().T @ x, 0)
    assert np.allclose(x.std(ddof=0), 1)
    beta = slopes(x, x["X"])
    train = {"2022-11-11": dict(exit="2022-11-28", beta=beta)}
    weights = training_weights(train)
    assert weights["interaction"]["X"] > 0
    predicted = forecast(x, weights)
    holdout = dict(exit="2023-01-11", beta=slopes(x, -x["X"]))
    with pytest.raises(ValueError, match="mature"):
        training_weights(train | {"2022-12-26": holdout})
    assert predicted["interaction"].equals(forecast(x, weights)["interaction"])
    with pytest.raises(ValueError, match="missing"):
        slopes(x, x["X"].iloc[:-1])


def test_double_sort_and_pairing_use_real_dates_not_stock_count():
    raw = pd.DataFrame({"T": range(27), "R": list(range(9)) * 3})
    y = pd.Series([-i for i in range(9)] + [0] * 9 + list(range(9)))
    assert return_spreads(raw, y) == {"low": -6, "mid": 0, "high": 6, "difference": 12}
    estimate = paired_interval([0.1] * 6, [-0.1] * 9)
    assert estimate["mean"] == pytest.approx(0)
    assert estimate["ci95"] == pytest.approx([0, 0])
    pred = pd.Series([0, 0] + list(range(1, 20)), index=list(reversed(range(21))))
    target = evaluate_scores(pred, -pred)["target"]
    assert 19 in target and 20 not in target


def test_plan_reserves_exit_and_invalid_account_cannot_pass():
    days = [f"2024-01-{d:02}" for d in range(1, 18)]
    row = {"base": {"target": ["A"]}, "interaction": {"target": ["B"]}}
    assert annual_plan({days[0]: row}, days)["base"] == {days[0]: ["A"], days[10]: []}
    with pytest.raises(ValueError):
        annual_plan({days[0]: row}, days[:-1])
    base = dict(net=10, sharpe=1, drawdown=0.2)
    accounts = {y: dict(base=base, interaction=base | dict(net=20)) for y in ("2023", "2024")}
    assert decision(True, accounts)["adopt"]
    assert not decision(False, accounts)["adopt"]
    accounts["2024"]["interaction"] = {"invalid": "unsettled_claim"}
    assert not decision(True, accounts)["adopt"]


def test_year_ending_2023_is_not_a_three_year_account():
    days = ["2023-01-03", "2023-12-29"]
    marks = [
        dict(date=d, market_value=0, receivables=0, net_assets=3500000, cash=3500000, tax_reserve=0)
        for d in days
    ]
    ledger = dict(
        marks=marks,
        attempts=[],
        journal=[],
        schedule={days[0]: []},
        runoff=dict(exit_signal=days[0]),
    )
    obj = dict(stats=dict(net=0, costs={}), ledger=ledger)
    assert settle_year(obj, days, {}, set())["annualized"] == 0
    with pytest.raises(ValueError, match="annual"):
        settle_year(obj, ["2021-01-04", *days], {}, set())
    with pytest.raises(ValueError, match="annual"):
        settle_year(obj, days[1:], {}, set())
