import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.baseline_simplification import yearly
from qtrade.backtest.elastic_crossyear import assess, compare, concentration, decide


def panels(year: int, offset: float = 0.0) -> dict:
    f = pd.DataFrame(
        dict(
            day=[f"{year}-{i:02}-01" for i in range(1, 12)],
            n=100,
            ic=np.linspace(0.06, 0.13, 11) + offset,
            partial=0.06 + offset,
            residual_component=0.05 + offset,
            spread=0.04,
            lift=0.02,
            q1=-0.02,
            q2=-0.01,
            q3=0.0,
            q4=0.01,
            q5=0.02,
            monotone=True,
            top20=0.02,
        )
    )
    return {s: f.copy() for s in ("all", "original", "expansion", "matched_total", "matched_float")}


@pytest.mark.parametrize("offset", [0.0, -0.05, -0.09])
def test_same_absolute_gates_as_development(offset):
    _, _, old = yearly(panels(2023, offset), "2023")
    _, new = assess(panels(2024, offset))
    for key in ("p", "holm", "checks", "passed"):
        assert old[key] == new[key]
    assert min(new["windows"].values()) == pytest.approx(old["worst_window_ic"])
    assert new["passed"] == (offset == 0)


def test_unaligned_or_unapproved_period_fails():
    valid = panels(2024)
    with pytest.raises(ValueError):
        assess(panels(2023))
    valid["original"] = valid["original"].iloc[::-1]
    with pytest.raises(ValueError):
        assess(valid)
    with pytest.raises(ValueError):
        compare(valid["all"], valid["original"])


def test_paired_gate_includes_basket_lift_and_partial_ic():
    base = panels(2024)["all"]
    better = base.assign(ic=base.ic + 0.001)
    assert compare(base, better)["p"] == 1 / 64
    assert compare(base, better)["passed"]
    assert not compare(base, base)["passed"]
    assert not compare(base, better.assign(top20=0.019))["passed"]
    assert not compare(base, better.assign(partial=0.059))["passed"]


def test_dispersed_profits_and_risk_are_both_required():
    prediction = {"elastic": {"passed": True}, "paired": {"passed": True}}
    a = {"return": 0.05, "drawdown": 0.1, "sharpe": 0.8}
    annual = {"ols": a, "elastic": a | {"return": 0.06}}
    pnl = pd.DataFrame(dict(ols=1.0, elastic=2.0, net=np.ones(11)))
    stresses = {k: concentration(pnl) for k in ("date", "code", "signal")}
    assert decide(prediction, annual, stresses)["retain"]
    stress = concentration(pd.DataFrame(dict(ols=[0, 2, 1], elastic=[10, 1, 1], net=[10, -1, 0])))
    assert stress["net"]["ex1"] == -1
    assert not decide(prediction, annual, stresses | {"code": stress})["retain"]
    annual["elastic"]["drawdown"] = 0.101
    assert not decide(prediction, annual, stresses)["retain"]
