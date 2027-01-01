"""Phase 33 allocation choices, boundaries and financed portfolio checks."""

import pytest

from scripts import study_g150_allocation as alloc


def row(cagr: float, loss: float, year: float) -> dict:
    return dict(cagr=cagr, drawdown=loss, sharpe=0.85, annual=dict.fromkeys("abcd", year))


def grid() -> dict:
    data = {str(w): row(0.10, 0.14, 0.10) for w in alloc.GRID}
    data["100"] = row(0.18, 0.22, 0.18)
    return data


def test_guard_and_ties() -> None:
    data = grid()
    assert alloc.select(data) == 50
    data["60"] = row(0.12, 0.159, 0.12)
    data["70"] = row(0.125, 0.18, 0.13)
    data["80"] = row(0.26, 0.181, 0.23)
    assert alloc.select(data) == 60
    data["60"]["annual"].update(a=0.10, b=0.09)
    assert alloc.select(data) == 70
    data["70"]["sharpe"] -= 0.001
    assert alloc.select(data) == 50


def test_unknown_or_incomplete_grid() -> None:
    data = grid()
    del data["30"]
    with pytest.raises(ValueError, match="Incomplete"):
        alloc.select(data)
    with pytest.raises(ValueError, match="Unregistered"):
        alloc.balances(75)
    assert alloc.balances(70) == (700_000, 300_000)


def test_decision_serializes_engine_scalars() -> None:
    import json

    import numpy as np

    data = grid()
    data["60"]["cagr"] = np.float64(0.112)
    data["60"]["sharpe"] = np.float64(0.92)
    decision = alloc.assess(data, "60")
    assert json.loads(json.dumps(decision))["checks"]["growth"] is True


def test_validation_is_a_comparison_not_a_search() -> None:
    data = {k: row(0.10, 0.14, 0.10) for k in ("50", "60", "100")}
    data["60"]["annual"].update(a=0.11, b=0.11)
    for cell in data.values():
        del cell["annual"]["d"]
    data["60"]["cagr"] = 0.105
    assert alloc.assess(data, "60")["passed"]
    data["100"]["drawdown"] = 0.13
    assert not alloc.assess(data, "60")["checks"]["risk"]
    del data["50"]["annual"]["c"]
    with pytest.raises(ValueError, match="Unpaired"):
        alloc.assess(data, "60")


def test_no_rebalancing_or_future_cash() -> None:
    import pandas as pd

    left = pd.DataFrame({"net_assets": [60, 90, 90], "market_value": [0, 75, 0]})
    right = pd.DataFrame({"net_assets": [40, 40, 20], "market_value": [0, 30, 0]})
    daily = alloc.blend.aggregate([left, right], 100)
    assert daily.net_assets.tolist() == [100, 130, 110]
    assert daily.drawdown.iloc[-1] == pytest.approx(-20 / 130)
    assert daily.net_return.iloc[-1] != pytest.approx(0.4 * -0.5)
