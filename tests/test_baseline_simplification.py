"""Synthetic checks of the fixed comparison and gate, without loading the market tape."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.baseline_diagnosis import GROUPS
from qtrade.backtest.baseline_simplification import compare, eligible, geometry, locked_pair
from scripts.study_baseline_simplification import study


def test_only_square_columns_are_removed():
    cols = sorted(set().union(*GROUPS.values()) | {"open_price"})
    weights = {name: i / 100 for i, name in enumerate(cols)}
    pair = locked_pair(weights)
    assert len(pair["base"]) == 18 and len(pair["simple"]) == 14
    assert pair["simple"] == {k: v for k, v in weights.items() if not k.endswith("_sq")}
    with pytest.raises(ValueError):
        locked_pair(pair["simple"])


def test_any_missing_or_failed_gate_stops_both_years():
    sample = dict(
        simple=dict(passed=True, checks=dict(time=True, size=True, pools=True, groups=True)),
        relative=dict(ic=True, partial=True, lift=True),
    )
    both = {y: deepcopy(sample) for y in ("2022", "2023")}
    assert eligible(both)
    assert not eligible({"2023": sample})
    assert not eligible(both | {"2021": sample})
    for year in both:
        for k in sample["simple"]["checks"]:
            altered = deepcopy(both)
            altered[year]["simple"]["checks"][k] = False
            assert not eligible(altered)
        for k in sample["relative"]:
            altered = deepcopy(both)
            altered[year]["relative"][k] = False
            assert not eligible(altered)


def test_paired_stress_respects_original_dates_and_direction():
    full = pd.DataFrame(
        dict(n=100, ic=[0.01, 0.02, 0.03, 0.04], partial=0.01, lift=0.01, spread=0.03)
    )
    simple = full.assign(ic=[0.12, 0.03, 0.04, 0.05], partial=0.02, lift=0.01)
    ref = pd.DataFrame(
        dict(
            full_ic=full.ic,
            without_ic=simple.ic,
            delta=full.ic - simple.ic,
            partial_delta=-0.01,
            lift_delta=0.0,
            spread_delta=0.0,
            excluded=[False, True, True, True],
        )
    )
    diff, res = compare(full, simple, ref)
    assert diff.ic.iloc[0] == pytest.approx(0.11)
    assert res["common_trim"]["simple"]["ic"] == pytest.approx(0.12)
    assert all(res["relative"].values())
    for altered in (simple.iloc[::-1], simple.assign(n=99), simple.assign(partial=0.1)):
        with pytest.raises(ValueError):
            compare(full, altered, ref)
    with pytest.raises(ValueError):
        compare(full, simple, ref.assign(excluded=True))


def test_vif_matches_auxiliary_regression():
    x = pd.DataFrame(np.random.default_rng(77).normal(size=(100, 3)), columns=list("abc"))
    x["a"] += 2 * x["b"]
    z = x - x.mean()
    other = z[["b", "c"]].to_numpy()
    residual = z.a - other @ np.linalg.lstsq(other, z.a, rcond=None)[0]
    assert geometry(x)["a"] == pytest.approx(z.a.var() / residual.var())
    with pytest.raises(ValueError):
        geometry(x.assign(a=x.b))


def test_only_development_and_fitting_years_permitted():
    with pytest.raises(ValueError, match="Development only"):
        study("2024", (["2023-12-29"], {}, {}, {}, {}, {}, set()), {}, pd.DataFrame())
