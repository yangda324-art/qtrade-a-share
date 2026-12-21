import sqlite3

import numpy as np
import pandas as pd
import pytest
from ta import volume

from qtrade.backtest.factor_clustering import correlations, cut, fit, linkage, quality
from qtrade.strategies.research_factor_atlas import ALIASES, additions, indicators
from scripts.build_factor_atlas import save_exposures, save_pairs


def test_public_series_and_volume_formulas() -> None:
    rng = np.random.default_rng(26)
    c = pd.Series(12 + rng.uniform(-1, 1, 60))
    h, lo, v = c + 0.4, c - 0.2, pd.Series(rng.uniform(1000, 5000, 60))
    h.iloc[45] = lo.iloc[45] = c.iloc[45]
    fields = indicators(np.column_stack([c, h, lo, c, v, c])[:, None, :])
    assert len(fields) == 371
    refs = dict(
        CMF20=volume.chaikin_money_flow(h, lo, c, v),
        FI13=volume.force_index(c, v),
        EMV14=volume.sma_ease_of_movement(h, lo, v),
        OBV60=volume.on_balance_volume(c, v),
        VPT60=volume.volume_price_trend(c, v),
        NVI60=volume.negative_volume_index(c, v),
    )
    for k, x in refs.items():
        assert fields[k][0] == pytest.approx(x.iloc[-1])
    assert fields["VOLUME59"][0] == pytest.approx(v.iloc[0] / v.iloc[-1])
    assert fields["HIGH1"][0] == pytest.approx(h.iloc[-2] / c.iloc[-1])
    assert fields["GKYZ20"][0] ** 2 == pytest.approx(
        fields["GK20"][0] ** 2 + np.mean(np.log(c / c.shift(1)).iloc[-20:] ** 2)
    )
    assert fields["PK20"][0] ** 2 == pytest.approx(
        np.mean(np.log(h / lo).iloc[-20:] ** 2) / (4 * np.log(2))
    )
    assert fields["RS20"][0] ** 2 == pytest.approx(
        np.mean((np.log(h / c) ** 2 + np.log(lo / c) ** 2).iloc[-20:])
    )
    assert fields["YZ20"][0] ** 2 == pytest.approx(
        np.log(c / c.shift(1)).iloc[-20:].var()
        + (1 - 0.34 / (1.34 + 21 / 19)) * fields["RS20"][0] ** 2
    )


def test_linkage_of_prices_and_volume_on_ex_date() -> None:
    days = [f"d{i:03}" for i in range(241)]
    tape = {}
    for day in days:
        p, v = (21, 1000) if day < days[-2] else (10, 2000)
        tape[day] = {
            "s": dict(
                open=p,
                high=p,
                low=p,
                close=p,
                volume=v,
                amount=p * v,
                preclose=p,
                vendor_trade_status="1",
                adjustflag="3",
                observed_activity_blocked=False,
            )
        }
    event = dict(share_multiplier=2, announcement_date=days[-3], cash_per_share_before_tax=1)
    actions = {("s", days[-2]): event, ("s", "d241"): {"share_multiplier": float("nan")}}
    base = pd.DataFrame(1.0, index=["s"], columns=list(ALIASES.values()))
    x = additions(days, base, tape, actions)
    assert x.shape == (1, 361)
    assert not set(ALIASES).intersection(x)
    np.testing.assert_allclose(x[["CLOSE2", "VOLUME2", "VWAP2", "VOLUME1", "OPEN59"]], 1)
    np.testing.assert_allclose(x[["GK20", "YZ20", "CMF20"]], 0)
    base["ROC20"] = 0
    with pytest.raises(ValueError, match="alias"):
        additions(days, base, tape, actions)


def test_pairwise_rerank_and_signed_vs_absolute() -> None:
    x = pd.DataFrame({"a": np.arange(20, dtype=float), "b": np.arange(20, dtype=float), "c": 1.0})
    x.loc[4, "a"] = np.nan
    x.loc[12, "b"] = np.nan
    y = x.copy()
    y["b"] = -y.b
    assert quality([x, y]).eligible.to_dict() == {"a": True, "b": True, "c": False}
    s = correlations([x, y], ["a", "b"])
    assert s.absolute[0, 1] == pytest.approx(1)
    assert s.signed[0, 1] == pytest.approx(0)
    y.loc[15, "b"] = np.nan
    partial = correlations([x, y], ["a", "b"])
    assert partial.periods[0, 1] == 1 and np.isnan(partial.absolute[0, 1])
    with pytest.raises(ValueError):
        linkage(partial.absolute)


def test_average_linkage_matches_all_original_pairs() -> None:
    sim = np.array(
        [[1, 0.99, 0.9, 0.3], [0.99, 1, 0.87, 0.5], [0.9, 0.87, 1, 0.1], [0.3, 0.5, 0.1, 1]]
    )
    tree = linkage(sim)
    np.testing.assert_allclose(tree[:, 2], [0.01, 0.115, 0.7])
    assert cut(tree, 0.20) == [[0, 1, 2], [3]]
    assert len(cut(tree, 0.05)) == 3
    assert cut(tree, 1) == [[0, 1, 2, 3]]


def test_medoid_and_sqlite_roundtrip() -> None:
    x = pd.DataFrame({"b": np.arange(20), "a": np.arange(20)[::-1]}).astype(float)
    q = quality([x])
    s = correlations([x], list(x))
    _, m = fit(s, q.min_coverage, list(x))
    assert set(m.representative) == {"a"}
    x.loc[1, "a"] = np.nan
    db = sqlite3.connect(":memory:")
    try:
        save_pairs(db, "2021", s)
        save_exposures(db, {"2021-12-31": x})
        assert db.execute("SELECT rho FROM pairs").fetchone()[0] == pytest.approx(-1)
        assert db.execute("SELECT count(a) FROM exposures").fetchone()[0] == 19
        with pytest.raises(ValueError):
            save_exposures(db, {"2023-01-01": x})
    finally:
        db.close()
