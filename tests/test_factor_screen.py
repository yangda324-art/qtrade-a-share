"""Synthetic tests for the public-feature screen; no local market series needed."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.factor_screen import (
    alias,
    block_probabilities,
    discover,
    holm,
    observations,
    replicate,
)
from qtrade.strategies.research_factor_library import alpha158, features


def prices():
    c = np.arange(10.0, 71.0)[:, None]
    return np.stack((c - 0.5, c + 2, c - 1, c), axis=2), c**2, c[-1]


def test_alpha158_layout_and_formulas():
    data = alpha158(*prices())
    assert len(data) == 158 and len(set(data)) == 158
    for key, expected in dict(
        KMID=0.5 / 69.5,
        KSFT2=-1 / 3,
        VWAP0=1,
        ROC60=10 / 70,
        MA5=68 / 70,
        BETA5=1 / 70,
        RSQR10=1,
        RESI5=0,
        IMAX20=1,
        IMIN20=0.05,
        IMXD5=0.8,
        SUMP5=1,
        CNTP60=1,
        VMA5=np.mean(np.arange(66.0, 71.0) ** 2) / 4900,
        WVMA5=np.std(np.arange(66.0, 71.0) ** 2 / np.arange(65.0, 70.0), ddof=1)
        / np.mean(np.arange(66.0, 71.0) ** 2 / np.arange(65.0, 70.0)),
    ).items():
        assert data[key][0] == pytest.approx(expected)
    c = np.arange(66.0, 71.0)
    assert data["CORR5"][0] == pytest.approx(np.corrcoef(c, np.log1p(c**2))[0, 1])
    assert data["CORD5"][0] == pytest.approx(
        np.corrcoef(c / (c - 1), np.log1p((c / (c - 1)) ** 2))[0, 1]
    )


def test_tied_ranks_first_high_and_invalid_vwap():
    bars, v, w = prices()
    bars[-5:] = bars[-1]
    data = alpha158(bars, v, w)
    assert data["IMAX5"][0] == pytest.approx(0.2)
    assert data["RANK5"][0] == pytest.approx(0.6)
    assert np.isnan(data["RSQR5"][0]) and np.isnan(data["CORR5"][0])
    with pytest.raises(ValueError, match="units"):
        alpha158(bars, v, w * 100)


def test_known_split_and_future_rows_cannot_change_features():
    rng = np.random.default_rng(134)
    days = [f"{n:03}" for n in range(241)]
    caps = {
        str(i): dict(total=1e8 * (1 + i), status="ok", notice="000", effective="001")
        for i in range(24)
    }
    tape = {}
    for i, d in enumerate(days):
        tape[d] = {}
        for c in caps:
            price = 12 + rng.uniform(-1, 1)
            prior = tape[days[i - 1]][c]["close"] if i else 12
            tape[d][c] = dict(
                open=price - 0.1,
                high=price + rng.random(),
                low=price - 0.1 - rng.random(),
                close=price,
                preclose=prior,
                volume=1000 + i,
                amount=price * (1000 + i),
                adjustflag="3",
                vendor_trade_status="1",
                observed_activity_blocked=False,
            )
    base = features(days, caps, tape, {})
    assert base.shape == (24, 167)
    assert base.loc["0", "Price_Chg120D"] == pytest.approx(
        tape["240"]["0"]["close"] / tape["120"]["0"]["close"] - 1
    )
    for d in days[:-10]:
        r = tape[d]["0"]
        for f in ("open", "high", "low", "close", "preclose"):
            r[f] *= 2
        r["volume"] /= 2
    tape["241"] = {}
    actions = {
        ("0", "231"): dict(
            share_multiplier=2, announcement_date="213", cash_per_share_before_tax=0
        ),
        ("0", "241"): dict(share_multiplier=100),
    }
    pd.testing.assert_frame_equal(base, features(days, caps, tape, actions))


def test_partial_and_coverage():
    rng = np.random.default_rng(6)
    y = pd.Series(rng.normal(size=60))
    x = pd.DataFrame({"good": y, "bad": y, "flat": 1.0})
    x.loc[:4, "bad"] = np.nan
    stats = observations(x, y, {c: dict(total=c + 1) for c in y.index})
    assert stats["good"]["ic"] == pytest.approx(1)
    assert stats["good"]["partial"] == pytest.approx(1)
    assert stats["bad"]["invalid"] and stats["flat"]["invalid"]
    with pytest.raises(ValueError, match="Misaligned"):
        observations(x, y[::-1], {})


def test_exact_blocks_and_familywise_adjustment():
    matrix = np.ones((11, 2))
    matrix[:, 1] *= -0.5
    assert block_probabilities(matrix, simultaneous=False).tolist() == [1 / 64, 1.0]
    assert block_probabilities(matrix, simultaneous=True)[0] == 2 / 64
    assert holm({"a": 0.015, "b": 0.02, "c": 0.10}) == pytest.approx(
        {"a": 0.045, "b": 0.045, "c": 0.1}
    )
    assert alias("VSUMD30") == "VSUMP30"
    assert alias("SUMN5") == "SUMP5"
    assert alias("Price_Chg20D") == "ROC20"


def test_direction_lock_and_no_validation_backfill():
    rng = np.random.default_rng(15)
    x = pd.DataFrame(rng.normal(size=(100, 10)), columns=[f"x{k}z" for k in range(10)])
    x["ROC20"] = x["x0z"]
    x["amplitude"] = x["x1z"]
    x["Price_Chg20D"] = -x["x2z"]
    frames = {f"2021-{i:02}": x for i in range(1, 12)}

    def row(i):
        positive = dict(lift=1.0, spread=1.0, groups=[0.0] * 5)
        negative = dict(lift=-1.0, spread=-1.0, groups=[0.0] * 5)
        return {"n": 100, "ic": -0.1 - 0.001 * i, "partial": -0.07, "-1": positive, "1": negative}

    stats = {d: {k: row(i) for k in x} for i, d in enumerate(frames)}
    summary, lock = discover(frames, stats)
    assert len(lock) == 5 and set(lock.values()) == {-1}
    assert summary["amplitude"]["status"] == "reference"
    assert not {"x0z", "ROC20"} <= set(lock)
    assert "Price_Chg20D" not in lock
    with pytest.raises(ValueError, match="mix years"):
        replicate(lock, stats)
    reversed_year = {
        d.replace("2021", "2022"): {k: v[k] | {"ic": 0.1, "partial": 0.1} for k in lock}
        for d, v in stats.items()
    }
    result = replicate(lock, reversed_year)
    assert all(
        not s["passed"] and s["direction"] == -1 and s["holm"] == 1.0 for s in result.values()
    )
    with pytest.raises(ValueError, match="Unlocked"):
        replicate(lock, {t: v | {"extra": row(0)} for t, v in reversed_year.items()})
