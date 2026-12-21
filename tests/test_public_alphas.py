"""Small deterministic fixtures only; no user financial data or network."""

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.public_alpha_screen import deduplicate, select, validate
from qtrade.strategies.research_public_alphas import (
    _corr,
    _decay,
    _smooth,
    _tsrank,
    public_features,
)
from scripts.study_public_alphas import catalog


def synthetic():
    rng = np.random.default_rng(13)
    days = [f"{j:03}" for j in range(241)]
    codes = [f"s{j:02}" for j in range(22)]
    caps = {
        c: dict(notice="001", effective="001", status="ok", total=3e7 * (i + 1), listed=1e7)
        for i, c in enumerate(codes)
    }
    shares = {c: dict.fromkeys(days, 1e7) for c in codes}
    tape = {}
    for i, d in enumerate(days):
        tape[d] = {}
        for c in codes:
            close = round(float(rng.uniform(9, 16)), 2)
            q = 100 * int(rng.integers(50, 2000))
            tape[d][c] = dict(
                close=close,
                open=close + 0.3,
                high=close + 0.6,
                low=close - 0.5,
                volume=q,
                amount=q * (close + 0.2),
                adjustflag="3",
                preclose=tape[days[i - 1]][c]["close"] if i else close,
                vendor_trade_status="1",
                observed_activity_blocked=False,
            )
    return days, codes, caps, tape, {}, shares


def test_all_names_and_last_bar_identities():
    args = synthetic()
    days, codes, caps, tape, _, shares = args
    scores = public_features(*args)
    assert set(scores) == set(catalog()) and scores.shape == (22, 149)
    bars = [tape[d][codes[0]] for d in days]
    c = np.array([r["close"] for r in bars])
    v = np.array([r["volume"] for r in bars])
    a = np.array([r["amount"] for r in bars])
    row = scores.iloc[0]
    assert pytest.approx(-np.corrcoef(c[-10:] + 0.3, v[-10:])[0, 1]) == row.W006
    assert pytest.approx(np.sqrt((c[-1] + 0.6) * (c[-1] - 0.5)) - a[-1] / v[-1]) == row.W041
    assert pytest.approx(-0.3 / 1.101) == row.W101
    assert pytest.approx((c[-1] / c[-7] - 1) * 100) == row.G020
    assert pytest.approx(a[-20:].std(ddof=1)) == row.G095
    assert pytest.approx(v[-20:].std(ddof=1)) == row.G100
    assert (
        pytest.approx((abs(np.diff(c[-21:]) / c[-21:-1]) / a[-20:])[np.diff(c[-21:]) < 0].mean())
        == row.G144
    )
    assert pytest.approx(v[-20:].std(ddof=1) / shares[codes[0]][days[-1]]) == row.STR
    assert pytest.approx(np.polyfit(np.arange(20), c[-20:], 1)[0]) == row.G116
    assert (
        pytest.approx(
            np.maximum.reduce(
                [np.full(6, 1.1), abs(c[-6:] + 0.6 - c[-7:-1]), abs(c[-6:] - 0.5 - c[-7:-1])]
            ).mean()
        )
        == row.G175
    )
    assert (
        abs(scores.COV.corr(np.log(pd.Series({k: val["total"] for k, val in caps.items()}))))
        < 1e-10
    )


def test_split_and_future_guard():
    args = synthetic()
    days, codes, caps, tape, actions, shares = args
    before = public_features(*args)
    c = codes[0]
    for d in days[:-10]:
        for k in ("open", "low", "high", "close", "preclose"):
            tape[d][c][k] *= 2
        tape[d][c]["volume"] /= 2
        shares[c][d] /= 2
    actions[c, days[-10]] = dict(
        share_multiplier=2, cash_per_share_before_tax=0, announcement_date="227"
    )
    actions[c, "241"] = dict(share_multiplier=9)
    tape["241"] = {}
    pd.testing.assert_frame_equal(before, public_features(*args), rtol=1e-8, atol=1e-8)
    caps[c]["notice"] = days[-1]
    with pytest.raises(ValueError, match="share history"):
        public_features(*args)


def test_operators_end_alignment_and_ties():
    a = np.array([2.0, 1.0, 4.0, 4.0])[:, None]
    assert _tsrank(a, 4).item() == pytest.approx(3.5 / 4)
    assert _decay(a, 3).item() == pytest.approx((1 + 8 + 12) / 6)
    assert _smooth(a, 2)[-1, 0] == pytest.approx(3.375)
    assert _corr(a, a[-3:], 3).item() == pytest.approx(1.0)
    assert np.isnan(_corr(a, a, 2).item())
    with pytest.raises(ValueError, match="Short history"):
        _corr(a, a, 5)


def test_dedup_is_sign_invariant_training_only_and_rejects_sparse_data():
    rng = np.random.default_rng(34)
    d = [f"2021-{i:02}" for i in range(1, 12)]
    old = {t: pd.DataFrame({"old": rng.normal(size=100)}) for t in d}
    new = {t: pd.DataFrame({"W006": rng.normal(size=100), "G088": -old[t].old}) for t in d}
    for x in new.values():
        x["twin"] = -x.W006
        x["binary"] = x.W006 > 0
        x["sparse"] = x.W006
    new[d[0]].loc[:5, "sparse"] = np.nan
    status, corr = deduplicate(new, old)
    assert status["G088"]["status"] == "previous:old"
    assert status["twin"]["status"] == "duplicate:W006"
    assert status["binary"]["status"] == status["sparse"]["status"] == "coverage_or_ties"
    assert status["W006"]["status"] == "test"
    assert corr.loc["twin", "W006"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="2021"):
        deduplicate(new | {"2022-01": new[d[0]]}, old)


def test_family_pruning_and_cross_round_holm():
    keys = ["G043", "G084", "W006"]

    def row(v):
        return dict(
            n=120, ic=v, partial=v, **{"1": dict(groups=[0.01] * 5, spread=0.01, lift=0.01)}
        )

    train = {
        f"2021-{i:02}": {k: row(0.1 - 0.01 * j + i * 0.001) for j, k in enumerate(keys)}
        for i in range(1, 12)
    }
    corr = pd.DataFrame(np.eye(3), index=keys, columns=keys)
    summary, lock = select(
        {k: dict(status="test") for k in keys}, corr, train, dict.fromkeys(keys, "test")
    )
    assert summary["G084"]["status"] == "similar:G043"
    assert set(lock) == {"G043", "W006"}
    valid = {f"2022-{i:02}": {k: row(0.1) for k in lock} for i in range(1, 12)}
    result = validate(lock, valid, {f"p{i}": {"p": 0.4} for i in range(5)})
    assert result["W006"]["holm"] == 2 / 64
    assert result["W006"]["both_holm"] == 7 / 64
    assert not result["W006"]["across_rounds"]
