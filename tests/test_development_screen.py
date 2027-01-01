"""Offline checks for the development-only factor screen."""

import numpy as np
import pandas as pd

from qtrade.backtest import development_screen as ds
from scripts import build_development_ranks as ranks
from scripts import screen_development_atlas as screen


def test_all_atlas_columns_match_on_split_and_cash():
    rng = np.random.default_rng(22)
    codes = [f"s{i:02}" for i in range(30)]
    days = [f"{i:03}" for i in range(241)]
    cash = np.zeros((30, 241))
    mult = np.ones_like(cash)
    mult[0, -13] = 2
    cash[1, -30] = 0.3
    events = {
        (codes[i], days[j]): dict(
            announcement_date="001",
            share_multiplier=mult[i, j],
            cash_per_share_before_tax=cash[i, j],
        )
        for i, j in [(0, -13), (1, -30)]
    }
    shares = {c: dict.fromkeys(days, 2e7) for c in codes}
    shares[codes[0]].update(dict.fromkeys(days[:-13], 1e7))
    tape = {}
    for j, d in enumerate(days):
        tape[d] = {}
        for i, c in enumerate(codes):
            prev = tape[days[j - 1]][c]["close"] if j else 10.0
            close = (prev - cash[i, j]) / mult[i, j] * rng.uniform(0.98, 1.02)
            v = int(rng.integers(20000, 200000))
            tape[d][c] = dict(
                close=close,
                preclose=prev,
                open=close + rng.uniform(-0.1, 0.1),
                high=close + rng.uniform(0.1, 0.3),
                low=close - rng.uniform(0.1, 0.3),
                volume=v,
                amount=v * (close + 0.03),
                adjustflag="3",
                vendor_trade_status="1",
                observed_activity_blocked=False,
            )
    caps = {
        c: dict(status="ok", notice="001", effective="002", total=(i + 1) * 1e9, listed=2e7)
        for i, c in enumerate(codes)
    }
    a = ranks.atlas
    base = a.features(days, caps, tape, events)
    extra = a.additions(days, base, tape, events)
    ref = base.join(a.public_features(days, codes, caps, tape, events, shares)).join(extra)
    bars = np.array(
        [[[tape[d][c][k] for k in ranks.raw.BARS[:7]] + [1, 0] for d in days] for c in codes]
    )
    x = ranks.factors(
        codes,
        bars,
        cash,
        mult,
        np.array([caps[c]["total"] for c in codes]),
        np.array([[shares[c][d] for c in codes] for d in days[-21:]]),
    )
    assert x.shape == (30, 677)
    pd.testing.assert_frame_equal(x[ref.columns], ref, rtol=1e-8, atol=1e-8)


def test_midrank_ties_missing_and_opposite_sign():
    x = pd.DataFrame({"a": [1.0, 2.0, 2.0, np.nan, 2.0], "b": [-1.0, -2.0, -2.0, np.nan, -2.0]})
    encoded = (2 * x.rank()).fillna(0).to_numpy(dtype=np.uint16)
    u, coverage = ds.exposures(encoded)
    np.testing.assert_allclose(coverage, 0.8)
    np.testing.assert_allclose(u[:, 0], -u[:, 1])
    np.testing.assert_allclose(ds.tails(encoded, True)[:, 0], [0, 1 / 3, 1 / 3, 0, 1 / 3])
    np.testing.assert_allclose(ds.tails(encoded, False)[:, 0], [1, 0, 0, 0, 0])


def test_linkage_keeps_direct_cross_group_pair():
    mat = np.array(
        [[1, 0.96, 0.85, 0.97], [0.96, 1, 0.74, 0.97], [0.85, 0.74, 1, 0.97], [0.97, 0.97, 0.97, 1]]
    )
    labels, a, b = ds.groups(mat, np.array([True, True, True, False]))
    assert labels.tolist() == [1, 1, 2, 0]
    assert set(zip(a, b, strict=True)) == {(0, 1), (0, 2)}


def test_partial_matches_direct_projection_and_rejects_duplicate():
    rng = np.random.default_rng(123)
    u = rng.normal(size=(150, 2))
    x = rng.normal(size=(150, 2))
    x[:, 0] += 2 * u[:, 1]
    y = x[:, 0] + rng.normal(size=150)
    y[8] = np.nan
    controls = np.column_stack((np.ones(len(x)), u))
    _, ic, z = ds.scores(x, controls, y)
    val = ds.partial(ic[:1], ic[1:], np.array([z[:, 0] @ z[:, 1]]))
    obs = np.isfinite(y)
    w = np.column_stack((controls, x[:, 1]))[obs]
    both = np.column_stack((x[obs, 0], pd.Series(y[obs]).rank()))
    resid = both - w @ np.linalg.lstsq(w, both, rcond=None)[0]
    np.testing.assert_allclose(val, np.corrcoef(resid.T)[0, 1])
    np.testing.assert_array_equal(ds.partial(ic, ic, np.ones(2)), [0, 0])


def test_prior_fit_only_and_block_adjustment():
    train = np.arange(5)
    tests = np.arange(5, 37).reshape(4, 8)
    folds = [(train, v) for v in tests]
    a = np.full((37, 1), 0.1)
    b = a.copy()
    r = np.zeros_like(a)
    original = ds.combine(a, b, r, folds)
    np.testing.assert_allclose(ds.combine(a, a, np.ones_like(r), folds)[5:], a[5:])
    b[-1] = -1
    np.testing.assert_allclose(ds.combine(a, b, r, folds)[:-1], original[:-1])
    assert screen.directions(b, train)[0] == 1
    p = ds.adjusted_p(a, folds)[0]
    assert p == 1 / 256
    assert ds.adjusted_p(np.column_stack((a, -a)), folds)[0] == 2 * p
    assert ds.adjusted_p(np.column_stack((a, a)), folds)[0] == p


def test_correlated_member_can_earn_a_second_place():
    info = pd.DataFrame(
        dict(
            factor=["b", "a", "c"],
            group=1,
            valid_oof=1.0,
            ic=[0.04, 0.06, 0.03],
            positive_quarters=4,
            positive_cohorts=3,
            spread=0.001,
            p_max=[0.01, 0.03, 0.2],
            coverage=0.99,
        )
    )
    pairs = pd.DataFrame(
        dict(
            candidate=["b", "c", "c"],
            given=["a", "a", "b"],
            increment=[True, True, False],
            p_max=0.01,
        )
    )
    screen.decide(info, pairs)
    assert info.decision.tolist() == ["candidate", "candidate", "substitute"]
    assert info.blocked_by.tolist() == ["", "", "b"]
