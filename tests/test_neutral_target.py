"""Synthetic checks; no market files or historical orders."""

import numpy as np
import pandas as pd
import pytest

from scripts.study_neutral_target import allow_replay, assess, nt


def sample():
    codes = np.array([p + str(1000 + k) for p in ("sh.60", "sz.30", "sh.688") for k in range(100)])
    rng = np.random.default_rng(9)
    size = rng.normal(size=(len(codes), 2))
    return codes, size, rng


def test_removes_group_and_both_size_terms_without_reassigning_missing():
    codes, size, rng = sample()
    z = nt.design(codes, size)
    np.testing.assert_array_equal(z[:, :15].sum(axis=0), 20)
    gross = rng.normal(size=len(codes))
    gross[::11] = np.nan
    ok = np.isfinite(gross)
    e, rank = nt.targets(z, gross)
    shifted, other = nt.targets(z, gross + z @ rng.normal(size=z.shape[1]))
    assert np.isnan(e[~ok]).all()
    np.testing.assert_allclose(shifted, e, atol=1e-10)
    np.testing.assert_allclose(other, rank, atol=1e-10)
    np.testing.assert_allclose(z[ok].T @ e[ok], 0, atol=1e-9)
    np.testing.assert_allclose(z[ok].T @ rank, 0, atol=1e-9)
    with pytest.raises(ValueError, match="No residual"):
        nt.targets(z, z @ np.arange(z.shape[1]))


def test_no_substitute_or_constant_winner():
    codes, size, rng = sample()
    z = nt.design(codes, size)
    score = np.arange(len(codes))
    top = nt.membership(codes, score)
    gross = rng.normal(size=len(codes))
    gross[top[:2]] = np.nan
    e, _ = nt.targets(z, gross)
    outcome = assess.measure(score, top, z, gross, e)
    assert outcome["observed"] == 18
    assert outcome["top20"] == pytest.approx(e[top[2:]].mean())
    assert not len(nt.membership(codes, np.ones(len(codes))))


def test_equal_date_gram_and_fixed_penalties():
    codes, size, rng = sample()
    z = nt.design(codes, size)
    hist = []
    for i in range(2):
        x = rng.normal(size=(len(codes), 6))
        g = x[:, 0] + rng.normal(size=len(codes))
        if i:
            g[::3] = np.nan
        hist.append(nt.moments(x, z, g))
        assert hist[-1][-1, -1] == pytest.approx(1)
    gram = np.mean(hist, axis=0)
    w, errors = nt.fit(gram)
    np.testing.assert_allclose(
        w["ridge"], np.linalg.solve(gram[:-1, :-1] + 0.4 * np.eye(6), gram[:-1, -1])
    )
    assert max(errors.values()) < 1e-8


def test_gate_is_paired_and_requires_tradable_head():
    dates = [
        str(d.date())
        for year, n in [(2024, 44), (2025, 44), (2026, 32)]
        for d in pd.bdate_range(f"{year}-01-02", periods=n, freq="5B")
    ]
    k = np.arange(120)
    v = pd.DataFrame(
        dict(
            signal=dates,
            entry=k,
            exit=k + 4,
            cohort=k % 4,
            scheduled=k % 4 == 0,
            raw=0.01,
            partial=0.02,
            ic=0.03,
            top5=0.002,
            spread=0.005,
            top20=0.003,
            observed=20,
            g1=0.002,
            g2=0.001,
            g3=0,
            g4=-0.001,
            g5=-0.003,
            overlap=5,
            coverage=0.99,
        )
    )
    pair = pd.concat(
        [v.assign(version="old", ic=0.01, top20=0.001), v.assign(version="new")], ignore_index=True
    )
    _, good = assess.assess(pair)
    assert good["passed"]
    pair.loc[120, "observed"] = 17
    _, bad = assess.assess(pair)
    assert not bad["passed"] and not bad["checks"]["coverage"]
    assert not allow_replay({"ols": good, "elastic": good, "ridge": bad})
    pair.loc[120, "signal"] = "2021-01-01"
    with pytest.raises(ValueError, match="calendar"):
        assess.assess(pair)
