"""Synthetic checks for the full-market replay. No historical files or downloads."""

import numpy as np
import pandas as pd
import pytest

from scripts import screen_elastic_market as screen
from scripts import study_elastic_market as runner


def test_rights_after_late_exit_must_be_covered() -> None:
    picks = runner.targets({"00": ["a"], "10": ["a"], "20": []})
    days = [f"{i:02}" for i in range(50)]
    assert runner.relevant("a", "42", days, picks)
    assert not runner.relevant("a", "43", days, picks)
    ledger = dict(
        marks=[dict(date=d) for d in days],
        journal=[
            dict(code="a", kind="fill", date="01", quantity=100, side="buy"),
            dict(code="a", kind="ex_entitlement", date="12", whole_shares=40),
            dict(code="a", kind="fill", date="43", quantity=140, side="sell"),
        ],
    )
    runner.check_rights(ledger, {("a", "44")})
    with pytest.raises(ValueError, match="delayed sale"):
        runner.check_rights(ledger, {("a", "43")})


def test_batch_scores_match_reference_and_ignore_future() -> None:
    rng = np.random.default_rng(996)
    days = pd.bdate_range("2022-01-03", periods=243).strftime("%Y-%m-%d").tolist()
    codes = [f"sh.60{i:04}" for i in range(160)]
    shape = (len(codes), len(days))
    p = np.zeros((*shape, 9))
    close = np.round(10 * np.exp(rng.normal(0, 0.01, shape).cumsum(axis=1)), 2)
    o = np.round(close * rng.uniform(0.99, 1.01, shape), 2)
    p[:, :, 0] = o
    p[:, :, 1] = np.maximum(close, o) + rng.uniform(0.01, 0.15, shape)
    p[:, :, 2] = np.minimum(close, o) - rng.uniform(0.01, 0.15, shape)
    p[:, :, 3] = close
    p[:, :, 4] = np.roll(close, 1, axis=1)
    p[:, :, 5] = rng.integers(200000, 1000000, shape)
    p[:, :, 6] = p[:, :, 5] * (close + o) / 2
    p[:, :, 7] = 1
    cap = {
        c: [
            dict(
                effective=days[0],
                change=days[0],
                notice=days[0],
                shares=1000000 + i * 12500,
                listed=int(rng.integers(250000, 990000)),
            )
        ]
        for i, c in enumerate(codes)
    }
    div, mult, bad = np.zeros(shape), np.ones(shape), np.zeros(shape, dtype=bool)
    mult[0, 100] = 1.4
    div[0, 100] = 0.3
    data = (codes, days, p, cap, div, mult, bad, {})
    w = pd.Series(rng.normal(size=18), index=screen.h.base.COLUMNS)
    score, audit = screen.signal(240, data, w, True)
    assert audit["reference_diff"] < 1e-10
    p[:, 241:] = np.nan
    bad[:, 241:] = True
    cap[codes[0]].append(
        dict(
            effective=days[240], change=days[240], notice=days[240], shares=3000000, listed=2000000
        )
    )
    data[-1][codes[0]] = days[241]
    again, _ = screen.signal(240, data, w)
    pd.testing.assert_series_equal(score, again)
    p[0, 190, 7] = 0
    bad[1, 173] = True
    p[2, 240, 8] = 1
    filtered, _ = screen.signal(240, data, w)
    assert not set(filtered.index).intersection(codes[:3])
