"""Constructed returns and schedules only."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from qtrade.backtest.salience import admitted_plans, diagnostics, evaluate
from qtrade.strategies.research_salience import cross_section, negative_salience
from scripts.study_salience import gated_accounts


def test_market_context_changes_score_at_fixed_returns() -> None:
    x = np.zeros((20, 1))
    x[:2, 0] = [0.05, -0.05]
    # Tied up and down moves cancel without a market. When the up move
    # matches peers, the isolated down move is the salient one.
    zero = np.zeros(20)
    assert negative_salience(x, zero)[0] == pytest.approx(0)
    m = zero.copy()
    m[0] = 0.05
    value = negative_salience(x, m)[0]
    assert value == pytest.approx(0.05 * (1 - 0.7**10) / (1 + 19 * 0.7**10))
    m[0], m[1] = 0, -0.05
    assert negative_salience(x, m)[0] == pytest.approx(-value)
    assert negative_salience(x, x[:, 0])[0] == pytest.approx(0)


def test_normalization_and_missing_observations() -> None:
    r = np.arange(1, 21, dtype=float) / 1000
    ref = np.zeros(20)
    # Day 1 outranks day 20 despite a smaller gap (0.001 versus 0.0011).
    ref[-1] = 0.0189
    order = list(range(18, -1, -1)) + [19]
    expected = r.mean() - np.average(r[order], weights=0.7 ** np.arange(20))
    assert negative_salience(r[:, None], ref)[0] == pytest.approx(expected)
    with pytest.raises(ValueError, match="20 finite"):
        negative_salience(r[1:, None], ref)
    r[4] = np.nan
    with pytest.raises(ValueError, match="20 finite"):
        negative_salience(r[:, None], ref)


def test_control_orthogonality_and_pinned_selection() -> None:
    rng = np.random.default_rng(19)
    dates = [str(date(2021, 1, 1) + timedelta(days=i)) for i in range(241)]
    codes = [f"s{i:02d}" for i in range(45)]
    close = 20 * np.cumprod(1 + rng.normal(0, 0.02, (241, len(codes))), axis=0)
    tape = {
        d: {
            c: dict(
                close=close[i, j],
                preclose=close[max(0, i - 1), j],
                volume=rng.integers(100, 999),
                adjustflag="3",
            )
            for j, c in enumerate(codes)
        }
        for i, d in enumerate(dates)
    }
    market = dict(zip(dates, 100 * np.cumprod(1 + rng.normal(0, 0.01, 241)), strict=True))
    caps = {
        c: dict(
            status="ok",
            notice=dates[0],
            effective=dates[0],
            listed=100,
            shares=200,
            total=rng.uniform(2, 4),
            float=rng.uniform(1, 2),
        )
        for c in codes
    }
    raw, controls, score = cross_section(dates, tape, market, {}, caps)
    assert controls.shape == (45, 13)
    np.testing.assert_allclose(controls.T @ score, 0, atol=1e-8)
    names = score.nlargest(20).index.tolist()
    samples = {"dev": {"d": ("t1", "t11", raw, controls, score, names)}}
    label = dict(codes=codes, entry="t1", exit="t11", future=rng.normal(size=45).tolist())
    labels = {"dev": {"d": label}}
    first = evaluate(samples, labels)["dev"]["d"]
    label["future"] = [-x for x in label["future"]]
    second = evaluate(samples, labels)["dev"]["d"]
    assert first["target"] == second["target"] == names
    assert first["partial"] == pytest.approx(-second["partial"])
    label["codes"] = codes[::-1]
    with pytest.raises(ValueError, match="alignment"):
        evaluate(samples, labels)


def test_gate_and_no_account_when_any_check_fails(tmp_path: Path) -> None:
    row = dict(
        codes=["a"],
        quintiles=[0] * 5,
        ic=0.04,
        partial=0.03,
        lift=0.001,
        top=0.002,
        pool=0.001,
        spread=0.001,
        raw_ic=0.06,
        residual_share=0.2,
        no_market_corr=0.8,
    )
    records = {
        k: {i: row.copy() for i in range(n)} for k, n in (("dev", 48), ("2023", 23), ("2024", 23))
    }
    valid = diagnostics(records)
    assert valid["passed"]
    assert len(admitted_plans(valid, {"2023": {}, "2024": {}})) == 2
    for period, stat in (("dev", "partial"), ("2023", "partial"), ("2024", "ic"), ("2024", "lift")):
        for rec in records[period].values():
            rec[stat] = -0.1
        bad = diagnostics(records)
        assert not bad["passed"]
        out = tmp_path / "accounts"
        assert not gated_accounts(out, bad, {}, ())["replayed"]
        assert not out.exists()
        for rec in records[period].values():
            rec[stat] = row[stat]
    del records["dev"][0]
    with pytest.raises(ValueError, match="Incomplete"):
        diagnostics(records)
