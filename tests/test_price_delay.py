"""Offline checks for alignment, explanatory power and admission."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from qtrade.backtest.price_delay import assess, overlap
from qtrade.strategies.research_price_delay import OLD, cross_section, price_delay
from scripts.study_price_delay import gated_accounts


def test_compound_and_lag_order_against_separate_ols() -> None:
    rng = np.random.default_rng(65)
    m = rng.normal(0, 0.02, 240)
    r = np.column_stack([m, np.roll(m, 20), rng.normal(0, 0.02, 240)])
    d, current, full = price_delay(r, m)
    weekly = [np.prod(1 + m[i : i + 5]) - 1 for i in range(0, 240, 5)]
    x = np.array([[1.0, *(weekly[t - j] for j in range(5))] for t in range(4, 48)])
    y = np.array([np.prod(1 + r[i : i + 5], axis=0) - 1 for i in range(20, 240, 5)])
    for design, fit in ((x[:, :2], current), (x, full)):
        error = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        np.testing.assert_allclose(
            fit, 1 - (error**2).sum(0) / ((y - y.mean(0)) ** 2).sum(0), atol=1e-12
        )
    assert d[0] == pytest.approx(0)
    assert full[1] == pytest.approx(1)
    assert d[1] > 0.9
    np.testing.assert_allclose(d, 1 - current / full, atol=1e-12)
    r[:20, :] = 0
    np.testing.assert_allclose(price_delay(r, m)[0], d)


def test_no_missing_or_degenerate_input() -> None:
    m = np.random.default_rng(9).normal(0, 0.01, 240)
    with pytest.raises(ValueError, match="240"):
        price_delay(m[1:, None], m)
    with pytest.raises(ValueError, match="Constant"):
        price_delay(np.zeros((240, 1)), m)
    with pytest.raises(ValueError, match="Degenerate"):
        price_delay(m[:, None], np.zeros_like(m))
    m[200] = np.nan
    with pytest.raises(ValueError, match="240"):
        price_delay(m[:, None], m)


def test_controls_and_locked_forecasts(tmp_path: Path) -> None:
    rng = np.random.default_rng(144)
    dates = [str(date(2021, 1, 1) + timedelta(days=i)) for i in range(241)]
    codes = [f"s{i:02d}" for i in range(60)]
    close = 20 * np.cumprod(1 + rng.normal(0, 0.02, (241, len(codes))), axis=0)
    tape = {
        d: {
            c: dict(
                close=close[i, j],
                preclose=close[max(0, i - 1), j],
                volume=rng.integers(100, 999),
                amount=rng.uniform(1000, 30000),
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
    raw, x, score, r2 = cross_section(dates, tape, market, {}, caps)
    assert x.shape == (60, 21) and r2.shape == (60, 2)
    np.testing.assert_allclose(x.T @ score, 0, atol=1e-8)
    names = score.nlargest(20).index.tolist()
    record = ("entry", "exit", raw, x, score, names)
    label = dict(codes=codes, entry="entry", exit="exit", future=score.tolist())
    samples = {
        k: dict.fromkeys(range(n), record) for k, n in (("dev", 48), ("2023", 23), ("2024", 23))
    }
    labels = {k: dict.fromkeys(rows, label) for k, rows in samples.items()}
    _, stats = assess(samples, labels, dict(passed=False))
    assert stats["prediction_passed"] and not stats["passed"]
    assert not gated_accounts(tmp_path, stats, {}, ())["replayed"]
    label["future"] = (-score).tolist()
    rows, stats = assess(samples, labels, dict(passed=True))
    assert rows["2024"][0]["target"] == names
    assert not stats["passed"] and not gated_accounts(tmp_path, stats, {}, ())["replayed"]


def test_overlap_absolute_per_date_and_separate_mechanical_control() -> None:
    def row(i: int) -> dict:
        corr = dict.fromkeys(OLD, 0.2)
        corr.update(current_r2=-0.96, beta=0.7 * (-1) ** i)
        return dict(
            retained13=0.83, retained20=0.7, retained21=0.16, correlation=corr, r2=[[0.02, 0.07]]
        )

    records = {
        k: {f"{k}-{i}": row(i) for i in range(n)}
        for k, n in (("dev", 48), ("2023", 23), ("2024", 23))
    }
    out = overlap(records)
    assert not out["passed"] and out["stages"]["pooled"]["closest"] == "beta"
    assert out["stages"]["pooled"]["weak_full"] == 46
    for group in records.values():
        for r in group.values():
            r["correlation"]["beta"] = 0.1
    assert overlap(records)["passed"]
    for r in records["dev"].values():
        r["retained20"] = 0.49
    assert not overlap(records)["passed"]
