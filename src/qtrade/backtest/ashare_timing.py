"""Historical market labels and preregistered date-level timing diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies.research_ashare_timing import FACTORS


def market_outcome(
    bars: np.ndarray, cash: np.ndarray, multiplier: np.ndarray, gross: np.ndarray
) -> dict:
    """Fixed membership for each open-to-open label. No reinvestment of cash dividends."""
    n = len(gross)
    if bars.shape[:2] != (n, 21) or cash.shape != (n, 21) or multiplier.shape != (n, 21):
        raise ValueError("Need entry through exit, inclusive")
    ok = np.isfinite(gross)
    if not n or ok.mean() < 0.98:
        raise ValueError("Incomplete labels")
    opening = bars[ok, 0, 0]
    marks = np.column_stack((bars[ok, :20, 3], bars[ok, -1, 0]))
    if not np.isfinite(marks).all() or (marks <= 0).any() or (opening <= 0).any():
        raise ValueError("Missing price path")
    # Exclude entry-date entitlements. A distribution on the exit date is ours.
    qty = np.column_stack((np.ones(len(opening)), multiplier[ok, 1:].cumprod(axis=1)))
    payments = np.column_stack(
        (np.zeros(len(opening)), (qty[:, :-1] * cash[ok, 1:]).cumsum(axis=1))
    )
    value = (qty * marks + payments) / opening[:, None]
    if not np.allclose(value[:, -1] - 1, gross[ok], atol=1e-11, rtol=0):
        raise ValueError("Archived horizon return mismatch")
    nav = np.r_[1.0, value.mean(axis=0)]
    missing = int((~ok).sum())
    return dict(
        n=n,
        missing=missing,
        market=float(gross[ok].mean()),
        drawdown=float(np.max(1 - nav / np.maximum.accumulate(nav))),
        **{
            name: float((gross[ok].sum() + missing * change) / n)
            for name, change in (("loss_fill", -1), ("flat_fill", 0), ("gain_fill", 1))
        },
    )


def aucs(score: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Tie-adjusted Mann-Whitney AUC for each row of paired draws."""
    if (
        score.shape != event.shape
        or score.ndim != 2
        or not np.isfinite(score).all()
        or event.dtype != bool
    ):
        raise ValueError("Expected finite scores and paired binary events")
    ranks = pd.DataFrame(score).rank(axis=1).to_numpy()
    n = event.sum(axis=1)
    denom = n * (event.shape[1] - n)
    numerator = (ranks * event).sum(axis=1) - n * (n + 1) / 2
    return np.divide(numerator, denom, out=np.full(len(n), np.nan), where=denom > 0)


def auc(score: np.ndarray, event: np.ndarray) -> float:
    return float(aucs(score[None, :], event[None, :])[0])


def blocks(year: np.ndarray, length: int, draws: int = 5000) -> np.ndarray:
    """Circular blocks sampled within each year, retaining each year's weight."""
    rng = np.random.default_rng(61024)
    packed = []
    for y in np.unique(year):
        ix = np.flatnonzero(year == y)
        n = len(ix)
        if n < length or not np.all(np.diff(ix) == 1):
            raise ValueError("Incomplete yearly block")
        starts = rng.integers(n, size=(draws, (n + length - 1) // length))
        sample = (starts[:, :, None] + np.arange(length)) % n
        packed.append(ix[sample.reshape(draws, -1)[:, :n]])
    return np.hstack(packed)


def summarize(frame: pd.DataFrame) -> dict:
    risk = frame.alarm.to_numpy(bool)
    returns = frame.market.to_numpy(float)
    score = frame.score.to_numpy(float)
    down = returns < 0
    draw = frame.drawdown.to_numpy() >= 0.05

    def avg(v: np.ndarray, mask: np.ndarray) -> float:
        return float(v[mask].mean()) if mask.any() else np.nan

    return dict(
        days=len(score),
        alerts=int(risk.sum()),
        down=int(down.sum()),
        detected=int((risk & down).sum()),
        false_alarm=int((risk & ~down).sum()),
        auc=auc(score, down),
        down_alert=avg(down, risk),
        down_clear=avg(down, ~risk),
        return_alert=avg(returns, risk),
        return_clear=avg(returns, ~risk),
        large_loss=int((returns <= -0.05).sum()),
        large_auc=auc(score, returns <= -0.05),
        large_alert=avg(returns <= -0.05, risk),
        large_clear=avg(returns <= -0.05, ~risk),
        drawdowns=int(draw.sum()),
        draw_auc=auc(score, draw),
        draw_alert=avg(draw, risk),
        draw_clear=avg(draw, ~risk),
    )


def evaluate(frame: pd.DataFrame) -> tuple:
    if not frame.signal.is_monotonic_increasing or not frame.signal.is_unique:
        raise ValueError("Unordered samples")
    year = frame.signal.str[:4].to_numpy()
    if not np.array_equal(year, np.repeat(["2024", "2025", "2026"], [44, 44, 32])):
        raise ValueError("Expected full Phase 5 evaluation calendar")
    rows = {"all": summarize(frame)}
    annual = []
    for key in np.unique(year):
        row = summarize(frame.loc[year == key])
        rows[key] = row
        annual.append(row["auc"] > 0.5 and row["down_alert"] > row["down_clear"])
    sub = [frame[frame.scheduled]] + [frame[frame.cohort == k] for k in range(4)]
    for name, part in zip(["scheduled", "grid0", "grid1", "grid2", "grid3"], sub, strict=True):
        if len(part) != 30 or (part.entry.to_numpy()[1:] < part.exit.to_numpy()[:-1]).any():
            raise ValueError("Overlapping or missing robustness windows")
        rows[name] = summarize(part)
    overall = rows["all"]
    trade = rows["scheduled"]
    down = frame.market.to_numpy() < 0
    score = frame.score.to_numpy()
    intervals = {}
    for length in (4, 8):
        ix = blocks(year, length)
        sample = aucs(score[ix], down[ix])
        if np.isfinite(sample).mean() < 0.99:
            raise ValueError("Insufficient event coverage")
        intervals[str(length)] = np.nanquantile(sample, [0.025, 0.975]).tolist()
    checks = dict(
        auc=overall["auc"] >= 0.60,
        ci=intervals["4"][0] > 0.50,
        support=20 <= overall["alerts"] <= len(frame) - 20,
        frequency=overall["down_alert"] - overall["down_clear"] >= 0.10,
        economic=overall["return_clear"] - overall["return_alert"] >= 0.01,
        years=sum(annual) >= 2,
        grids=sum(rows["grid" + str(i)]["auc"] > 0.50 for i in range(4)) >= 3,
        scheduled_support=5 <= trade["alerts"] <= trade["days"] - 5,
        scheduled_down=trade["down_alert"] > trade["down_clear"],
        scheduled_return=trade["return_clear"] > trade["return_alert"],
    )
    checks = {k: bool(v) for k, v in checks.items()}
    diagnostics = {k: auc(frame[k].to_numpy(), down) for k in FACTORS}
    sensitivity = {}
    for k in ("loss_fill", "flat_fill", "gain_fill"):
        modified = frame[k].to_numpy() < 0
        sensitivity[k] = dict(changed=int((modified != down).sum()), auc=auc(score, modified))
    result = dict(
        passed=all(checks.values()),
        checks=checks,
        auc_ci95=intervals,
        component_auc=diagnostics,
        missing_label_sensitivity=sensitivity,
    )
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("period"), result
