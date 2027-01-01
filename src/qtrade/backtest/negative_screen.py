"""Phase 10: audit frozen downside screens, not a stock-return forecasting model."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from qtrade.backtest.ashare_timing import blocks
from qtrade.strategies.research_fixed_models import bucket, headroom


def groups(scores: np.ndarray) -> np.ndarray:
    if scores.ndim != 1 or len(np.unique(scores)) < 2:
        raise ValueError("Uninformative or invalid screen")
    return np.stack((bucket(scores, 0.8, 1), bucket(scores, 0, 0.8)))


def portfolios(codes: np.ndarray, scores: np.ndarray, cells: np.ndarray) -> dict:
    """One persistent, label-free priority list; substitute only inside original cells."""
    if len(codes) < 20 or len(set(codes)) != len(codes) or not np.isfinite(scores).all():
        raise ValueError("Invalid signal universe")
    excluded = set(np.lexsort((codes, scores))[: len(codes) // 5])
    order = sorted(
        range(len(codes)), key=lambda i: hashlib.sha256(("61024:" + codes[i]).encode()).digest()
    )
    initial = order[:20]
    remaining = [i for i in order[20:] if i not in excluded]
    screened = []
    for i in initial:
        if i not in excluded:
            screened.append(i)
            continue
        substitute = next((j for j in remaining if cells[i] == cells[j]), None)
        if substitute is not None:
            screened.append(substitute)
            remaining.remove(substitute)
    return {"base": codes[initial].tolist(), "screen": codes[screened].tolist()}


def controls(z: np.ndarray, liquidity: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two stored, double-rank columns. Zero is missing, not zero trading activity."""
    if liquidity.shape != (len(z), 2) or not np.isfinite(z).all():
        raise ValueError("Invalid controls")
    known = np.isfinite(liquidity) & (liquidity > 0)
    ranks = pd.DataFrame(np.where(known, liquidity, np.nan)).rank().to_numpy()
    pct = (ranks - 0.5) / np.maximum(known.sum(axis=0), 1)
    pct[~known] = 0.5
    bins = (5 * pct).astype(int)
    x = np.column_stack((z, pct, ~known, np.eye(5)[bins[:, 0]], np.eye(5)[bins[:, 1]]))
    liquid = known.all(axis=1) & (bins[:, 0] > 0) & (bins[:, 1] < 4)
    return x, known.all(axis=1), liquid


def _residual(x: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    # Use only for attribution. Constant event vectors (no crashes) are valid.
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    q = u[:, s > 1e-9]
    return outcomes - q @ (q.T @ outcomes)


def measure(w: np.ndarray, z: np.ndarray, liquidity: np.ndarray, gross: np.ndarray) -> dict:
    """Keep original G5/R weights through missing-label and liquidity diagnostics."""
    n = len(z)
    if (
        w.shape != (2, n)
        or gross.shape != (n,)
        or np.isinf(gross).any()
        or not np.isfinite(w).all()
        or (w < 0).any()
        or not np.allclose(w.sum(axis=1), 1)
        or not np.allclose(np.array([0.2, 0.8]) @ w, 1 / n)
    ):
        raise ValueError("Group alignment or labels invalid")
    x, known, liquid = controls(z, liquidity)
    ok = np.isfinite(gross)
    if ok.sum() < 20:
        raise ValueError("Too few outcomes")
    low, cov_low = headroom(w[0], gross)
    rest, cov_rest = headroom(w[1], gross)
    y = gross[ok].astype(float)
    event = (y <= -0.10).astype(float)
    weights = w[:, ok] / np.array([[cov_low], [cov_rest]])
    raw_risk = weights @ event
    style = weights @ _residual(z[ok], y)
    clipped = np.clip(y, *np.quantile(y, [0.01, 0.99]))
    adj = weights @ _residual(x[ok], np.column_stack((y, event, clipped)))
    keep = ok & liquid
    mass = w[:, keep].sum(axis=1)
    if mass.min() <= 0:
        raise ValueError("No liquid comparison")
    reduced = (w[:, keep] / mass[:, None]) @ _residual(
        x[keep], np.column_stack((gross[keep], gross[keep] <= -0.10))
    )
    # Both legs share one fitted benchmark, even at a fractional boundary.
    bad_low, bad_rest = np.where(ok, gross, 0.10), np.where(ok, gross, -0.10)
    mix = n * (0.2 * w[0] * bad_low + 0.8 * w[1] * bad_rest)
    fitted = mix - _residual(x, mix)
    return dict(
        n=n,
        labels=int(ok.sum()),
        liquid_n=int(keep.sum()),
        cover_low=cov_low,
        cover_rest=cov_rest,
        cover_liquidity=known.mean(),
        market=y.mean(),
        raw_low=low,
        raw_rest=rest,
        raw_gap=rest - low,
        raw_lift=rest - y.mean(),
        style_low=style[0],
        style_gap=style[1] - style[0],
        low=adj[0, 0],
        rest=adj[1, 0],
        gap=adj[1, 0] - adj[0, 0],
        lift=adj[1, 0],
        clipped_gap=adj[1, 2] - adj[0, 2],
        liquid_gap=reduced[1, 0] - reduced[0, 0],
        adverse_gap=w[1] @ (bad_rest - fitted) - w[0] @ (bad_low - fitted),
        risk_low=raw_risk[0],
        risk_rest=raw_risk[1],
        raw_risk=raw_risk[0] - raw_risk[1],
        risk=adj[0, 1] - adj[1, 1],
        liquid_risk=reduced[0, 1] - reduced[1, 1],
        events=int(event.sum()),
    )


def assess(daily: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    daily = daily.sort_values("signal").reset_index(drop=True)
    year = daily.signal.str[:4].to_numpy()
    years = ["2024", "2025", "2026"]
    if (
        not daily.signal.is_unique
        or not np.array_equal(year, np.repeat(years, [44, 44, 32]))
        or not ((daily.signal < daily.entry) & (daily.entry < daily.exit)).all()
        or not np.isfinite(daily.select_dtypes("number").to_numpy()).all()
    ):
        raise ValueError("Invalid history")
    scheduled = daily.scheduled.to_numpy(bool)
    if not np.array_equal(year[scheduled], np.repeat(years, [11, 11, 8])):
        raise ValueError("Unexpected scheduled dates")
    masks = {
        "all": np.ones(len(year), bool),
        **{y: year == y for y in years},
        "scheduled": scheduled,
        **{f"grid{k}": daily.cohort.to_numpy() == k for k in range(4)},
        **{f"omit{y}": year != y for y in years},
    }
    for name, values in (("calm", daily.market.abs()), ("without_best", daily.gap)):
        mask = np.ones(len(year), bool)
        mask[values.nlargest(12, keep="first").index] = False
        masks[name] = mask
    rows = []
    for name, mask in masks.items():
        part = daily[mask]
        if (name.startswith("grid") or name == "scheduled") and (
            len(part) != 30 or (part.entry.to_numpy()[1:] < part.exit.to_numpy()[:-1]).any()
        ):
            raise ValueError("Overlapping or incomplete grid")
        cols = part.drop(columns=["cohort", "scheduled"]).select_dtypes("number")
        rows.append(
            dict(
                period=name,
                dates=len(part),
                positive=(part.gap > 0).mean(),
                median_gap=part.gap.median(),
                risk_positive=(part.risk > 0).mean(),
                **cols.mean().to_dict(),
            )
        )
    table = pd.DataFrame(rows).set_index("period")
    ci = {}
    for length in (4, 8):
        ix = blocks(year, length)
        ci[length] = {
            field: np.quantile(daily[field].to_numpy()[ix].mean(axis=1), [0.025, 0.975]).tolist()
            for field in ("gap", "risk", "low", "lift", "raw_gap", "style_gap")
        }
    all_dates = table.loc["all"]
    checks = dict(
        coverage=daily[["cover_low", "cover_rest", "cover_liquidity"]].min().min() >= 0.98,
        negative=all_dates.style_low < 0 and all_dates.low < 0,
        gap=all_dates.gap > 0,
        gap_interval=ci[4]["gap"][0] > 0,
        majority=all_dates.positive > 0.5,
        years=(table.loc[years, "gap"] > 0).sum() >= 2,
        grids=(table.loc[[f"grid{k}" for k in range(4)], "gap"] > 0).sum() >= 3,
        scheduled=table.loc["scheduled", "gap"] > 0,
        calm=table.loc["calm", "gap"] > 0,
        without_best=table.loc["without_best", "gap"] > 0,
        clipped=all_dates.clipped_gap > 0,
        liquid=all_dates.liquid_gap > 0,
        leave_year=table.loc[[f"omit{y}" for y in years], "gap"].min() > 0,
        raw_risk=all_dates.raw_risk > 0,
        risk=all_dates.risk > 0,
        risk_interval=ci[4]["risk"][0] > 0,
        risk_years=(table.loc[years, "risk"] > 0).sum() >= 2,
        risk_scheduled=table.loc["scheduled", "risk"] > 0,
        risk_calm=table.loc["calm", "risk"] > 0,
        risk_liquid=all_dates.liquid_risk > 0,
    )
    return table.reset_index(), dict(
        passed=all(checks.values()),
        checks={k: bool(v) for k, v in checks.items()},
        intervals=ci,
        excluded={k: daily.signal[~masks[k]].tolist() for k in ("calm", "without_best")},
    )
