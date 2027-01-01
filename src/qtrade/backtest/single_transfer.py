"""Phase 17: annual stability and predeclared gates for four directional scores."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.strategies import research_fixed_models as fm

PERIODS = {"2024": 44, "2025": 44, "2026": 32}


def validate_calendar(dates: pd.DataFrame) -> None:
    year = dates.signal.str[:4]
    if (
        not dates.signal.is_unique
        or not dates.signal.is_monotonic_increasing
        or year.tolist() != [k for k, n in PERIODS.items() for _ in range(n)]
        or not (
            (dates.signal < dates.entry) & (dates.entry < dates.exit) & (dates.exit.str[:4] == year)
        ).all()
        or dates.exit.max() > "2026-09-24"
        or set(dates.cohort) != {0, 1, 2, 3}
    ):
        raise ValueError("Signal clock or horizon changed")
    for y, sub in dates.groupby(year):
        if (
            not np.array_equal(sub.scheduled, np.arange(PERIODS[y]) % 4 == 0)
            or not (np.diff(sub.cohort) % 4 == 1).all()
        ):
            raise ValueError("Wrong rotation grid")
    for sub in [dates[dates.scheduled], *(g for _, g in dates.groupby("cohort"))]:
        if len(sub) != 30 or (sub.entry.to_numpy()[1:] < sub.exit.to_numpy()[:-1]).any():
            raise ValueError("Overlapping evaluation cohort")


def measure(score: np.ndarray, head: np.ndarray, gross: np.ndarray) -> dict:
    if (
        len(head) != 20
        or len(set(head)) != 20
        or score.shape != gross.shape
        or np.isinf(gross).any()
    ):
        raise ValueError("Membership or outcome mismatch")
    known = np.isfinite(gross)
    avg = float(np.nanmean(gross))
    top, cover = fm.headroom(fm.bucket(score, 0, 0.05), gross)
    q = [fm.headroom(fm.bucket(score, i / 5, (i + 1) / 5), gross)[0] for i in range(5)]
    return dict(
        n=len(score),
        known=int(known.sum()),
        coverage=known.mean(),
        market=avg,
        ic=fm.rank_ic(score, gross)[0],
        top5=top - avg,
        cover5=cover,
        top20=np.nanmean(gross[head]) - avg if known[head].any() else np.nan,
        observed=int(known[head].sum()),
        spread=q[0] - q[-1],
        **{f"g{i}": r for i, r in enumerate(q, 1)},
    )


def lower_bound(frame: pd.DataFrame, block: int) -> float:
    """Resample within each year only; combine with fixed date weights."""
    rng = np.random.default_rng(1701)
    total = np.zeros(10000)
    for _, part in frame.groupby(frame.signal.str[:4]):
        values = part.ic.to_numpy()
        n = len(values)
        first = rng.integers(n, size=(len(total), (n + block - 1) // block))
        indices = ((first[:, :, None] + np.arange(block)) % n).reshape(len(total), -1)[:, :n]
        total += values[indices].sum(axis=1)
    return float(np.quantile(total / len(frame), 0.05 / 4))


def summarize(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    validate_calendar(frame)
    year = frame.signal.str[:4]
    rotations = frame[frame.scheduled]
    cols = ["ic", "top5", "market", "spread", "g1", "g2", "g3", "g4", "g5"]
    if not np.isfinite(frame[cols]).all().all():
        raise ValueError("Non-finite summary input")
    groups = {
        "all": frame,
        **dict(iter(frame.groupby(year))),
        "later": frame[year != "2024"],
        "scheduled": rotations,
    }
    groups.update({f"grid{k}": s for k, s in frame.groupby("cohort")})
    rows = []
    for name, part in groups.items():
        trades = part[part.scheduled]
        sd = part.ic.std()
        rows.append(
            dict(
                period=name,
                signals=len(part),
                **part[cols].mean().to_dict(),
                icir=part.ic.mean() / sd if sd > 0 else np.nan,
                positive=(part.ic > 0).mean(),
                min_coverage=part.coverage.min(),
                min_cover5=part.cover5.min(),
                rotations=len(trades),
                top20=trades.top20.mean(),
                min_observed=trades.observed.min(),
            )
        )
    summary = pd.DataFrame(rows).set_index("period")
    full = summary.loc["all"]
    annual = summary.loc[list(PERIODS)]
    bounds = {str(k): lower_bound(frame, k) for k in (4, 8)}
    checks = dict(
        coverage=full.min_coverage >= 0.98
        and full.min_cover5 >= 0.98 - 1e-12
        and full.min_observed >= 18,
        rank_ic=full.ic >= 0.020,
        hit=full.positive > 0.5,
        annual_ic=(annual.ic > 0).sum() >= 2,
        later=summary.loc["later", "ic"] > 0,
        grids=(summary.loc[[f"grid{i}" for i in range(4)], "ic"] > 0).sum() >= 3,
        lower=bounds["4"] > 0,
        spread=full.spread > 0,
        top5=full.top5 > 0 and (annual.top5 > 0).sum() >= 2,
        top20=full.top20 > 0 and (annual.top20 > 0).sum() >= 2,
    )
    return summary.reset_index(), dict(
        passed=all(checks.values()), checks={k: bool(v) for k, v in checks.items()}, lower=bounds
    )
