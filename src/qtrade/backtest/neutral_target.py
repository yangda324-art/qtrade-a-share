"""Paired single-date stock-selection measurements, not account returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qtrade.backtest.ashare_timing import blocks
from qtrade.backtest.development_screen import scores
from qtrade.strategies import research_fixed_models as fm


def measure(
    score: np.ndarray, top: np.ndarray, z: np.ndarray, gross: np.ndarray, e: np.ndarray
) -> dict:
    if len(top) != 20 or not np.array_equal(np.isfinite(e), np.isfinite(gross)):
        raise ValueError("Invalid head or label support")
    ranks = pd.Series(score).rank().to_numpy()[:, None]
    raw, partial, _ = scores(ranks, z, gross)
    groups = [fm.headroom(fm.bucket(score, i / 5, (i + 1) / 5), e)[0] for i in range(5)]
    five, cover = fm.headroom(fm.bucket(score, 0, 0.05), e)
    valid = int(np.isfinite(e[top]).sum())
    return dict(
        ic=float(fm.rank_ic(score, e)[0]),
        partial=float(partial[0]),
        raw=float(raw[0]),
        top5=five,
        cover5=cover,
        top20=float(np.nanmean(e[top])) if valid else np.nan,
        observed=valid,
        coverage=float(np.isfinite(e).mean()),
        spread=groups[0] - groups[-1],
        **{f"g{i}": g for i, g in enumerate(groups, 1)},
    )


def assess(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    old, new = [frame[frame.version == k].set_index("signal").sort_index() for k in ("old", "new")]
    year = new.index.str[:4].to_numpy()
    if (
        not new.index.equals(old.index)
        or not new.index.is_unique
        or not new[["scheduled", "cohort", "exit"]].equals(old[["scheduled", "cohort", "exit"]])
        or not np.array_equal(year, np.repeat(["2024", "2025", "2026"], [44, 44, 32]))
    ):
        raise ValueError("Inconsistent paired calendar")
    scheduled = new.scheduled.to_numpy(bool)
    masks = {
        "all": np.ones(len(year), bool),
        "2024": year == "2024",
        "2025": year == "2025",
        "2026": year == "2026",
        "replication": year != "2024",
        "scheduled": scheduled,
    }
    masks.update({f"grid{k}": new.cohort.to_numpy() == k for k in range(4)})
    rows = []
    for period, mask in masks.items():
        if period.startswith("grid") or period == "scheduled":
            part = new[mask]
            if len(part) != 30 or (part.entry.to_numpy()[1:] < part.exit.to_numpy()[:-1]).any():
                raise ValueError("Overlapping or incomplete 20-session grid")
        for v, table in (("old", old), ("new", new)):
            part = table[mask]
            traded = part[part.scheduled]
            fields = ["ic", "raw", "partial", "top5", "spread", "g1", "g2", "g3", "g4", "g5"]
            if not np.isfinite(part[fields].to_numpy()).all():
                raise ValueError("Undefined sorting statistics")
            rows.append(
                dict(
                    period=period,
                    version=v,
                    n=len(part),
                    positive=(part.ic > 0).mean(),
                    **part[fields].mean().to_dict(),
                    trades=len(traded),
                    top20=traded.top20.mean(),
                    minimum=traded.observed.min(),
                    overlap=traded.overlap.mean(),
                )
            )
    ci = {}
    delta = (new.ic - old.ic).to_numpy()
    for k in (4, 8):
        ix = blocks(year, k)
        ci[k] = {
            name: np.quantile(v[ix].mean(axis=1), [0.025, 0.975]).tolist()
            for name, v in (("new", new.ic.to_numpy()), ("paired_difference", delta))
        }
    trade = new[scheduled]
    checks = dict(
        coverage=min(new.coverage.min(), old.coverage.min()) >= 0.98
        and min(trade.observed.min(), old[scheduled].observed.min()) >= 18,
        ic=new.ic.mean() >= 0.02,
        positive=(new.ic > 0).mean() > 0.5,
        interval=ci[4]["new"][0] > 0,
        validation=new[year == "2024"].ic.mean() > 0,
        replication=new[year != "2024"].ic.mean() > 0,
        partial=new.partial.mean() > 0,
        increment=delta.mean() > 0,
        top5=new.top5.mean() > 0 and new.top5.mean() >= old.top5.mean(),
        spread=new.spread.mean() > 0,
        top20=trade.top20.mean() > 0 and trade.top20.mean() > old[scheduled].top20.mean(),
        years=(trade.top20.groupby(trade.index.str[:4]).mean() > 0).sum() >= 2,
    )
    return pd.DataFrame(rows), dict(
        passed=all(checks.values()),
        checks={k: bool(v) for k, v in checks.items()},
        intervals=ci,
        delta_ic=float(delta.mean()),
        delta_top20=float(trade.top20.mean() - old[scheduled].top20.mean()),
    )
