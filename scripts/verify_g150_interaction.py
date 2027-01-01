"""Verify sealed Phase 24 artifacts without re-training or launching a replay."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts import report_g150_interaction as report
from scripts.report_g150_interaction import DEST, checked, ev, run

AUDIT = "ef51897d1207a70184d41ad9d645ec7b0a0050ac56838b15b9cc32be91d43878"


def check_paths(annual: pd.DataFrame, daily: pd.DataFrame) -> None:
    keys = ["year", "model"]
    groups = daily.groupby(keys)
    table = annual.set_index(keys)
    if not table.index.is_unique or set(groups.groups) != set(table.index):
        raise ValueError("Missing or duplicate annual account")
    for key, part in groups:
        if not (part.date.is_monotonic_increasing and part.date.is_unique):
            raise ValueError("Duplicate or unsorted daily path")
        stats = table.loc[key]
        nav, initial = part.nav, 3_500_000
        ret = nav / nav.shift().fillna(initial) - 1
        draw = nav / nav.cummax().clip(lower=initial) - 1
        np.testing.assert_allclose(part.drawdown, draw, atol=1e-9)
        np.testing.assert_allclose(part.cumulative, nav / initial - 1, atol=1e-9)
        np.testing.assert_allclose(
            [stats["return"], stats.drawdown, stats.exposure, stats.sharpe, stats.annual_vol],
            [
                nav.iloc[-1] / initial - 1,
                -draw.min(),
                part.exposure.mean(),
                ret.mean() / ret.std() * np.sqrt(252),
                ret.std() * np.sqrt(252),
            ],
            atol=1e-9,
        )


def timing_diagnostic(signals: pd.DataFrame) -> pd.DataFrame:
    """Compare the same top-20 gross metric across offsets, without trading."""
    rows = signals.sort_values(["factor", "signal"]).copy()
    if rows.duplicated(["factor", "signal"]).any() or rows.top20.isna().any():
        raise ValueError("Missing or duplicate forecast")
    rows["offset"] = rows.groupby(["factor", rows.signal.str[:4]]).cumcount() % 4 * 5
    if not rows.scheduled.eq(rows.offset == 0).all():
        raise ValueError("Anchor does not match the frozen calendar")
    groups = rows.groupby(["factor", "offset"])
    if not groups.size().eq(30).all() or groups["observed"].min().min() <= 0:
        raise ValueError("Unbalanced forecast sets")
    return groups["top20"].mean().unstack()


def verify() -> None:
    run.r.old.limits()
    plans, _, _, sources = run.inputs()
    for d, item in ev.inputs()["signals"].items():
        checked(ev.SIGNALS / (d + ".npz"), item["sha"])
    checked(run.PLAN.with_name("notice.csv"), run.NOTICE)
    meta = json.loads(checked(DEST / "audit.json", AUDIT).read_text())
    for batch, expected, cells in [
        ("first", report.FIRST, run.READY),
        ("second", report.SECOND, run.WAITING),
    ]:
        if meta[batch] != expected:
            raise ValueError("Changed batch")
        report.load_batch(batch, expected, cells, sources, plans)
    annual, daily = [
        pd.read_csv(
            checked(DEST / name, meta["files"][name]),
            dtype={"year": str},
            float_precision="round_trip",
        )
        for name in ("annual.csv", "daily.csv")
    ]
    if set(zip(annual.year, annual.model, strict=True)) != {
        (year, arm) for year, arms in plans.items() for arm in arms
    }:
        raise ValueError("Incomplete comparison")
    check_paths(annual, daily)
    pred = json.loads(checked(ev.PRED / "audit.json", run.PREDICTION).read_text())
    if report.verdict(annual, pred["comparisons"]["main"]["stable"]) != meta["decision"]:
        raise ValueError("Decision mismatch")
    print(f"Verified {len(annual)} accounts and {len(daily)} daily marks.")
    signals = pd.read_csv(checked(ev.PRED / "daily.csv", pred["files"]["daily.csv"]))
    print("Diagnostic: top-20 gross excess by signal offset (trading days)")
    print(timing_diagnostic(signals).map("{:+.3%}".format))


if __name__ == "__main__":
    verify()
