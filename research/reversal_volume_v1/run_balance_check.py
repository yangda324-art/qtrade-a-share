"""Perform the explicitly post hoc, same-period narrower price-loss comparison."""
from __future__ import annotations

import argparse
from datetime import date
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from run_study import build_panel, sha


def pair_stocks(group: pd.DataFrame, caliper: float) -> list[tuple]:
    """Pairs depend only on measured signal-date features, never future outcomes."""
    rank = group["relative_volume"].rank(pct=True, method="average")
    columns = ["code", "past_return", "target_return"]
    low = group.loc[rank.le(1 / 3), columns].itertuples(index=False, name=None)
    high = group.loc[rank.gt(2 / 3), columns].itertuples(index=False, name=None)
    candidates = [(abs(a[1] - b[1]), a, b) for a, b in product(low, high)
                  if abs(a[1] - b[1]) <= caliper]
    candidates.sort(key=lambda match: (match[0], match[1][0], match[2][0]))
    paired, used_low, used_high = [], set(), set()
    for gap, a, b in candidates:
        if a[0] not in used_low and b[0] not in used_high:
            paired.append((gap, a[1] - b[1], a[2] - b[2]))
            used_low.add(a[0])
            used_high.add(b[0])
    return paired


def narrower_matches(period: pd.DataFrame, end: str, caliper: float) -> pd.DataFrame:
    from qtrade.backtest.factors import _daily_buckets

    eligible = period[
        period["past_return"].lt(0) & period["relative_volume"].notna()
        & period["label_date"].le(pd.Timestamp(end))
    ]
    bands = _daily_buckets(eligible.assign(factor=-eligible["past_return"]), groups=3)
    rows = []
    for day, daily in bands.groupby("date"):
        results = [pair_stocks(group, caliper) for _, group in daily.groupby("bucket")]
        if len(results) == 3 and all(results) and all(np.isfinite(pair[2]) for group in results for pair in group):
            average = np.mean([np.mean(group, axis=0) for group in results], axis=0)
            rows.append((day, *average, sum(len(group) for group in results)))
    frame = pd.DataFrame(rows, columns=["date", "absolute_gap", "signed_gap", "spread", "pairs"])
    return frame.assign(date=pd.to_datetime(frame["date"]))


def summarize(frame: pd.DataFrame) -> dict:
    means = {k: float(frame[k].mean()) if len(frame) else None
             for k in ("absolute_gap", "signed_gap", "spread", "pairs")}
    return {"days": len(frame), **means}


def main() -> None:
    from qtrade.data.research_dataset import load_reviewed_cohort
    from qtrade.data.research_snapshot import research_sessions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    base = Path(__file__).with_name("protocol.json")
    plan_path = Path(__file__).with_name("balance_protocol.json")
    caliper = json.loads(plan_path.read_bytes())["caliper"]
    if caliper != 0.0025:
        raise ValueError("recorded protocol fixes a single 25-bp threshold")
    calendar = args.study / "exchange_calendar.json"
    locked = args.study / "accounting_run_v2/summary.json"
    sessions = research_sessions(json.loads(calendar.read_bytes()), start=date(2020, 1, 1), end=date(2024, 12, 31))
    frames, events, _, audit = load_reviewed_cohort(args.study)
    if len(frames) != 100 or audit["input_sha256"] != json.loads(locked.read_bytes())["input_sha256"]:
        raise ValueError("archive differs from the reviewed accounting baseline")
    panel = build_panel(frames, events, sessions)
    periods, matched = {}, []
    for name, (start, end) in json.loads(base.read_bytes())["periods"].items():
        daily = narrower_matches(panel[panel["date"].between(start, end)], end, caliper)
        quarterly = {str(q): summarize(part) for q, part in daily.groupby(daily["date"].dt.to_period("Q"))}
        periods[name] = {**summarize(daily), "quarterly": quarterly}
        matched.append(daily.assign(period=name))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "summary.json").open("x", encoding="utf-8") as out:
        json.dump({
            "kind": "post_hoc_balance_check", "reserved_test_evaluated": False,
            "protocol_sha256": sha(plan_path), "runner_sha256": sha(Path(__file__)),
            "base_protocol_sha256": sha(base), "base_runner_sha256": sha(Path(__file__).with_name("run_study.py")),
            "input_sha256": audit["input_sha256"], "calendar_sha256": sha(calendar),
            "caliper": caliper, "periods": periods,
        }, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    pd.concat(matched).to_csv(args.output / "daily_metrics.csv", index=False, mode="x")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="qtrade-volume-balance-") as temporary:
        tmp = Path(temporary)
        (tmp / "config").mkdir()
        os.environ.update(
            QTRADE_CONFIG_DIR=str(tmp / "config"),
            QTRADE_PATHS__DATA_DIR=str(tmp / "data"),
            QTRADE_PATHS__CACHE_DIR=str(tmp / "cache"),
            QTRADE_PATHS__LOG_DIR=str(tmp / "logs"),
            QTRADE_PATHS__DB_PATH=str(tmp / "data/qtrade.sqlite"),
        )
        main()
