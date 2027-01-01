"""Read-only comparison of four pairs of already archived historical accounts."""

from __future__ import annotations

import csv
import gzip
import json
import math
import statistics
from pathlib import Path

from scripts.prepare_elastic_history import ARCHIVES, OUT, days, old, schedule
from scripts.study_elastic_transfer import verify_reference


def daily(marks: list[dict], trading: list[str], summary: dict | None) -> tuple[list[dict], dict]:
    partial = summary is None
    if (
        [r["date"] for r in marks] != (trading[:159] if partial else trading)
        or len(trading) != 242
        or marks[0]["net_assets"] != 3500000
        or (not partial and (marks[-1]["receivables"] or marks[-1]["market_value"]))
        or (partial and marks[-1]["date"] != "2024-08-27")
    ):
        raise ValueError("Annual boundaries")
    rows = []
    peak = last = 3500000
    peak_day = trading[0]
    for mark in marks:
        day, nav = mark["date"], mark["net_assets"]
        if nav >= peak:
            peak, peak_day = nav, day
        rows.append(
            dict(
                date=day,
                net_assets=nav,
                cumulative=nav / 3500000 - 1,
                change=nav / last - 1,
                drawdown=nav / peak - 1,
                peak_day=peak_day,
                exposure=mark["market_value"] / nav,
            )
        )
        last = nav
    bottom = min(rows, key=lambda x: x["drawdown"])
    highs = {r["date"]: r["net_assets"] for r in rows}
    recovered = next(
        (
            r["date"]
            for r in rows
            if r["date"] > bottom["date"] and r["net_assets"] >= highs[bottom["peak_day"]]
        ),
        None,
    )
    ret = [x["change"] for x in rows]
    vol = statistics.stdev(ret)
    check = dict(
        net=last - 3500000,
        drawdown=-bottom["drawdown"],
        annual_vol=vol * math.sqrt(252),
        exposure=statistics.mean(r["exposure"] for r in rows),
        sharpe=statistics.mean(ret) * math.sqrt(252) / vol,
    )
    check["return"] = rows[-1]["cumulative"]
    if partial:
        return rows, check | dict(
            peak=bottom["peak_day"], trough=bottom["date"], recovered=recovered
        )
    if any(not math.isclose(summary[k], v, abs_tol=1e-8, rel_tol=1e-10) for k, v in check.items()):
        raise ValueError("Yearly metrics do not match daily ledger")
    return rows, dict(peak=bottom["peak_day"], trough=bottom["date"], recovered=recovered)


def side(year: str, pool: str) -> tuple[list[dict], list[dict]]:
    if pool not in ("original", "new"):
        raise ValueError("Unknown pool")
    original = pool == "original"
    p = old.OUT.parent / ARCHIVES[year] if original else OUT / "accounts" / year
    inputs = p if original else OUT / year
    with (inputs / "periods.csv").open(encoding="utf-8-sig") as f:
        sample = list(csv.DictReader(f))
    interrupted = not original and year == "2024"
    summary = json.loads(
        (p / ("original_status.json" if interrupted else "summary.json")).read_bytes()
    )
    clock = days()
    dates = schedule(year, clock)
    trading = [d for d in clock if d[:4] == year]
    result, paths = [], []
    for m in ("elastic", "ols"):
        digest = summary["sha256"][m]
        ledger = json.loads(gzip.decompress(old.checked(p / f"{m}.json.gz", digest)))["ledger"]
        partial = interrupted and m == "elastic"
        if partial and summary["failure"] != {"invalid": "unknown_position:2024-08-28:sh.600297"}:
            raise ValueError("Unexpected suspension")
        stats = None if partial else summary["annual"][m]
        block = [r for r in sample if r.get("scope", "all") == "all" and r["model"] == m]
        if [r["day"] for r in block] != dates[:-1:2] or list(ledger["schedule"]) != dates:
            raise ValueError("Comparison clock")
        rows, limits = daily(ledger["marks"], trading, stats)
        label = dict(
            year=year,
            pool=pool,
            model=m,
            coverage="interrupted" if partial else "full",
            through=rows[-1]["date"],
        )
        paths.extend(label | row for row in rows)
        cols = (
            "return",
            "net",
            "drawdown",
            "sharpe",
            "sortino",
            "annual_vol",
            "exposure",
            "turnover",
            "win_rate",
            "fills",
            "cycles",
            "total_cost",
            "reserve",
        )
        forecasts = {
            k: statistics.mean(float(r[k]) for r in block) for k in ["ic", "partial", "top20"]
        }
        result.append(
            label
            | {k: stats[k] if stats else None for k in cols}
            | limits
            | forecasts
            | dict(
                top_wins=sum(float(r["top20"]) > 0 for r in block),
                periods=len(block),
                observations=sum(int(r["n"]) for r in block),
            )
        )
    return result, paths


def save(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    verify_reference()
    totals, curves = [], []
    for year in ARCHIVES:
        for pool in ["original", "new"]:
            a, d = side(year, pool)
            totals += a
            curves += d
    if len(totals) != 8 or len(curves) != 7 * 242 + 159:
        raise ValueError("Incomplete comparison")
    save(OUT / "comparison.csv", totals)
    save(OUT / "daily.csv", curves)


if __name__ == "__main__":
    main()
