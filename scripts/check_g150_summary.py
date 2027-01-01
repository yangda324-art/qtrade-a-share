"""Recompute reported validation metrics from public aggregates, without a market feed."""

import csv
from math import fsum, sqrt
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "docs" / "g150"
METHODS = ("g150", "equal", "inverse", "gmv", "msr")


def read(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def ratio(rows: list[dict[str, str]], count: str, field: str) -> tuple[int, float, float]:
    """Pool moments across periods before dividing by the sample standard deviation."""
    n = sum(int(r[count]) for r in rows)
    total = fsum(float(r[f"sum_{field}"]) for r in rows)
    squares = fsum(float(r[f"sum_{field}_squared"]) for r in rows)
    if n < 2 or not squares > total**2 / n:
        raise ValueError(f"Missing or degenerate {field} sample")
    mean = total / n
    return n, mean, mean / sqrt((squares - total**2 / n) / (n - 1))


def main() -> None:
    ic = read("ic.csv")
    n, mean, icir = ratio(ic, "signals", "ic")
    positive = sum(int(row["positive"]) for row in ic)
    if [row["year"] for row in ic] != ["2024", "2025", "2026"] or n != 120:
        raise ValueError("Incomplete IC history")
    print(f"Rank IC {mean:.4f} | ICIR {icir:.4f} | positive {positive}/{n} ({positive/n:.2%})")

    accounts = read("monthly.csv")
    months = [f"{2024 + i // 12}-{i % 12 + 1:02d}" for i in range(33)]
    if {r["strategy"] for r in accounts} != set(METHODS):
        raise ValueError("Unexpected strategy set")
    print("Strategy       CAGR   Max drawdown   Sharpe")
    for method in METHODS:
        rows = [row for row in accounts if row["strategy"] == method]
        if [r["month_end"][:7] for r in rows] != months or rows[-1]["month_end"] != "2026-09-24":
            raise ValueError(f"Missing or out-of-order month: {method}")
        days = sum(int(r["days"]) for r in rows)
        pairs, _, daily_ratio = ratio(rows, "pairs", "excess")
        if days != 663 or pairs != days - 1:
            raise ValueError(f"Unexpected return coverage: {method}")
        cagr = float(rows[-1]["end_nav"]) ** (252 / days) - 1
        # Each monthly maximum uses the running peak since inception, not a monthly reset.
        drawdown = max(float(r["max_drawdown"]) for r in rows)
        print(f"{method:<10} {cagr:8.2%} {drawdown:13.2%} {daily_ratio * sqrt(252):8.3f}")


if __name__ == "__main__":
    main()
