"""Portfolio targets based on the same point-in-time eligible securities."""

from __future__ import annotations

from decimal import Decimal

from qtrade.data.research_amihud_size import known_size

ARMS = ("small_total", "small_float", "amihud", "baseline")


def targets(
    day: str, illiquidity: dict[str, float], rows: dict, equity: dict
) -> dict[str, list[str]]:
    names = sorted(illiquidity)
    if len(names) < 30:
        raise ValueError("Insufficient eligible securities")
    caps = {}
    for c in names:
        snapshot = known_size(equity[c], day, rows[c]["close"])
        if snapshot["status"] != "ok":
            raise ValueError(f"Unknown historical size: {day} {c}")
        caps[c] = snapshot
    return {
        "small_total": sorted(names, key=lambda c: Decimal(caps[c]["total"]))[:10],
        "small_float": sorted(names, key=lambda c: Decimal(caps[c]["float"]))[:10],
        "amihud": sorted(names, key=lambda c: -illiquidity[c])[:10],
        "baseline": names,
    }
