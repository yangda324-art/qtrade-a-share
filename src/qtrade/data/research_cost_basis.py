"""Point-in-time listed A-share counts and daily turnover, without future backfills."""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta

import numpy as np

from qtrade.data.research_amihud_size import known_size


def listed_history(days: list[str], records: list[dict], cutoff: str) -> np.ndarray:
    """Refresh the as-of lookup only when a disclosed event can first be used."""
    if days != sorted(set(days)):
        raise ValueError("Unordered equity dates")
    changes = sorted(
        {
            max(e["effective"], (date.fromisoformat(e["notice"]) + timedelta(days=1)).isoformat())
            for e in records
        }
    )
    out = np.full(len(days), np.nan)
    count = np.nan
    j = 0
    for i, d in enumerate(days):
        if d > cutoff:
            break
        if j < len(changes) and changes[j] <= d:
            while j < len(changes) and changes[j] <= d:
                j += 1
            point = known_size(records, d, 1.0)
            count = point["listed"] if point["status"] == "ok" else np.nan
        out[i] = count
    return out


def daily_panel(
    tape: dict, days: list[str], caps: dict, equity: dict, cutoffs: dict
) -> tuple[dict, dict]:
    """Invalid rows remain unavailable. Signal windows must validate them separately."""
    if days[-1] != "2024-12-31" or sorted(tape) != days or max(caps) != "2024-12-02":
        raise ValueError("Unexpected date boundaries")
    panel = {}
    details = {}
    for code in sorted(cutoffs):
        end = cutoffs[code]
        listed = listed_history(days, equity.get(code, []), end)
        h = np.full(len(days), np.nan)
        price = np.full(len(days), np.nan)
        counts = Counter()
        for i, d in enumerate(days):
            row = tape[d].get(code)
            if not row:
                counts["no_bar"] += 1
                continue
            if row["observed_activity_blocked"] or row["vendor_trade_status"] != "1":
                counts["inactive"] += 1
                continue
            if code not in equity:
                counts["no_file"] += 1
                continue
            if d > end:
                counts["after_cutoff"] += 1
                continue
            if not np.isfinite(listed[i]):
                counts["unknown_shares"] += 1
                continue
            if row["session_date"] != d or row["vendor_code"] != code or row["adjustflag"] != "3":
                raise ValueError(f"Bar key or adjustment mismatch: {code} {d}")
            turnover = row["volume"] / listed[i]
            if not 0 < turnover <= 1:
                counts["bad_turnover"] += 1
                continue
            vwap = row["amount"] / row["volume"]
            if vwap <= 0 or not row["low"] - 0.011 <= vwap <= row["high"] + 0.011:
                counts["bad_price"] += 1
                continue
            price[i], h[i] = vwap, turnover
            counts["ok"] += 1
            if i and np.isfinite(listed[i - 1]) and listed[i] != listed[i - 1]:
                counts["changes"] += 1
        panel[code] = (listed, h, price)
        details[code] = dict(cutoff=end, counts=dict(counts))
    matched = 0
    for d, section in caps.items():
        i = days.index(d)
        for c, cap in section.items():
            if cap["listed"] != panel[c][0][i] or cap["status"] != "ok":
                raise ValueError(f"Share snapshot mismatch: {c} {d}")
            matched += 1
    totals = sum((Counter(v["counts"]) for v in details.values()), Counter())
    rates = np.concatenate([a[1] for a in panel.values()])
    return panel, dict(
        symbols=len(cutoffs),
        equity_files=len(equity),
        missing_files=sorted(set(cutoffs) - set(equity)),
        eligible_names=len(set().union(*caps.values())),
        signal_matches=matched,
        totals=dict(totals),
        turnover_quantiles=np.nanquantile(rates, [0, 0.5, 0.95, 1]).tolist(),
        details=details,
    )
