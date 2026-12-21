"""Out-of-universe validation. No new trading or ranking parameters."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal

import numpy as np

from qtrade.backtest.size_review import NAMES
from qtrade.backtest.swing_study import verify
from qtrade.data.research_amihud_size import known_size
from qtrade.strategies.research_size_portfolios import targets
from qtrade.strategies.research_swing import HISTORY, scores


def expanded_plans(
    calendar: list[str],
    dates: list[str],
    tape: dict,
    market: list,
    events: list,
    endings: dict,
    equity: dict,
    original: dict,
    extra: dict,
) -> tuple[dict, dict]:
    """Check the old slice before ranking the full and disjoint populations."""
    first = set(original["symbols"])
    if len(first) != 100 or len(extra) != 100 or first.intersection(extra):
        raise ValueError("Expected two disjoint cohorts of 100")
    names = sorted(first.union(extra))
    active = verify(events, calendar)
    schedules = {p: {k: {} for k in NAMES} for p in ("combined", "new")}
    snapshots = {}
    for d in dates[:-1]:
        index = calendar.index(d)
        window = slice(index - HISTORY, index + 1)
        frame = scores(
            [tape[x] for x in calendar[window]], names, active, np.array(market[window]), endings
        )
        qualified = frame["illiquidity"].to_dict()
        old = {c: v for c, v in qualified.items() if c in first}
        new = {c: v for c, v in qualified.items() if c in extra}
        if sorted(old) != original["eligible"][d] or sorted(new) != sorted(
            c for c in extra if d in extra[c]
        ):
            raise ValueError(f"Eligible pool drift on {d}")
        prior = targets(d, old, tape[d], equity)
        if any(prior[k] != original[k][d] for k in NAMES):
            raise ValueError(f"Original targets changed on {d}")
        for pool, part in [("combined", qualified), ("new", new)]:
            selection = targets(d, part, tape[d], equity)
            for k in NAMES:
                schedules[pool][k][d] = selection[k]
        snapshots[d] = {c: known_size(equity[c], d, tape[d][c]["close"]) for c in qualified}
    for pool in schedules.values():
        for k in NAMES:
            pool[k][dates[-1]] = []
    return schedules, snapshots


def contribution(ledger: dict, tape: dict, stats: dict, extra: set[str]) -> dict:
    """Close-of-day holding attribution, separate from target slot counts."""
    if "invalid" in stats:
        return {}
    by_code = stats["audit"]["concentration"]["by_symbol"]
    selected = [c for row in ledger["schedule"].values() for c in row]
    changes = defaultdict(Counter)
    for e in ledger["journal"]:
        if e["kind"] == "fill":
            changes[e["date"]][e["code"]] += e["quantity"] * (1 if e["side"] == "buy" else -1)
        if e["kind"] == "ex_entitlement":
            changes[e["date"]][e["code"]] += e["whole_shares"]
    held = Counter()
    mv = total = 0
    for m in ledger["marks"]:
        d = m["date"]
        held.update(changes[d])
        mv += sum(q * tape[d][c]["close"] for c, q in held.items() if q and c in extra)
        total += m["market_value"]
    if any(held.values()) or mv > total + 0.01:
        raise ValueError("Unreconciled inventory")
    return dict(
        selected=len(selected),
        new_slots=sum(c in extra for c in selected),
        held=len(by_code),
        new_held=len(extra.intersection(by_code)),
        new_holding_share=mv / total if total else None,
        new_net=round(sum(v for c, v in by_code.items() if c in extra), 2),
    )


def verdict(results: dict, reference: dict) -> dict:
    detail = {}
    for stage in ("dev", "review"):
        old = reference[stage]
        combo = results[stage]["combined"]
        extra = results[stage]["new"]
        if "invalid" in combo or "invalid" in extra or old <= 0:
            detail[stage] = dict(valid=False, passed=False)
            continue
        r = Decimal(str(combo["annualized"]))
        base = Decimal(str(old))
        detail[stage] = dict(
            valid=True,
            original=old,
            retained=float(r / base),
            delta_pp=float((r - base) * 100),
            passed=r >= base * Decimal(".75") and extra["net"] > 0,
        )
    return dict(periods=detail, passed=all(s["passed"] for s in detail.values()))
