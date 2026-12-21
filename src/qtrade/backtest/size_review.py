"""One-year wrapper for the frozen Phase 7 portfolios and acceptance gates."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from qtrade.backtest.size_portfolios import signal_days
from qtrade.backtest.size_robustness import audit as audit_original
from qtrade.backtest.size_stagger import audit, checks
from qtrade.backtest.swing_runoff import reserve_exit
from qtrade.backtest.swing_study import START, verify
from qtrade.data.research_amihud_size import known_size
from qtrade.strategies.research_size_portfolios import targets
from qtrade.strategies.research_swing import HISTORY, scores

NAMES = ("small_total", "small_float")
POOL_HASH = "750cb7f49f967c0baf0900fc2282b4a245dab76c09614efe5fc1c10e1a30d049"


def make_plans(
    tape: dict,
    calendar: list[str],
    events: list[dict],
    endings: dict,
    market: list,
    symbols: list[str],
    equity: dict,
) -> tuple[dict, dict]:
    days = [d for d in calendar if d.startswith("2024-")]
    if (
        len(days) != 242
        or calendar[-1] != "2024-12-31"
        or days[0] != "2024-01-02"
        or [r["date"] for r in market] != calendar
    ):
        raise ValueError("Review calendar mismatch")
    dates, final = signal_days(days)
    plan = reserve_exit(days, {d: ["placeholder"] for d in dates} | {final: []})
    active = verify(events, calendar)
    index = np.asarray([r["close"] for r in market], dtype=float)
    pool, schedules, snapshots = {}, {k: {} for k in NAMES}, {}
    for day in sorted(plan)[:-1]:
        i = calendar.index(day)
        frame = scores(
            [tape[d] for d in calendar[i - HISTORY : i + 1]],
            symbols,
            active,
            index[i - HISTORY : i + 1],
            endings,
        )
        pool[day] = sorted(frame.index)
        selection = targets(day, frame["illiquidity"].to_dict(), tape[day], equity)
        snapshots[day] = {c: known_size(equity[c], day, tape[day][c]["close"]) for c in pool[day]}
        for k in NAMES:
            schedules[k][day] = selection[k]
    if hashlib.sha256(json.dumps(pool, sort_keys=True).encode()).hexdigest() != POOL_HASH:
        raise ValueError("Signal universe changed since preflight")
    for k in NAMES:
        schedules[k][max(plan)] = []
    return schedules, snapshots


def reconcile(
    stats: dict, ledger: dict, days: list[str], tape: dict, ex: set, staggered: bool
) -> dict:
    if "invalid" in stats:
        return stats
    marks = ledger["marks"]
    final = marks[-1]
    if (
        [r["date"] for r in marks] != days
        or final["market_value"]
        or final["receivables"]
        or any(
            a["side"] != "sell"
            for a in ledger["attempts"]
            if a["date"] > ledger["runoff"]["exit_signal"]
        )
    ):
        raise ValueError("Incomplete or unsettled review")
    result = stats | dict(
        annualized=final["net_assets"] / float(START) - 1,
        ending_assets=final["net_assets"],
        total_cost=round(sum(stats["costs"].values()), 2),
        last_fill=max((a["date"] for a in ledger["attempts"] if a["quantity"]), default=None),
    )
    if staggered:
        diag = audit(ledger, result, tape, ex)
    else:
        diag = {"concentration": audit_original(ledger, result, tape, ex, 1)["concentration"]}
    return result | {"audit": diag}


def evaluate(base: dict, new: dict) -> dict:
    if "invalid" in base or "invalid" in new:
        return {"passed": False, "invalid": "unsettled or incomplete account"}
    old_top = base["audit"]["concentration"]["top"]["3"]
    new_top = new["audit"]["concentration"]["top"]["3"]
    # Phase 7 assumes a profitable baseline. Undefined annual ratios must fail closed.
    defined = old_top["net_share"] is not None and new_top["net_share"] is not None
    sharpe = base["sharpe"] is not None and new["sharpe"] is not None
    gates = checks(
        base,
        new if sharpe else new | {"sharpe": None},
        old_top,
        new_top if defined else new_top | {"net_share": None},
    )
    return dict(
        checks=gates,
        passed=all(gates.values()),
        undefined=[k for k, ok in (("concentration", defined), ("sharpe", sharpe)) if not ok],
    )
