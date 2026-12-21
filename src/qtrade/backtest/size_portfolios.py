"""One continuous historical calendar, with yearly reporting but no annual resets."""

from __future__ import annotations

from decimal import Decimal

import numpy as np

from qtrade.backtest.swing_study import START, verify
from qtrade.strategies.research_size_portfolios import ARMS, targets
from qtrade.strategies.research_swing import HISTORY, scores

FIRST = "2021-01-04"
LAST = "2023-12-29"


def signal_days(days: list[str]) -> tuple[list[str], str]:
    if len(days) < 12 or days != sorted(set(days)):
        raise ValueError("Not enough ordered trading sessions")
    # An order fills at i+1. The next rebalance fills at i+11.
    starts = list(range(0, len(days) - 11, 10))
    return [days[i] for i in starts], days[starts[-1] + 10]


def plans(tape: dict, events: list[dict], endings: dict, market: list[float], equity: dict) -> dict:
    calendar = sorted(tape)
    active = verify(events, calendar)
    if len(market) != len(calendar) or calendar[-1] != LAST or calendar.index(FIRST) < HISTORY:
        raise ValueError("Incomplete calendar")
    symbols = sorted(equity)
    dates, exit_day = signal_days(calendar[calendar.index(FIRST) :])
    schedules = {arm: {} for arm in ARMS}
    for d in dates:
        i = calendar.index(d)
        frame = scores(
            [tape[s] for s in calendar[i - HISTORY : i + 1]],
            symbols,
            active,
            np.asarray(market[i - HISTORY : i + 1]),
            endings,
        )
        selection = targets(d, frame["illiquidity"].to_dict(), tape[d], equity)
        for arm in ARMS:
            schedules[arm][d] = selection[arm]
    for arm in ARMS:
        schedules[arm][exit_day] = []
    return schedules


def yearly(marks: list[dict]) -> dict:
    result = {}
    previous = float(START)
    for year in sorted({x["date"][:4] for x in marks}):
        part = [x for x in marks if x["date"][:4] == year]
        nav = np.array([previous] + [x["net_assets"] for x in part])
        result[year] = {
            "days": len(part),
            "start": previous,
            "end": float(nav[-1]),
            "return": float(nav[-1] / previous - 1),
            "exposure": float(np.mean([x["market_value"] / x["net_assets"] for x in part])),
        }
        previous = float(nav[-1])
    return result


def finish(stats: dict, ledger: dict, days: list[str]) -> dict:
    if "invalid" in stats:
        return stats
    marks = ledger["marks"]
    end = marks[-1]
    if (
        [x["date"] for x in marks] != days
        or days[0] != FIRST
        or days[-1] != LAST
        or end["market_value"]
        or end["receivables"]
        or Decimal(str(end["cash"])) - Decimal(str(end["tax_reserve"]))
        != Decimal(str(end["net_assets"]))
    ):
        raise ValueError("Unsettled or truncated ledger")
    exit_day = ledger["runoff"]["exit_signal"]
    tail = [x for x in ledger["attempts"] if x["date"] > exit_day]
    if any(x["side"] != "sell" for x in tail):
        raise ValueError("New entry during runoff")
    return stats | {
        "annualized": (end["net_assets"] / float(START)) ** (1 / 3) - 1,
        "years": yearly(marks),
        "ending_assets": end["net_assets"],
        "liquidation": {
            "signal": exit_day,
            "first": days[days.index(exit_day) + 1],
            "last_fill": max((x["date"] for x in tail if x["quantity"]), default=None),
            "pending_attempts": sum(x["pending"] for x in tail),
            "retry_dates": ledger["runoff"]["retry_dates"],
        },
        "total_cost": round(sum(stats["costs"].values()), 2),
    }
