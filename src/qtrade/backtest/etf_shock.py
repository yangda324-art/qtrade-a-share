"""Matched intraday shock events. No label is used to trigger or rank events."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean

import numpy as np

from qtrade.backtest.etf_momentum_stats import blocks
from qtrade.backtest.etf_opening_edge import _ratios, _summary
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI, EtfBar
from qtrade.strategies.etf_intraday_momentum import LOOKBACK, change_bp
from qtrade.strategies.etf_shock import SLOTS, move, threshold


def labels(bars: tuple[EtfBar, ...]) -> dict[str, float]:
    if len(bars) != 6 or any(b.volume <= 0 or min(b.open, b.close) <= 0 for b in bars):
        raise ValueError("Invalid forward price window")
    if any(a.end != b.start for a, b in zip(bars[:-1], bars[1:], strict=True)):
        raise ValueError("Discontinuous target window")
    first = bars[0].open
    return {
        "m5": change_bp(first, bars[0].close),
        "m15": change_bp(first, bars[2].close),
        "m30": change_bp(first, bars[-1].close),
        "late": change_bp(bars[3].open, bars[-1].close),
    }


def observations(
    symbol: str, days: tuple[str, ...], sessions: list[tuple[EtfBar, ...]]
) -> list[dict]:
    if tuple(sorted(set(days))) != days or len(days) <= LOOKBACK:
        raise ValueError("Invalid shock calendar")
    history: dict[int, list[float]] = {slot: [] for slot in SLOTS}
    rows = []
    for i, (day, bars) in enumerate(zip(days, sessions, strict=True)):
        if tuple(b.end.time() for b in bars) != BAR_ENDS or any(
            b.end.date().isoformat() != day or b.end.tzinfo != SHANGHAI for b in bars
        ):
            raise ValueError("Unexpected session grid")
        triggered = False
        for slot in SLOTS:
            r = move(bars[slot - 2 : slot + 1])
            past = history[slot]
            if i >= LOOKBACK and not triggered and r < 0:
                cutoff = threshold(past[-LOOKBACK:])
                triggered = r <= -cutoff
                rows.append(
                    {
                        "symbol": symbol,
                        "day": day,
                        "slot": slot,
                        "move_bp": r,
                        "cutoff_bp": cutoff,
                        "shock": triggered,
                        **labels(bars[slot + 1 : slot + 7]),
                    }
                )
            # Even unevaluated slots must enter future days' scales.
            past.append(r)
    return rows


def _direction(bp: float) -> float:
    return 1.0 if bp > 0 else (0.0 if bp < 0 else 0.5)


def _profile(events: list[dict], key: str) -> dict:
    values = [e[key] for e in events]
    return {
        "n": len(values),
        "mean_bp": fmean(values) if values else None,
        "direction": fmean(map(_direction, values)) if values else None,
        "up": sum(x > 0 for x in values),
        "flat": sum(x == 0 for x in values),
        "down": sum(x < 0 for x in values),
    }


def _match(events: list[dict], ordinary: list[dict]) -> dict:
    cells = defaultdict(list)
    for e in ordinary:
        cells[e["symbol"], e["slot"]].append(e)
    groups = {key: _profile(group, "m30") for key, group in cells.items()}
    pairs = [
        (e, groups[e["symbol"], e["slot"]]) for e in events if (e["symbol"], e["slot"]) in groups
    ]
    if not pairs:
        return {"n": 0, "coverage": 0.0}
    selected = _profile([event for event, _ in pairs], "m30")
    reference = {k: fmean(g[k] for _, g in pairs) for k in ("mean_bp", "direction")}
    return {
        "n": len(pairs),
        "coverage": len(pairs) / len(events),
        "shock": selected,
        "ordinary": reference,
        "lift": {k: selected[k] - reference[k] for k in reference},
    }


def evaluate(rows: list[dict], days: tuple[str, ...], stage: str) -> dict:
    if (
        stage not in ("train", "validation", "review")
        or len(days) < 2
        or tuple(sorted(set(days))) != days
    ):
        raise ValueError("Invalid evaluation window")
    events = [e for e in rows if e["shock"]]
    ordinary = [e for e in rows if not e["shock"]]
    day_index = {day: i for i, day in enumerate(days)}
    if len({(e["symbol"], e["day"]) for e in events}) != len(events) or any(
        e["day"] not in day_index for e in rows
    ):
        raise ValueError("Duplicate shocks or invalid dates")
    indices = np.array([day_index[e["day"]] for e in events], dtype=int)
    counts = np.bincount(indices, minlength=len(days))
    draws = blocks(len(days))

    def estimate(values: list[float]) -> dict:
        sums = np.bincount(indices, weights=values, minlength=len(days))
        result = _summary(_ratios(sums, counts, draws))
        if counts.sum() > counts.max():
            loo = (sums.sum() - sums) / (counts.sum() - counts)
            result["leave_one_out"] = [float(loo.min()), float(loo.max())]
        return result

    direction = estimate([_direction(e["m30"]) for e in events])
    price = estimate([e["m30"] for e in events])
    match = _match(events, ordinary)
    lower = direction["value"] if stage == "validation" else (direction["ci95"] or [None])[0]
    days_hit = int(np.count_nonzero(counts))
    gates = {
        "days": days_hit * 2 >= len(days),
        "matched": match["coverage"] >= 0.9,
        "direction": lower is not None and lower > 0.5,
        "return": price["value"] is not None and price["value"] > 0,
        "direction_lift": bool(match["n"]) and match["lift"]["direction"] > 0,
        "return_lift": bool(match["n"]) and match["lift"]["mean_bp"] > 0,
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "first": days[0],
        "last": days[-1],
        "days": len(days),
        "event_days": days_hit,
        "etfs": len({e["symbol"] for e in events}),
        "max_daily_events": int(counts.max()),
        "ordinary": len(ordinary),
        "direction": direction,
        "price_bp": price,
        "matched": match,
        "path": {k: _profile(events, k) for k in ("m5", "m15", "late", "m30")},
    }
