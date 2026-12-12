"""One frozen research candidate: confirm reclaim at the sweep day's close.

Shares V2 data, shape and trend definitions. No pending multi-day confirmation;
benchmark and stop geometry are checked at this new information time. Execution
remains next-session-only through the unchanged historical accounting engine.
"""
from __future__ import annotations

from collections import Counter, deque
from datetime import date, timedelta
from statistics import fmean

from qtrade.strategies.research_smc import RULES, _bar, _trend, _week, benchmark_regime

CONFIRMATION_RULE = "same_sweep_close_reclaims_prior20_low"


def scan_symbol(code: str, rows: list[dict], sessions: list[str], benchmark: list[dict],
                *, ex_dates: set[str] | None = None, end: str | None = None) -> dict:
    """V3 intent scanner; no same-day fills, no new thresholds, no broker access."""
    if not sessions or sessions != sorted(set(sessions)) or len(sessions) > 1500 or len(rows) > 1500:
        raise ValueError("Invalid session/row budget")
    for day in sessions:
        date.fromisoformat(day)
    end = end or sessions[-1]
    if end not in sessions:
        raise ValueError("Scan end must be a covered session")
    scan_days = [day for day in sessions if day <= end]
    row_dates = [r["session_date"] for r in rows]
    if row_dates != sorted(row_dates):
        raise ValueError("Unordered stock rows")
    indexed = {}
    for row in rows:
        if row["vendor_code"] != code or row["adjustflag"] != "3" or row["session_date"] in indexed:
            raise ValueError("Invalid identity, adjustment or duplicate date")
        indexed[row["session_date"]] = row
    if not set(indexed) <= set(sessions):
        raise ValueError("Stock rows outside requested sessions")
    expected_weeks: dict[str, list[str]] = {}
    for day in sessions:
        expected_weeks.setdefault(_week(day), []).append(day)
    regime = benchmark_regime(scan_days, benchmark)
    events, signals = [], []
    reasons: Counter = Counter()
    history: deque = deque(maxlen=120)
    weeks: deque = deque(maxlen=RULES["weekly_ma_weeks"])
    week_rows: list[dict] = []
    active_week, week_clean = None, True
    previous_close, observations = None, 0
    ex_dates = ex_dates or set()
    for index, day in enumerate(scan_days):
        week = _week(day)
        if week != active_week:
            # Current week's values are excluded, even on its final session.
            if week_rows and week_clean:
                monday = date.fromisoformat(week_rows[0]["date"])
                monday -= timedelta(days=monday.weekday())
                if (monday.isoformat() >= sessions[0]
                        and [r["date"] for r in week_rows] == expected_weeks[active_week]):
                    weeks.append({"date": week_rows[-1]["date"], "close": week_rows[-1]["close"]})
            active_week, week_rows, week_clean = week, [], True
        bar, reset = _bar(indexed.get(day))
        if bar is not None and day in ex_dates:
            reset = "ex_right_structure_reset"
        elif bar is not None and previous_close is not None and abs(bar["preclose"] - previous_close) > 0.011:
            reset = "unexplained_reference_change_reset"
        previous_close = bar["close"] if bar else None
        if reset:
            history.clear()
            weeks.clear()
            week_rows.clear()
            week_clean = False
            events.append({"date": day, "kind": "reset", "reason": reset, "cancelled_sweep": None})
            reasons[reset] += 1
            continue
        previous = list(history)
        history.append(bar)
        week_rows.append(bar)
        observations += 1
        trend_reasons, trend = _trend(list(history), list(weeks), previous, observations)
        reasons.update(trend_reasons)
        if trend_reasons:
            continue
        l20 = min(r["low"] for r in previous[-RULES["sweep_sessions"]:])
        atr = fmean(r["tr"] for r in previous[-RULES["atr_sessions"]:])
        if not (atr > 0 and bar["low"] < l20 < bar["close"] and bar["close"] > bar["open"]
                and l20 - bar["low"] <= atr):
            reasons["no_sweep"] += 1
            continue
        high5 = max(r["high"] for r in list(history)[-RULES["confirmation_high_sessions"]:])
        events.append({"kind": "sweep", "date": day, "index": index, "low": bar["low"],
                       "high5": high5, "l20": l20, "atr": atr, "trend": trend})
        # The formula is unchanged; this confirmation's ATR includes today's bar.
        confirmation_atr = fmean(r["tr"] for r in list(history)[-RULES["atr_sessions"]:])
        stop = bar["low"] - RULES["stop_atr_buffer"] * confirmation_atr
        blocked = []
        if not regime[day]["eligible"]:
            blocked.append(regime[day]["reason"])
        if confirmation_atr <= 0 or stop <= 0 or stop >= bar["close"]:
            blocked.append("invalid_stop_geometry")
        events.append({"date": day, "kind": "confirmation_filtered" if blocked else "confirmed",
                       "sweep_date": day, "age": 0, "reasons": blocked})
        if not blocked:
            signals.append({"code": code, "confirmed_on": day, "sweep_date": day,
                            "sweep_low": bar["low"], "l20": l20, "high5": high5,
                            "sweep_high": bar["high"], "confirmation_level": l20,
                            "confirmation_rule": CONFIRMATION_RULE,
                            "sweep_atr_prior14": atr, "confirmation_atr14": confirmation_atr,
                            "confirmation_close": bar["close"], "stop_reference": stop,
                            "earliest_entry_session": sessions[index + 1] if index + 1 < len(sessions) else None,
                            "entry_expiry": "next_session_only", "trend": trend, "benchmark": regime[day],
                            "kind": "historical_research_intent_not_order"})
    return {"code": code, "sessions": len(scan_days), "signals": signals, "events": events,
            "skip_reason_counts": dict(reasons), "pending_at_end": None,
            "event_counts": dict(Counter(e["kind"] for e in events)),
            "performance": None, "orders": [], "llm_calls": 0}
