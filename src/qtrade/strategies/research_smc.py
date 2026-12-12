"""Causal daily/weekly SMC research signals; no provider, broker or LLM imports."""
from __future__ import annotations

import math
from collections import Counter, deque
from datetime import date, timedelta
from statistics import fmean

RULES = {
    "minimum_observations": 120, "ma_sessions": 60, "ma_slope_sessions": 5,
    "weekly_ma_weeks": 20, "amount_sessions": 20, "minimum_amount_cny": 100_000_000,
    "sweep_sessions": 20, "atr_sessions": 14, "confirmation_high_sessions": 5,
    "confirmation_deadline_sessions": 5, "stop_atr_buffer": 0.5,
    "max_gap_atr": 1.0, "max_stop_fraction": 0.08, "benchmark_filter": True,
}


def _week(day: str) -> str:
    iso = date.fromisoformat(day).isocalendar()
    return f"{iso.year}-{iso.week:02d}"


def _number(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a price/activity value")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Invalid price/activity")
    return result


def _bar(row: dict | None) -> tuple[dict | None, str | None]:
    if row is None:
        return None, "missing_bar"
    if row.get("vendor_trade_status") != "1":
        return None, "halt_or_unknown_trade_status"
    if row.get("vendor_is_st") != "0":
        return None, "st_or_unknown_status"
    if row.get("observed_activity_blocked") is not False:
        return None, "blocked_or_unknown_activity"
    try:
        values = {k: _number(row[k]) for k in ("open", "high", "low", "close", "preclose", "volume", "amount")}
        if not values["low"] <= min(values["open"], values["close"]) <= max(values["open"], values["close"]) <= values["high"]:
            raise ValueError("Invalid OHLC")
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, "invalid_price_or_activity"
    values["date"] = row["session_date"]
    values["tr"] = max(values["high"] - values["low"], abs(values["high"] - values["preclose"]),
                       abs(values["low"] - values["preclose"]))
    return values, None


def benchmark_regime(sessions: list[str], rows: list[dict]) -> dict[str, dict]:
    """Use only current/past completed index closes; any gap resets its window."""
    if len(rows) > 1500:
        raise ValueError("Benchmark row budget exceeded")
    indexed = {}
    for row in rows:
        if row["date"] in indexed:
            raise ValueError("Duplicate benchmark date")
        indexed[row["date"]] = row
    window: deque[float] = deque(maxlen=RULES["ma_sessions"])
    result = {}
    for day in sessions:
        try:
            row = indexed[day]
            values = {k: _number(row[k]) for k in ("open", "high", "low", "close")}
            if not values["low"] <= min(values["open"], values["close"]) <= max(values["open"], values["close"]) <= values["high"]:
                raise ValueError("Invalid benchmark OHLC")
            window.append(values["close"])
        except (KeyError, TypeError, ValueError, OverflowError):
            window.clear()
            result[day] = {"eligible": False, "reason": "benchmark_missing_or_invalid"}
            continue
        if len(window) < RULES["ma_sessions"]:
            result[day] = {"eligible": False, "reason": "benchmark_warmup"}
        else:
            average = fmean(window)
            result[day] = {"eligible": values["close"] > average,
                           "reason": "benchmark_above_ma" if values["close"] > average else "benchmark_not_above_ma",
                           "close": values["close"], "ma60": average}
    return result


def _trend(history: list[dict], weeks: list[dict], previous: list[dict], observations: int) -> tuple[list[str], dict]:
    reasons, context = [], {}
    if observations < RULES["minimum_observations"]:
        reasons.append("minimum_history_warmup")
    count, lag = RULES["ma_sessions"], RULES["ma_slope_sessions"]
    if len(history) < count + lag:
        reasons.append("daily_trend_warmup")
    else:
        average = fmean(r["close"] for r in history[-count:])
        old = fmean(r["close"] for r in history[-count-lag:-lag])
        context.update(ma60=average, ma60_five_sessions_ago=old)
        if not history[-1]["close"] > average > old:
            reasons.append("daily_trend_not_up")
    if len(weeks) < RULES["weekly_ma_weeks"]:
        reasons.append("weekly_trend_warmup")
    else:
        context.update(prior_week_end=weeks[-1]["date"], prior_week_close=weeks[-1]["close"],
                       weekly_ma20=fmean(w["close"] for w in weeks[-RULES["weekly_ma_weeks"]:]))
        if context["prior_week_close"] <= context["weekly_ma20"]:
            reasons.append("weekly_trend_not_up")
    if len(previous) < RULES["amount_sessions"]:
        reasons.append("activity_warmup")
    else:
        context["prior_amount_ma20_cny"] = fmean(r["amount"] for r in previous[-RULES["amount_sessions"]:])
        if context["prior_amount_ma20_cny"] < RULES["minimum_amount_cny"]:
            reasons.append("insufficient_prior_activity")
    return reasons, context


def scan_symbol(code: str, rows: list[dict], sessions: list[str], benchmark: list[dict],
                *, ex_dates: set[str] | None = None, end: str | None = None) -> dict:
    """One bounded symbol scan. Output is a research intent, never an order."""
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
    pending, previous_close, observations = None, None, 0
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
            events.append({"date": day, "kind": "reset", "reason": reset,
                           "cancelled_sweep": pending["date"] if pending else None})
            pending = None
            reasons[reset] += 1
            continue
        previous = list(history)
        history.append(bar)
        week_rows.append(bar)
        observations += 1
        trend_reasons, trend = _trend(list(history), list(weeks), previous, observations)
        reasons.update(trend_reasons)
        if pending is not None:
            age = index - pending["index"]
            if bar["low"] < pending["low"]:
                events.append({"date": day, "kind": "invalidated", "sweep_date": pending["date"], "age": age})
                pending = None
            elif age > RULES["confirmation_deadline_sessions"]:
                events.append({"date": day, "kind": "expired", "sweep_date": pending["date"], "age": age})
                pending = None
            elif bar["close"] > pending["high5"]:
                blocked = list(trend_reasons)
                if not regime[day]["eligible"]:
                    blocked.append(regime[day]["reason"])
                atr = fmean(r["tr"] for r in list(history)[-RULES["atr_sessions"]:])
                stop = pending["low"] - RULES["stop_atr_buffer"] * atr
                if atr <= 0 or stop <= 0 or stop >= bar["close"]:
                    blocked.append("invalid_stop_geometry")
                event = {"date": day, "kind": "confirmation_filtered" if blocked else "confirmed",
                         "sweep_date": pending["date"], "age": age, "reasons": blocked}
                events.append(event)
                if not blocked:
                    signals.append({"code": code, "confirmed_on": day, "sweep_date": pending["date"],
                                    "sweep_low": pending["low"], "l20": pending["l20"], "high5": pending["high5"],
                                    "sweep_atr_prior14": pending["atr"], "confirmation_atr14": atr,
                                    "confirmation_close": bar["close"], "stop_reference": stop,
                                    "earliest_entry_session": sessions[index + 1] if index + 1 < len(sessions) else None,
                                    "entry_expiry": "next_session_only", "trend": trend, "benchmark": regime[day],
                                    "kind": "historical_research_intent_not_order"})
                pending = None
            continue
        if trend_reasons:
            continue
        l20 = min(r["low"] for r in previous[-RULES["sweep_sessions"]:])
        atr = fmean(r["tr"] for r in previous[-RULES["atr_sessions"]:])
        if (atr > 0 and bar["low"] < l20 < bar["close"] and bar["close"] > bar["open"]
                and l20 - bar["low"] <= atr):
            high5 = max(r["high"] for r in list(history)[-RULES["confirmation_high_sessions"]:])
            pending = {"date": day, "index": index, "low": bar["low"], "high5": high5, "l20": l20, "atr": atr}
            events.append({"kind": "sweep", **pending, "trend": trend})
        else:
            reasons["no_sweep"] += 1
    return {"code": code, "sessions": len(scan_days), "signals": signals, "events": events,
            "skip_reason_counts": dict(reasons), "pending_at_end": pending,
            "event_counts": dict(Counter(e["kind"] for e in events)),
            "performance": None, "orders": [], "llm_calls": 0}


def entry_constraints(intent: dict, day: str, opening_price: float) -> dict:
    """Price-only next-session checks. A pass is NOT broker/risk approval or a fill."""
    if intent.get("kind") != "historical_research_intent_not_order":
        raise ValueError("Not a reviewed research intent")
    if day != intent["earliest_entry_session"] or day <= intent["confirmed_on"]:
        return {"price_checks_passed": False, "reason": "not_exact_next_session", "executable": False}
    try:
        opened = _number(opening_price)
        stop = _number(intent["stop_reference"])
        close = _number(intent["confirmation_close"])
        atr = _number(intent["confirmation_atr14"])
    except (TypeError, ValueError, OverflowError):
        return {"price_checks_passed": False, "reason": "invalid_price", "executable": False}
    reason = None
    if opened <= stop:
        reason = "open_at_or_below_stop"
    elif opened > close + RULES["max_gap_atr"] * atr:
        reason = "gap_above_chase_limit"
    elif (opened - stop) / opened > RULES["max_stop_fraction"]:
        reason = "stop_distance_too_wide"
    return {"price_checks_passed": reason is None, "reason": reason or "await_execution_risk_and_cost_checks",
            "opening_reference": opened, "stop_reference": stop, "executable": False}
