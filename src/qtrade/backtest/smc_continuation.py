"""Read-only forward labels for frozen SMC signals; never used for order decisions."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal
from statistics import mean, median

D = Decimal
HORIZONS = (5, 10)


def _price(value: object) -> Decimal:
    value = D(str(value))
    if not value.is_finite() or value <= 0:
        raise ValueError("invalid positive price")
    return value


def classify_path(opening: object, level: object, closes: list) -> str:
    """Fixed FUTURE outcome class, not an entry-time feature or trading signal."""
    if len(closes) != 10:
        raise ValueError("classification requires exactly ten closes")
    opening, level = _price(opening), _price(level)
    values = [_price(c) for c in closes]
    if all(c > opening and c > level for c in (values[4], values[9])):
        return "sustained_extension"
    early_positive = any(c > opening for c in values[:5])
    if early_positive and (values[9] <= opening or values[9] <= level):
        return "transient_rebound"
    if not early_positive and values[9] <= opening:
        return "no_early_extension"
    return "mixed_or_late_recovery"


def _row_issue(row: dict | None, code: str, day: str) -> str | None:
    if row is None:
        return "missing_bar"
    if row.get("vendor_code") != code or row.get("session_date") != day or row.get("adjustflag") != "3":
        return "identity_or_adjustment_unknown"
    if row.get("vendor_trade_status") != "1" or row.get("observed_activity_blocked") is not False:
        return "halt_or_ambiguous_activity"
    if row.get("vendor_is_st") not in {"0", "1"}:
        return "unknown_st_status"
    try:
        op, hi, lo, cl, _ = [_price(row[k]) for k in ("open", "high", "low", "close", "preclose")]
        if not lo <= min(op, cl) <= max(op, cl) <= hi:
            return "invalid_price"
    except (KeyError, ValueError, ArithmeticError):
        return "invalid_price"
    return None


def forward_window(signal: dict, horizon: list[str], length: int, end: str,
                   by_day: dict, action_dates: set[tuple[str, str]],
                   delistings: dict[str, str], benchmark: dict) -> dict:
    """Unadjusted complete-window mark; ambiguous coordinates stay unknown."""
    if length not in HORIZONS or horizon != sorted(set(horizon)) or len(horizon) > length:
        raise ValueError("invalid horizon")
    result = {"sessions": length, "status": "unknown", "reason": None}
    if len(horizon) != length or horizon[-1] > end:
        return {**result, "reason": "period_boundary"}
    if horizon[0] != signal["earliest_entry_session"] or horizon[0] <= signal["confirmed_on"]:
        raise ValueError("entry session does not follow confirmation")
    code = signal["code"]
    previous = _price(signal["confirmation_close"])
    rows = []
    for day in horizon:
        row = by_day.get(day, {}).get(code)
        issue = ("delisted" if code in delistings and day >= delistings[code] else
                 "corporate_action_coordinate" if (code, day) in action_dates else _row_issue(row, code, day))
        if not issue and abs(_price(row["preclose"]) - previous) > D("0.011"):
            issue = "reference_coordinate_changed"
        if issue:
            return {**result, "reason": issue, "problem_session": day}
        rows.append(row)
        previous = _price(row["close"])
    opening = _price(rows[0]["open"])
    closes = [_price(r["close"]) for r in rows]
    gross = float(closes[-1] / opening - 1)
    benchmark_return, benchmark_reason = None, None
    try:
        bench = [benchmark[day] for day in horizon]
        for day, row in zip(horizon, bench, strict=True):
            if row["date"] != day:
                raise ValueError("benchmark identity mismatch")
            op, hi, lo, cl = [_price(row[k]) for k in ("open", "high", "low", "close")]
            if not lo <= min(op, cl) <= max(op, cl) <= hi:
                raise ValueError("benchmark OHLC invalid")
        benchmark_return = float(_price(bench[-1]["close"]) / _price(bench[0]["open"]) - 1)
    except (KeyError, ValueError, ArithmeticError):
        benchmark_reason = "missing_or_invalid_benchmark"
    return {"sessions": length, "status": "complete", "reason": None,
            "start": horizon[0], "end": horizon[-1], "opening_reference": float(opening),
            "closes": [float(c) for c in closes], "gross_price_return": gross,
            "max_close_return": float(max(closes) / opening - 1),
            "closes_below_confirmation_level": sum(c < _price(signal["confirmation_high"]) for c in closes),
            "benchmark_return": benchmark_return, "benchmark_reason": benchmark_reason,
            "paired_excess": gross - benchmark_return if benchmark_return is not None else None}


def summarize(records: list[dict]) -> dict:
    """Every denominator explicit; missing windows never count as flat prices."""
    result = {"signals": len(records), "securities": len({r["code"] for r in records}),
              "confirmation_dates": len({r["confirmed_on"] for r in records}),
              "classes": dict(sorted(Counter(r["classification"] for r in records).items())), "horizons": {}}
    for length in HORIZONS:
        windows = [r["windows"][str(length)] for r in records]
        valid = [w for w in windows if w["status"] == "complete"]
        values = [w["gross_price_return"] for w in valid]
        excess = [w["paired_excess"] for w in valid if w["paired_excess"] is not None]
        result["horizons"][str(length)] = {
            "complete": len(valid), "unknown": len(windows) - len(valid),
            "unknown_reasons": dict(sorted(Counter(w["reason"] for w in windows if w["status"] != "complete").items())),
            "mean_return": mean(values) if values else None, "median_return": median(values) if values else None,
            "positive_fraction": mean(v > 0 for v in values) if values else None,
            "paired_count": len(excess), "mean_paired_excess": mean(excess) if excess else None,
            "median_paired_excess": median(excess) if excess else None}
    return result


def study_period(signals: list[dict], result: dict, calendar: list[str], by_day: dict,
                 events: list[dict], delistings: dict[str, str], benchmark: dict) -> dict:
    """Label all signals, with execution status as a stratum, never a selection gate."""
    if (not 0 < len(calendar) <= 1500 or calendar != sorted(set(calendar))
            or calendar[0] < "2020-01-01" or calendar[-1] > "2024-12-31"
            or len(signals) > 1000 or len({s["code"] for s in signals}) > 100):
        raise ValueError("invalid calendar or research budget")
    start, end = result["period"]
    if not calendar[0] <= start <= end <= calendar[-1]:
        raise ValueError("period outside archived calendar")
    if len({(s["code"], s["confirmed_on"]) for s in signals}) != len(signals):
        raise ValueError("duplicate signal")
    indices = {day: i for i, day in enumerate(calendar)}
    attempts = {}
    for attempt in result["attempts"]:
        if attempt["side"] != "buy":
            continue
        key = (attempt["code"], attempt["date"])
        if (key in attempts or attempt["status"] not in {"filled", "rejected"}
                or type(attempt["filled"]) is not int or attempt["filled"] < 0
                or (attempt["status"] == "filled") != (attempt["filled"] > 0)):
            raise ValueError("ambiguous entry attempt")
        attempts[key] = attempt
    fills = Counter((j["code"], j["date"], j["quantity"]) for j in result["journal"]
                    if j["kind"] == "fill" and j["side"] == "buy")
    expected = Counter((a["code"], a["date"], a["filled"]) for a in attempts.values() if a["filled"])
    if fills != expected:
        raise ValueError("buy fill/attempt mismatch")
    action_dates = {(e["code"], e["ex_date"]) for e in events}
    records, used = [], set()
    for signal in sorted(signals, key=lambda s: (s["confirmed_on"], s["code"])):
        day, code = signal["confirmed_on"], signal["code"]
        if day not in indices:
            raise ValueError("signal outside calendar")
        if not start <= day <= end:
            continue
        i = indices[day]
        due = calendar[i + 1] if i + 1 < len(calendar) else None
        if signal["earliest_entry_session"] != due:
            raise ValueError("signal next session mismatch")
        row = by_day.get(day, {}).get(code)
        if _row_issue(row, code, day) or _price(row["close"]) != _price(signal["confirmation_close"]):
            raise ValueError("archived confirmation does not match historical bar")
        level, high5, close = [_price(signal[k]) for k in ("confirmation_high", "high5", "confirmation_close")]
        if not level <= high5 or not close > level:
            raise ValueError("invalid V2 confirmation levels")
        key = (code, due)
        attempt = attempts.get(key)
        if due is not None and due <= end and attempt is None:
            raise ValueError("missing archived in-period entry attempt")
        if attempt is not None:
            used.add(key)
        windows = {str(n): forward_window(signal, calendar[i + 1:i + 1 + n], n, end,
                                          by_day, action_dates, delistings, benchmark) for n in HORIZONS}
        ten = windows["10"]
        classification = (classify_path(ten["opening_reference"], level, ten["closes"])
                          if ten["status"] == "complete" else "unknown")
        records.append({"code": code, "confirmed_on": day, "sweep_date": signal["sweep_date"],
                        "confirmation_high": float(level), "confirmation_close": float(close), "high5": float(high5),
                        "old_high_context": "above_old_high5" if close > high5 else "not_above_old_high5",
                        "execution_status": attempt["status"] if attempt else "unattempted_period_boundary",
                        "execution_reason": attempt["reason"] if attempt else "period_boundary",
                        "classification": classification, "windows": windows,
                        "observation_interval": [due, calendar[min(i + 10, indices[end])]]})
    if used != set(attempts):
        raise ValueError("orphan archived entry attempt")
    groups = {}
    for label, key in (("execution", "execution_status"), ("confirmation_context", "old_high_context"),
                       ("year", "year"), ("month", "month")):
        buckets = {}
        for r in records:
            value = r["confirmed_on"][:4 if key == "year" else 7] if key in {"year", "month"} else r[key]
            buckets.setdefault(value, []).append(r)
        groups[label] = {name: summarize(rows) for name, rows in sorted(buckets.items())}
    clusters = []
    for r in records:
        first, last = r["observation_interval"]
        if first is None or first > last:
            continue
        if clusters and first <= clusters[-1]["end"]:
            clusters[-1]["end"] = max(clusters[-1]["end"], last)
            clusters[-1]["signals"] += 1
        else:
            clusters.append({"start": first, "end": last, "signals": 1})
    return {"period": [start, end], "summary": summarize(records), "groups": groups,
            "overlapping_calendar_clusters": clusters, "records": records,
            "interpretation": "future_price_labels_not_executable_returns_not_independent_trials"}
