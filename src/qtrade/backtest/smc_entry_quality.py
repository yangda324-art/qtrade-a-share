"""Read-only information-time diagnosis of frozen V2 trades, never new orders."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal
from statistics import median

from qtrade.backtest.smc_continuation import _price, _row_issue
from qtrade.backtest.smc_trade_review import attribute_run
from qtrade.strategies.research_smc_v2 import scan_symbol

D = Decimal
FEATURES = (
    "confirmation_age", "close_above_sweep_atr", "old_high5_margin", "atr_fraction",
    "planned_stop_fraction", "ma60_margin", "ma60_slope5", "prior_week_ma20_margin",
    "volume_vs_prior20", "return5", "return20", "close_location",
    "benchmark_ma60_margin", "benchmark_return20",
)
PRIMARY = "closed_loss_close_below_1r"


def _calendar(days: list[str]) -> None:
    if (not 0 < len(days) <= 1500 or days != sorted(set(days))
            or not "2020-01-01" <= days[0] <= days[-1] <= "2024-12-31"):
        raise ValueError("invalid diagnostic calendar/budget")


def confirmation_information(signal: dict, calendar: list[str], by_day: dict,
                             events: list[dict], benchmark: dict) -> dict:
    """Only confirmation/past bars enter this function's output; recheck the prefix."""
    _calendar(calendar)
    code, day = signal["code"], signal["confirmed_on"]
    if day not in calendar:
        raise ValueError("confirmation outside calendar")
    prefix = [d for d in calendar if d <= day]
    rows = [by_day[d][code] for d in prefix if code in by_day.get(d, {})]
    index_rows = [benchmark[d] for d in prefix if d in benchmark]
    ex_dates = {e["ex_date"] for e in events if e["code"] == code and e["ex_date"] <= day}
    replay = scan_symbol(code, rows, calendar, index_rows, ex_dates=ex_dates, end=day)
    matches = [s for s in replay["signals"] if s["confirmed_on"] == day]
    if matches != [signal]:
        raise ValueError("archived confirmation not reproduced from causal prefix")
    window = prefix[-21:]
    stock = [by_day[d].get(code) for d in window]
    if len(window) != 21 or any(_row_issue(r, code, d) for d, r in zip(window, stock, strict=True)):
        raise ValueError("accepted signal lacks clean feature history")
    if ex_dates.intersection(window) or any(
        abs(_price(b["preclose"]) - _price(a["close"])) > D("0.011")
        for a, b in zip(stock, stock[1:], strict=False)
    ):
        raise ValueError("confirmation feature coordinate break")
    close, atr = _price(signal["confirmation_close"]), _price(signal["confirmation_atr14"])
    trend, bench = signal["trend"], signal["benchmark"]
    bar = stock[-1]
    width = _price(bar["high"]) - _price(bar["low"])
    volume_mean = sum(_price(r["volume"]) for r in stock[:-1]) / 20
    b_return, b_reason = None, None
    try:
        index = [benchmark[d] for d in window]
        for d, r in zip(window, index, strict=True):
            op, hi, lo, cl = (_price(r[k]) for k in ("open", "high", "low", "close"))
            if r["date"] != d or not lo <= min(op, cl) <= max(op, cl) <= hi:
                raise ValueError("invalid index history")
        b_return = float(_price(index[-1]["close"]) / _price(index[0]["close"]) - 1)
    except (KeyError, ValueError, ArithmeticError):
        b_reason = "missing_or_invalid_benchmark_window"
    values = {
        "confirmation_age": calendar.index(day) - calendar.index(signal["sweep_date"]),
        "close_above_sweep_atr": float((close - _price(signal["confirmation_high"])) / atr),
        "old_high5_margin": float(close / _price(signal["high5"]) - 1),
        "atr_fraction": float(atr / close),
        "planned_stop_fraction": float(1 - _price(signal["stop_reference"]) / close),
        "ma60_margin": float(close / _price(trend["ma60"]) - 1),
        "ma60_slope5": float(_price(trend["ma60"]) / _price(trend["ma60_five_sessions_ago"]) - 1),
        "prior_week_ma20_margin": float(_price(trend["prior_week_close"]) / _price(trend["weekly_ma20"]) - 1),
        "volume_vs_prior20": float(_price(bar["volume"]) / volume_mean),
        "return5": float(close / _price(stock[-6]["close"]) - 1),
        "return20": float(close / _price(stock[0]["close"]) - 1),
        "close_location": float((close - _price(bar["low"])) / width) if width else None,
        "benchmark_ma60_margin": float(_price(bench["close"]) / _price(bench["ma60"]) - 1),
        "benchmark_return20": b_return,
    }
    return {"available_at": day + "_after_close", "prefix_signal_matches": True,
            "price_history_last": day, "prior_completed_week_end": trend["prior_week_end"],
            "feature_window": [window[0], day], "values": values,
            "unknown_reasons": {"benchmark_return20": b_reason} if b_reason else {},
            "not_available": ["PIT_fundamentals", "PIT_industry", "news_sentiment", "sector_heat"]}


def opening_information(signal: dict, row: dict | None) -> dict:
    """An opening observation is not a preceding-close feature. Read ONLY open."""
    try:
        op = _price(row["open"])
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return {"status": "unknown", "reason": "missing_or_invalid_open"}
    close, atr = _price(signal["confirmation_close"]), _price(signal["confirmation_atr14"])
    return {"status": "observed", "available_at": str(signal["earliest_entry_session"]) + "_opening",
            "open": float(op), "gap_fraction": float(op / close - 1), "gap_atr": float((op - close) / atr),
            "stop_fraction_at_open": float(1 - _price(signal["stop_reference"]) / op),
            "is_preceding_close_feature": False}


def post_entry_outcome(cycle: dict, calendar: list[str], by_day: dict, events: list[dict],
                       delistings: dict[str, str], end: str) -> dict:
    """Outcome-conditioned labels; never fed to confirmation or opening features."""
    _calendar(calendar)
    code, opened, closed = cycle["code"], cycle["opened"], cycle["closed"]
    exits = cycle["exits"]
    if (opened not in calendar or end not in calendar or opened > end or (closed and not exits)
            or (closed and not opened <= closed <= end)
            or [x["date"] for x in exits] != sorted(x["date"] for x in exits)
            or any(x["date"] not in calendar or not opened < x["date"] <= end
                   or x["phase"] not in {"open", "intraday"} for x in exits)):
        raise ValueError("invalid original holding timeline")
    price = _price(cycle["entry_price"])
    risk = price - _price(cycle["signal"]["stop_reference"])
    if risk <= 0:
        raise ValueError("invalid initial risk")
    first_sale = exits[0] if exits else None
    days = [d for d in calendar if opened <= d <= end and (not first_sale or d < first_sale["date"])]
    result = {"used_for_entry_decisions": False, "scope": "complete_held_days_before_first_sale",
              "entry_price": float(price), "initial_r": float(risk), "closed": closed,
              "net_pnl": cycle["net_pnl"], "fees": cycle["fees"], "slippage": cycle["slippage"],
              "fixed_path_before_fees_slippage": cycle["fixed_path_before_fees_slippage"],
              "exit_reason": cycle["terminal_reason"], "sessions": len(days),
              "first": days[0] if days else None, "last": days[-1] if days else None,
              "right_censored": closed is None, "status": "unknown", "reason": None,
              "max_close_gain_r": None, "max_high_gain_r": None, "close_reached_1r": None,
              "high_reached_1r": None, "first_close_1r": None, "first_high_1r": None,
              "early_close_below_confirmation_first3": None, "first_sale_ordering": None}
    if not days:
        result["reason"] = "no_complete_held_session"
    action_dates = {e["ex_date"] for e in events if e["code"] == code}
    previous = _price(cycle["signal"]["confirmation_close"])
    rows = []
    for day in days:
        row = by_day.get(day, {}).get(code)
        issue = ("delisted" if day >= delistings.get(code, "9999-12-31") else
                 "corporate_action_coordinate" if day in action_dates else _row_issue(row, code, day))
        if not issue and abs(_price(row["preclose"]) - previous) > D("0.011"):
            issue = "reference_coordinate_changed"
        if issue:
            result.update(reason=issue, problem_session=day)
            break
        previous = _price(row["close"])
        rows.append(row)
    if not result["reason"]:
        close_r = [(_price(r["close"]) - price) / risk for r in rows]
        high_r = [(_price(r["high"]) - price) / risk for r in rows]
        below = [_price(r["close"]) < _price(cycle["signal"]["confirmation_high"]) for r in rows[:3]]
        result.update(status="complete", max_close_gain_r=float(max(D(0), *close_r)),
                      max_high_gain_r=float(max(D(0), *high_r)), close_reached_1r=any(r >= 1 for r in close_r),
                      high_reached_1r=any(r >= 1 for r in high_r),
                      first_close_1r=next((d for d, r in zip(days, close_r, strict=True) if r >= 1), None),
                      first_high_1r=next((d for d, r in zip(days, high_r, strict=True) if r >= 1), None),
                      early_close_below_confirmation_first3=True if any(below) else False if len(below) == 3 else None)
    if first_sale:
        ordering = {"date": first_sale["date"], "phase": first_sale["phase"], "status": "opening_exit_bar_excluded"}
        if first_sale["phase"] == "intraday":
            row = by_day.get(first_sale["date"], {}).get(code)
            issue = _row_issue(row, code, first_sale["date"])
            if first_sale["date"] in action_dates or first_sale["date"] >= delistings.get(code, "9999-12-31"):
                issue = "corporate_action_or_delisting"
            if not issue and abs(_price(row["preclose"]) - previous) > D("0.011"):
                issue = "reference_coordinate_changed"
            ordering["status"] = ("unknown_exit_bar" if issue else "high_1r_before_or_after_sale_unknown"
                                  if _price(row["high"]) >= price + risk else "exit_bar_high_below_1r")
        result["first_sale_ordering"] = ordering
    if closed is None:
        group = "open_right_censored"
    elif cycle["net_pnl"] > 0:
        group = "closed_win"
    elif cycle["net_pnl"] == 0:
        group = "closed_flat"
    elif result["status"] != "complete":
        group = "closed_loss_path_unknown"
    else:
        group = "closed_loss_close_reached_1r" if result["close_reached_1r"] else PRIMARY
    return {**result, "classification": group}


def summarize(records: list[dict]) -> dict:
    """Small-sample descriptive statistics only; never choose cutoffs or rank rules."""
    outcomes = [r["post_entry_outcome"] for r in records if r["post_entry_outcome"]]
    stats = {}
    for field in FEATURES:
        values = [r["known_at_confirmation"]["values"][field] for r in records
                  if r["known_at_confirmation"]["values"][field] is not None]
        stats[field] = {"n": len(values), "missing": len(records) - len(values),
                        "median": median(values) if values else None,
                        "min": min(values) if values else None, "max": max(values) if values else None}
    return {"signals": len(records), "codes": len({r["code"] for r in records}),
            "confirmation_dates": len({r["confirmed_on"] for r in records}),
            "entry_dates": len({r["entered"] for r in records if r["entered"]}),
            "net_pnl": round(sum(o["net_pnl"] for o in outcomes), 8) if outcomes else None,
            "fees": round(sum(o["fees"] for o in outcomes), 8) if outcomes else None,
            "slippage": round(sum(o["slippage"] for o in outcomes), 8) if outcomes else None,
            "fixed_path_before_fees_slippage": round(sum(o["fixed_path_before_fees_slippage"] for o in outcomes), 8) if outcomes else None,
            "outcome_status": dict(Counter(o["status"] for o in outcomes)),
            "close_1r": dict(Counter(str(o["close_reached_1r"]) for o in outcomes)),
            "high_1r": dict(Counter(str(o["high_reached_1r"]) for o in outcomes)),
            "early_break": dict(Counter(str(o["early_close_below_confirmation_first3"]) for o in outcomes)),
            "not_above_old_high5": sum(r["known_at_confirmation"]["values"]["old_high5_margin"] <= 0 for r in records),
            "exits": dict(Counter(o["exit_reason"] for o in outcomes)), "features": stats}


def study_period(scans: list[dict], result: dict, calendar: list[str], by_day: dict,
                 events: list[dict], delistings: dict[str, str], benchmark: dict) -> dict:
    """All archived signals, including rejected intents; original fills only."""
    _calendar(calendar)
    signals = [s for scan in scans for s in scan["signals"]]
    if (len(signals) > 1000 or len({s["code"] for s in signals}) > 100
            or len({(s["code"], s["confirmed_on"]) for s in signals}) != len(signals)):
        raise ValueError("signal budget or duplicate identity")
    review = attribute_run(result, scans, by_day, benchmark)
    start, end = result["period"]
    attempts = [a for a in result["attempts"] if a["side"] == "buy"]
    amap = {(a["code"], a["date"]): a for a in attempts}
    cmap = {(c["code"], c["opened"]): c for c in review["cycles"]}
    if len(amap) != len(attempts) or len(cmap) != len(review["cycles"]):
        raise ValueError("duplicate entry key")
    records, used, filled = [], set(), set()
    for s in sorted(signals, key=lambda s: (s["confirmed_on"], s["code"])):
        if not start <= s["confirmed_on"] <= end:
            continue
        information = confirmation_information(s, calendar, by_day, events, benchmark)
        key = (s["code"], s["earliest_entry_session"])
        attempt, cycle = amap.get(key), cmap.get(key)
        if attempt:
            used.add(key)
        if cycle:
            filled.add(key)
        if (attempt is None and key[1] is not None and key[1] <= end) or (bool(cycle) != bool(attempt and attempt["filled"])):
            raise ValueError("unmatched original signal/attempt/cycle")
        outcome = post_entry_outcome(cycle, calendar, by_day, events, delistings, end) if cycle else None
        opening = (opening_information(s, by_day.get(key[1], {}).get(key[0]))
                   if key[1] is not None and key[1] <= end else {"status": "unknown", "reason": "period_boundary"})
        records.append({"code": s["code"], "confirmed_on": s["confirmed_on"], "sweep_date": s["sweep_date"],
                        "entered": cycle["opened"] if cycle else None,
                        "execution_status": attempt["status"] if attempt else "unattempted_period_boundary",
                        "execution_reason": attempt["reason"] if attempt else "period_boundary",
                        "known_at_confirmation": information, "observed_at_entry_open": opening,
                        "post_entry_outcome": outcome,
                        "group": outcome["classification"] if outcome else "not_filled"})
    if used != set(amap) or filled != set(cmap):
        raise ValueError("orphan entry record")
    groups = {name: summarize([r for r in records if r["group"] == name]) for name in sorted({r["group"] for r in records})}
    primary = [r for r in records if r["group"] == PRIMARY]
    clusters = []
    for r in sorted(primary, key=lambda r: (r["entered"], r["code"])):
        first, last = r["entered"], r["post_entry_outcome"]["closed"]
        if clusters and first <= clusters[-1]["end"]:
            clusters[-1]["end"] = max(clusters[-1]["end"], last)
            clusters[-1]["members"].append({"code": r["code"], "entered": first})
        else:
            clusters.append({"start": first, "end": last, "members": [{"code": r["code"], "entered": first}]})
    return {"period": result["period"], "summary": summarize(records), "groups": groups,
            "primary_overlapping_holding_clusters": clusters, "records": records,
            "original_reconciliation": review, "account_backtests": 0,
            "interpretation": "outcome_conditioned_description_not_a_filter_or_predictive_validation"}
