"""Offline event labels and causal peer matching, not a strategy or broker."""
from __future__ import annotations

import math
from collections import Counter, deque
from decimal import Decimal
from statistics import fmean, median

import numpy as np

from qtrade.backtest.smc_continuation import _price, _row_issue
from qtrade.backtest.smc_parameter_search import PERIODS
from qtrade.execution.historical_account import historical_fee
from qtrade.risk.research_rules import checked_open
from qtrade.risk.smc_historical import prior_capacity
from qtrade.strategies.research_smc import RULES, _bar

# All offsets are exchange sessions after the event/confirmation close.
METRICS = {
    "signal_to_entry_open": ((0, "close"), (1, "open")),
    "signal_to_entry_close": ((0, "close"), (1, "close")),
    "signal_to_sell_open": ((0, "close"), (2, "open")),
    "signal_to_day5_close": ((0, "close"), (5, "close")),
    "entry_to_same_day_close": ((1, "open"), (1, "close")),
    "entry_to_sell_open": ((1, "open"), (2, "open")),
    "entry_to_sell_close": ((1, "open"), (2, "close")),
    "entry_to_day5_close": ((1, "open"), (5, "close")),
}
PRIMARY = "entry_to_sell_open"
MATCH_COUNT = 3
BOOTSTRAP_SEED = 20261106


def period_for(day: str) -> str:
    """Keep the old split names without claiming unseen out-of-sample evidence."""
    for name, (start, end) in PERIODS.items():
        if start <= day <= end:
            return name
    raise ValueError("Date outside frozen periods")


def board(code: str) -> str:
    """Board family, NOT historical industry membership."""
    if code.startswith("sh.688"):
        return "star"
    if code.startswith("sz.30"):
        return "chinext"
    if code.startswith(("sh.60", "sz.00")):
        return "main"
    raise ValueError("Unsupported cohort instrument")


def core_observations(code: str, rows: list[dict], days: list[str], ex_dates: set[str]) -> list[dict]:
    """Tag the existing five shape predicates BEFORE strategy trend/confirmation gates.

    Windows reset exactly at invalid/ST/halted/missing/ex-date/reference breaks.
    The current candle is excluded from prior lows, ATR and matching features.
    Every eligible observation, not only events, is available as a dated control.
    """
    if not days or days != sorted(set(days)) or len(days) > 1500 or len(rows) > 1500:
        raise ValueError("Calendar/row budget")
    indexed = {}
    for r in rows:
        if (r["vendor_code"] != code or r["adjustflag"] != "3" or r["session_date"] in indexed
                or r["session_date"] not in days):
            raise ValueError("Invalid bar identity/duplicate")
        indexed[r["session_date"]] = r
    history: deque = deque(maxlen=RULES["sweep_sessions"])
    previous_close, result = None, []
    for day in days:
        bar, reset = _bar(indexed.get(day))
        if bar and (day in ex_dates or (previous_close is not None
                and abs(bar["preclose"] - previous_close) > .011)):
            reset = "coordinate_reset"
        previous_close = bar["close"] if bar else None
        if reset:
            history.clear()
            continue
        if len(history) == RULES["sweep_sessions"]:
            prior = list(history)
            low = min(r["low"] for r in prior)
            atr = fmean(r["tr"] for r in prior[-RULES["atr_sessions"]:])
            sweep = (atr > 0 and bar["low"] < low < bar["close"] and bar["close"] > bar["open"]
                     and low - bar["low"] <= atr)
            result.append({"code": code, "date": day, "board": board(code), "sweep": sweep,
                           "prior_low20": low, "prior_atr14": atr,
                           "features": [prior[-1]["close"] / prior[0]["preclose"] - 1,
                                        atr / prior[-1]["close"], math.log(fmean(r["amount"] for r in prior))]})
        history.append(bar)
    return result


def match_peers(event: dict, candidates: list[dict]) -> dict:
    """Three same-day, same-board nearest peers; all inputs known at event close.

    Equal-weight squared distances between within-date percentile ranks of
    prior return20, ATR14/price, log prior amount20. Ties break by code.
    Never replace a selected peer because its forward outcome is unavailable.
    """
    pool = [r for r in candidates if r["code"] != event["code"] and r["board"] == event["board"]]
    if any(r["date"] != event["date"] for r in pool) or len({r["code"] for r in pool}) != len(pool):
        raise ValueError("Peer date/identity mismatch")
    if len(pool) < MATCH_COUNT:
        return {"status": "insufficient_same_day_board_controls", "controls": []}
    all_rows = [event, *pool]
    matrix = np.asarray([r["features"] for r in all_rows], dtype=float)
    if matrix.shape != (len(all_rows), 3) or not np.isfinite(matrix).all():
        raise ValueError("Invalid matching features")
    ranks = np.empty_like(matrix)
    for col in range(3):
        values = matrix[:, col]
        ordered = np.sort(values)
        ranks[:, col] = (np.searchsorted(ordered, values, "left") + np.searchsorted(ordered, values, "right")) / (2 * len(values))
    distance = np.sum((ranks[1:] - ranks[0]) ** 2, axis=1)
    ordered_peers = sorted(zip(pool, distance, strict=True), key=lambda item: (item[1], item[0]["code"]))
    return {"status": "matched", "controls": [{"code": r["code"], "distance": float(d)}
                                                 for r, d in ordered_peers[:MATCH_COUNT]]}


def price_labels(code: str, day: str, days: list[str], by_day: dict,
                 actions: set[tuple[str, str]], delistings: dict, benchmark: dict) -> dict:
    """Gross UNADJUSTED coordinate-clean marks, not fills or total-return estimates.

    Each horizon has its own missingness. No future close/high is needed for an
    opening endpoint. Action-crossing windows are explicitly unknown, not losses.
    """
    i = days.index(day)
    end = PERIODS[period_for(day)][1]
    outputs = {}
    anchor = by_day.get(day, {}).get(code)
    if _row_issue(anchor, code, day):
        raise ValueError("Invalid event anchor")
    for name, (first, last) in METRICS.items():
        offset, field = last
        unknown = None
        if i + offset >= len(days) or days[i + offset] > end:
            unknown = "period_boundary"
        previous = _price(anchor["close"])
        if not unknown:
            for step in range(1, offset + 1):
                current = days[i + step]
                row = by_day.get(current, {}).get(code)
                if current >= delistings.get(code, "9999-12-31"):
                    unknown = "delisted_recovery_unknown"
                elif (code, current) in actions:
                    unknown = "corporate_action_coordinate"
                elif step == offset and field == "open":
                    if (row is None or row.get("vendor_code") != code or row.get("session_date") != current
                            or row.get("adjustflag") != "3"):
                        unknown = "missing_or_invalid_identity"
                    elif row.get("vendor_trade_status") != "1" or row.get("observed_activity_blocked") is not False:
                        unknown = "halt_or_ambiguous_activity"
                    else:
                        try:
                            _price(row["open"])
                            _price(row["preclose"])
                        except (KeyError, ValueError, ArithmeticError):
                            unknown = "invalid_open_or_reference"
                else:
                    unknown = _row_issue(row, code, current)
                if not unknown and abs(_price(row["preclose"]) - previous) > Decimal("0.011"):
                    unknown = "reference_coordinate_changed"
                if unknown:
                    break
                if step < offset or field != "open":
                    previous = _price(row["close"])
        if unknown:
            outputs[name] = {"status": "unknown", "reason": unknown}
            continue
        start_day, last_day = days[i + first[0]], days[i + offset]
        a = _price(by_day[start_day][code][first[1]])
        b = _price(by_day[last_day][code][field])
        value = float(b / a - 1)
        bench_value = None
        try:
            if benchmark[start_day]["date"] != start_day or benchmark[last_day]["date"] != last_day:
                raise ValueError("Index identity")
            bench_value = float(_price(benchmark[last_day][field]) / _price(benchmark[start_day][first[1]]) - 1)
        except (KeyError, ValueError, ArithmeticError):
            pass
        outputs[name] = {"status": "complete", "gross": value, "benchmark": bench_value,
                         "index_excess": None if bench_value is None else value - bench_value}
    return outputs


def attach_peer_labels(labels: dict, match: dict, peer_labels: dict) -> dict:
    """Strict all-three matched outcomes; retain event and missing reasons separately."""
    out = {}
    for name, own in labels.items():
        reason, excess, control_mean = match["status"], None, None
        if own["status"] != "complete":
            reason = "event_unknown:" + own["reason"]
        elif match["status"] == "matched":
            peers = [peer_labels[p["code"]][name] for p in match["controls"]]
            bad = [p["reason"] for p in peers if p["status"] != "complete"]
            if bad:
                reason = "control_unknown:" + ",".join(sorted(set(bad)))
            else:
                control_mean = fmean(p["gross"] for p in peers)
                excess, reason = own["gross"] - control_mean, None
        out[name] = {**own, "peer_mean": control_mean, "peer_excess": excess, "peer_reason": reason}
    return out


def mean_interval(records: list[dict], metric: str, field: str, days: list[str]) -> list[float] | None:
    """Descriptive 20-session calendar-block bootstrap, preserving date clustering.

    Approximate dependence handling, not an independent-OOS significance test.
    Zero-event blocks remain in the calendar. No CI with fewer than 8 event blocks.
    """
    if not records:
        return None
    index = {d: i for i, d in enumerate(days)}
    totals = np.zeros((math.ceil(len(days) / 20), 2))
    for r in records:
        value = r["labels"][metric].get(field)
        if value is not None:
            block = index[r["date"]] // 20
            totals[block] += [value, 1]
    if np.count_nonzero(totals[:, 1]) < 8:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = totals[rng.integers(0, len(totals), (500, len(totals)))].sum(axis=1)
    means = sampled[sampled[:, 1] > 0, 0] / sampled[sampled[:, 1] > 0, 1]
    return [float(v) for v in np.quantile(means, [.025, .975])]


def summarize(records: list[dict], days: list[str], *, intervals: bool = True) -> dict:
    """Denominators and missingness accompany every metric and paired comparison."""
    out = {"events": len(records), "stocks": len({r["code"] for r in records}),
           "dates": len({r["date"] for r in records}), "metrics": {}}
    for name in METRICS:
        windows = [r["labels"][name] for r in records]
        vals = [w["gross"] for w in windows if w["status"] == "complete"]
        paired = [w for w in windows if w.get("peer_excess") is not None]
        idx = [w["index_excess"] for w in windows if w.get("index_excess") is not None]
        out["metrics"][name] = {
            "n": len(vals), "mean": fmean(vals) if vals else None, "median": median(vals) if vals else None,
            "positive_fraction": fmean(v > 0 for v in vals) if vals else None,
            "unknown": dict(Counter(w["reason"] for w in windows if w["status"] != "complete")),
            "index_n": len(idx), "index_excess_mean": fmean(idx) if idx else None,
            "paired_n": len(paired), "paired_event_mean": fmean(w["gross"] for w in paired) if paired else None,
            "paired_control_mean": fmean(w["peer_mean"] for w in paired) if paired else None,
            "paired_excess_mean": fmean(w["peer_excess"] for w in paired) if paired else None,
            "unpaired": dict(Counter(w["peer_reason"] for w in windows if w["peer_excess"] is None)),
            "paired_ci95": mean_interval(records, name, "peer_excess", days) if intervals else None,
        }
    # Use identical events for the same-day vs first-sell comparison, not two means
    # from differently censored samples. Positive close marks are not T+0 fills.
    comparable = [(r["labels"]["entry_to_same_day_close"], r["labels"][PRIMARY]) for r in records]
    comparable = [(a, b) for a, b in comparable if a["status"] == b["status"] == "complete"]
    early = [(a, b) for a, b in comparable if a["gross"] > 0]
    out["persistence"] = {"paired_time_n": len(comparable), "entry_close_positive": len(early),
        "still_positive_first_sell_open": sum(b["gross"] > 0 for _, b in early),
        "lost_positive_by_first_sell_open": sum(b["gross"] <= 0 for _, b in early),
        "same_day_mean": fmean(a["gross"] for a, _ in comparable) if comparable else None,
        "sell_open_mean": fmean(b["gross"] for _, b in comparable) if comparable else None}
    return out


def first_sell_mark(fill: dict, anchor_day: str, days: list[str], by_day: dict,
                    actions: set[tuple[str, str]], delistings: dict, benchmark: dict) -> dict:
    """Quote a shadow liquidation of an ARCHIVED fill, never change its actual exit.

    Reuse the original quantity, entry price and fees. Check the first permitted
    next-session open and prior-day volume. Failure stays unknown, no invented retry.
    """
    code, bought, qty = fill["code"], fill["date"], fill["quantity"]
    i = days.index(anchor_day)
    if i + 1 >= len(days) or bought != days[i + 1] or type(qty) is not int or qty <= 0:
        raise ValueError("Archived fill not on exact next session")
    labels = price_labels(code, anchor_day, days, by_day, actions, delistings, benchmark)
    first = labels[PRIMARY]
    out = {"code": code, "date": anchor_day, "entry_date": bought, "quantity": qty,
           "entry_price": fill["price"], "labels": labels, "status": "unknown", "reason": None,
           "net_mark_return": None, "not_original_exit": True}
    if first["status"] != "complete":
        return {**out, "reason": first["reason"]}
    sell_day = days[i + 2]
    out["earliest_sell_session"] = sell_day
    price, reason = checked_open(code, sell_day, "sell", by_day[sell_day].get(code))
    if reason:
        return {**out, "reason": reason}
    if prior_capacity(by_day[bought].get(code)) < qty:
        return {**out, "reason": "prior_volume_full_liquidation_blocked"}
    entry = _price(fill["price"])
    fee = historical_fee(bought, entry * qty, "buy")
    if fee != Decimal(str(fill["fee"])):
        raise ValueError("Archived buy fee mismatch")
    cost = entry * qty + fee
    sale_fee = historical_fee(sell_day, price * qty, "sell")
    net = (price * qty - sale_fee) / cost - 1
    return {**out, "status": "modeled_shadow_liquidation", "sell_price": str(price),
            "buy_fee": str(fee), "sell_fee": str(sale_fee), "net_mark_return": float(net)}
