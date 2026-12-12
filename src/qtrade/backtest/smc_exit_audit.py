"""Read-only daily reference audit of action-free SMC holding paths.

Independent trigger/MA/state calculation, shared frozen market fill assumptions.
No broker, account mutations, alternative policies or production strategy hooks.
"""
from __future__ import annotations

from collections import deque
from decimal import ROUND_HALF_UP, Decimal

from qtrade.backtest.cohort_attribution import fee_components
from qtrade.risk.research_rules import buy_quantity, checked_open, sell_quantity
from qtrade.risk.smc_historical import checked_intraday_sell
from qtrade.strategies.smc_holding import HOLDING_RULES

D = Decimal


def _n(value: object) -> Decimal:
    result = D(str(value))
    if not result.is_finite():
        raise ValueError("nonfinite audit input")
    return result


def _prices(row: dict | None) -> tuple | None:
    if row is None or row.get("vendor_trade_status") != "1" or row.get("observed_activity_blocked") is not False:
        return None
    try:
        op, hi, lo, cl = (_n(row[k]) for k in ("open", "high", "low", "close"))
        if lo <= 0 or not lo <= min(op, cl) <= max(op, cl) <= hi:
            return None
        return op, hi, lo, cl
    except (KeyError, ValueError, ArithmeticError):
        return None


def _plain(value: object) -> object:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def audit_cycle(cycle: dict, result: dict, calendar: list[str], by_day: dict,
                events: list[dict], delistings: dict[str, str]) -> dict:
    """Compare a bounded closed main-board cycle against the frozen contract."""
    code, opened, closed = (cycle[k] for k in ("code", "opened", "closed"))
    if (not code.startswith(("sh.60", "sz.00")) or not closed
            or not 0 < len(calendar) <= 1500 or calendar != sorted(set(calendar))
            or not "2020-01-01" <= calendar[0] <= opened <= closed <= calendar[-1] <= "2024-12-31"
            or result["rules"] != HOLDING_RULES):
        raise ValueError("unsupported audit scope or changed holding rules")
    indices = {d: i for i, d in enumerate(calendar)}
    if opened not in indices or closed not in indices or indices[closed] - indices[opened] > 100:
        raise ValueError("cycle/calendar budget mismatch")
    signal = cycle["signal"]
    if (indices.get(signal["confirmed_on"], -2) + 1 != indices[opened]
            or signal["earliest_entry_session"] != opened):
        raise ValueError("noncausal entry")
    if code in delistings and delistings[code] <= closed:
        raise ValueError("delisted position needs action-aware audit")
    if any(e["code"] == code and (opened <= e["ex_date"] <= closed or opened <= e["record_date"] <= closed)
           for e in events):
        raise ValueError("held corporate action needs action-aware audit")
    snapshots = {s["date"]: s for s in result["daily_accounts"]}
    timeline = [d for d in calendar if opened <= d <= closed]
    if any(d not in snapshots or snapshots[d]["net_assets"] is None or snapshots[d]["unknown_claims"]
           or _n(snapshots[d]["cash"]) < 100 for d in timeline):
        raise ValueError("unknown account or fee affordability needs broader audit")
    cash = _n(result["performance"]["initial_equity"])
    for fill in result["journal"]:
        if fill["kind"] != "fill":
            raise ValueError("non-fill account cash flow needs broader audit")
        if opened <= fill["date"] <= closed and cash < 100:
            raise ValueError("intraday fee affordability needs broader audit")
        cash += (-1 if fill["side"] == "buy" else 1) * _n(fill["notional"]) - _n(fill["fee"])
    journal = [j for j in result["journal"] if j["code"] == code and opened <= j["date"] <= closed]
    if any(j["kind"] != "fill" for j in journal):
        raise ValueError("non-fill event needs action-aware audit")
    buys = [j for j in journal if j["side"] == "buy"]
    if len(buys) != 1 or buys[0]["date"] != opened or buys[0]["quantity"] != cycle["entry_quantity"]:
        raise ValueError("ambiguous entry/pyramiding")
    entry, stop = _n(buys[0]["price"]), _n(signal["stop_reference"])
    risk, initial = entry - stop, buys[0]["quantity"]
    if risk <= 0 or stop <= 0 or type(initial) is not int or initial <= 0 or initial % 100:
        raise ValueError("invalid risk geometry or quantity")
    targets = (entry + 2 * risk, entry + 3 * risk)
    half = initial // 200 * 100
    half_done = half == 0
    quantity, pending = 0, None
    closes, rows_out, findings = deque(maxlen=60), [], []
    previous = None
    action_dates = {e["ex_date"] for e in events if e["code"] == code}
    fees, gross, feeslip = D(0), D(0), D(0)
    first_sale = min(j["date"] for j in journal if j["side"] == "sell")

    for day in (d for d in calendar if d <= closed):
        row = by_day.get(day, {}).get(code)
        prices = _prices(row)
        coordinate_ok = (row is not None and previous is not None and _n(row["preclose"]) > 0
                         and _n(previous["close"]) > 0
                         and abs(_n(row["preclose"]) - _n(previous["close"])) <= D("0.011"))
        if day >= opened and row is not None and previous is not None and not coordinate_ok:
            raise ValueError("held coordinate change needs action-aware audit")
        if day in action_dates or prices is None or not coordinate_ok:
            closes.clear()
        if prices is not None:
            closes.append((day, prices[3]))
        ma = sum(v for _, v in closes) / 60 if len(closes) == 60 else None
        if day < opened:
            previous = row
            continue
        expected_decisions, expected_attempts, expected_fills = [], [], []
        start_pending = pending
        available = quantity
        prior_cap = (max(0, int(_n(previous["volume"]) * D("0.01")))
                     if previous is not None and previous.get("volume") is not None and _prices(previous) else 0)
        used = 0

        def request(reason: str, day: str = day, expected_decisions: list = expected_decisions) -> None:
            nonlocal pending
            if pending == reason:
                return
            if pending is None or pending == "target2" or reason == "stop":
                pending = reason
                expected_decisions.append({"date": day, "code": code, "exit": reason})

        def sell(phase: str, day: str = day, row: dict | None = row, prior_cap: int = prior_cap,
                 expected_fills: list = expected_fills, expected_attempts: list = expected_attempts) -> None:
            nonlocal quantity, half, half_done, pending, used
            reason = pending
            desired = min(quantity, half) if reason == "target2" else quantity
            reference = None
            if phase == "intraday":
                reference = min(_n(row["open"]), stop) if reason == "stop" else max(
                    _n(row["open"]), targets[0 if reason == "target2" else 1])
                price, failure = checked_intraday_sell(code, day, row, reference)
            else:
                price, failure = checked_open(code, day, "sell", row)
                if price is not None:
                    reference = _n(row["open"])
            cap, qty = max(0, prior_cap - used), 0
            if not failure:
                if day == opened:
                    failure = "T1_or_bonus_listing_lock"
                elif cap == 0:
                    failure = "prior_volume_limit"
                else:
                    qty = sell_quantity(code, desired, quantity, quantity, cap)
                    if qty == 0:
                        failure = "lot_or_prior_volume_limit"
            if qty:
                expected_fills.append({"date": day, "code": code, "side": "sell", "quantity": qty,
                                       "price": price, "reference": reference})
                quantity -= qty
                used += qty
                if reason == "target2":
                    half -= qty
                    if buy_quantity(code, half) == 0:
                        half_done, pending = True, None
                elif quantity == 0:
                    pending = None
            expected_attempts.append({"date": day, "phase": phase, "code": code, "side": "sell",
                "exit": reason, "desired": desired, "filled": qty, "reason": failure, "reference": reference,
                "status": "rejected" if not qty else "filled" if qty == desired else "partial"})

        if pending == "target2" and row is not None and _n(row["open"]) <= stop:
            request("stop")
        if pending:
            sell("open")
        unfinished_retry = pending is not None
        if day == opened:
            price, failure = checked_open(code, day, "buy", row)
            if failure or price != entry or initial > prior_cap:
                findings.append({"date": day, "check": "entry_price_or_capacity", "failure": failure})
            quantity, used = initial, initial
            expected_attempts.append({"date": day, "phase": "open", "code": code, "side": "buy",
                                      "filled": initial, "reason": None, "status": "filled"})
            expected_fills.append({"date": day, "code": code, "side": "buy", "quantity": initial,
                                   "price": entry, "reference": _n(row["open"])})
        intraday_held = quantity > 0
        touches = None
        if prices is not None and intraday_held:
            touches = {"stop": prices[2] <= stop, "target2": prices[1] >= targets[0], "target3": prices[1] >= targets[1]}
            trigger = ("stop" if touches["stop"] else "target2" if not half_done and touches["target2"]
                       else "target3" if touches["target3"] else None)
            if trigger:
                request(trigger)
            if pending and not unfinished_retry:
                sell("intraday")
                if quantity and pending is None and touches["target3"]:
                    request("target3")
                    sell("intraday")
        holding_sessions = indices[day] - indices[opened] + 1
        if quantity:
            if holding_sessions >= 20:
                request("time20")
            elif ma is not None and prices is not None and prices[3] < ma:
                request("ma60")
        actual_decisions = [a for a in result["exit_decisions"] if a["code"] == code and a["date"] == day]
        actual_attempts = [dict(a) for a in result["attempts"] if a["code"] == code and a["date"] == day]
        for a in actual_attempts:
            if a.get("reference") is not None:
                a["reference"] = _n(a["reference"])
        for name, actual, expected in (("decisions", actual_decisions, expected_decisions),
                                        ("attempts", actual_attempts, expected_attempts)):
            if actual != expected:
                findings.append({"date": day, "check": name, "expected": expected, "actual": actual})
        fills = [j for j in journal if j["date"] == day]
        if len(fills) != len(expected_fills):
            findings.append({"date": day, "check": "fill_count"})
        else:
            for actual, expected in zip(fills, expected_fills, strict=True):
                if (any(actual[k] != expected[k] for k in ("date", "code", "side", "quantity"))
                        or _n(actual["price"]) != expected["price"]):
                    findings.append({"date": day, "check": "fill_price_quantity_or_timing"})
                sign = 1 if expected["side"] == "buy" else -1
                rounded = (expected["reference"] * (1 + D(sign) * D("0.0005"))).quantize(D("0.01"), rounding=ROUND_HALF_UP)
                if expected["price"] != rounded or _n(actual["notional"]) != _n(actual["price"]) * actual["quantity"]:
                    findings.append({"date": day, "check": "slippage_or_notional"})
                fee_components(day, _n(actual["notional"]), actual["side"], _n(actual["fee"]))
                fees += _n(actual["fee"])
                gross -= sign * _n(actual["notional"])
                feeslip += sign * (_n(actual["price"]) - expected["reference"]) * actual["quantity"]
        positions = [p for p in snapshots[day]["positions"] if p["code"] == code]
        if sum(p["quantity"] for p in positions) != quantity:
            findings.append({"date": day, "check": "closing_inventory"})
        full_held_day = day < first_sale and prices is not None
        rows_out.append({"date": day, "holding_session": holding_sessions,
            "ohlc": prices, "ma60": ma, "ma_observations": len(closes),
            "ma_window_start": closes[0][0] if len(closes) == 60 else None,
            "close_below_ma": prices[3] < ma if ma is not None and prices else None,
            "pending_at_open": start_pending, "pending_at_close": pending,
            "t1_available_at_open": available, "prior_volume_capacity": prior_cap,
            "intraday_position_present": intraday_held, "touches_while_held": touches,
            "expected_decisions": expected_decisions, "actual_decisions": actual_decisions,
            "expected_attempts": expected_attempts, "actual_attempts": actual_attempts,
            "closing_quantity": quantity,
            "complete_held_day": full_held_day,
            "held_high_r": (prices[1] - entry) / risk if full_held_day else None,
            "gross_close_mark_cny": initial * (prices[3] - entry) if full_held_day else None})
        previous = row
        if findings:
            break
    if not findings and (quantity or abs(gross - fees - _n(cycle["net_pnl"])) > D("0.000001")):
        findings.append({"date": closed, "check": "closed_quantity_or_pnl"})
    held = [r for r in rows_out if r["complete_held_day"]]
    peak = max(held, key=lambda r: r["gross_close_mark_cny"]) if held else None
    return _plain({"code": code, "opened": opened, "closed": closed,
        "status": "mismatch" if findings else "verified_under_frozen_model", "findings": findings,
        "entry_price": entry, "entry_quantity": initial, "stop": stop, "risk_per_share": risk,
        "target2": targets[0], "target3": targets[1],
        "target2_gain_fraction": targets[0] / entry - 1,
        "max_held_high_r": max(r["held_high_r"] for r in held) if held else None,
        "peak_close": {k: peak[k] for k in ("date", "gross_close_mark_cny")} if peak else None,
        "gross_fill_pnl": gross, "fees": fees, "slippage": feeslip, "net_pnl": gross - fees,
        "daily": rows_out, "interpretation": "no_rule_changes_shared_fill_guards_not_exchange_execution_proof"})
