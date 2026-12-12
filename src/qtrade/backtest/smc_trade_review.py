"""Read-only attribution of frozen, fill-only SMC runs; never generates orders.

Intraday exit slippage is measured against its logged trigger reference, not
the daily open. Cost addbacks keep the original quantities and are not reruns.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal

from qtrade.backtest.cohort_attribution import fee_components
from qtrade.execution.historical_account import number

D = Decimal
ZERO = D(0)


def _equal(actual: object, expected: object, name: str) -> None:
    if abs(number(actual) - number(expected)) > D("0.000001"):
        raise ValueError(f"SMC attribution mismatch: {name}")


def _plain(value: object) -> object:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def held_path(cycle: dict, days: list[str], by_day: dict, benchmark: dict) -> dict:
    """Descriptive path before the first sale; never use ambiguous exit-day extrema."""
    first_sale = cycle["exits"][0]["date"] if cycle["exits"] else None
    window = [d for d in days if d >= cycle["opened"] and (first_sale is None or d < first_sale)]
    note = "Completed held sessions before first sale; exit day excluded, not executable MFE/MAE or an exit rule"
    if not window:
        return {"status": "no_complete_held_sessions", "interpretation": note}
    rows = []
    last_close = None
    for day in window:
        row = by_day.get(day, {}).get(cycle["code"])
        if row is None or row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
            return {"status": "missing_or_halted_path", "date": day, "interpretation": note}
        if last_close is not None and abs(number(row["preclose"]) - last_close) > D("0.011"):
            return {"status": "price_coordinate_change", "date": day, "interpretation": note}
        low, high, last_close = (number(row[k]) for k in ("low", "high", "close"))
        if low <= 0 or not low <= last_close <= high:
            raise ValueError("invalid held path OHLC")
        rows.append(row)
    level = number(cycle["signal"].get("confirmation_high", cycle["signal"]["high5"]))
    below = [i for i, r in enumerate(rows) if number(r["close"]) < level]
    first_three = any(i < 3 for i in below)
    if not first_three and len(rows) < 3:
        first_three = None
    price = number(cycle["entry_price"])
    risk = price - number(cycle["signal"]["stop_reference"])
    if risk <= 0:
        raise ValueError("invalid original stop geometry")
    excess_high = max(ZERO, max(number(r["high"]) for r in rows) - price)
    excess_low = min(ZERO, min(number(r["low"]) for r in rows) - price)
    try:
        benchmark_mark = number(benchmark[window[-1]]["close"]) / number(benchmark[window[0]]["open"]) - 1
    except KeyError:
        benchmark_mark = None
    return {"status": "complete", "first": window[0], "last": window[-1], "sessions": len(window),
            "first_close_below_confirmation": window[below[0]] if below else None,
            "close_below_confirmation_within_first3": first_three,
            "max_high_gain_r": excess_high / risk, "max_low_loss_r": excess_low / risk,
            "benchmark_open_to_last_close": benchmark_mark,
            "interpretation": note, "forward_outcomes_used_for_decisions": False}


def attribute_run(result: dict, scans: list[dict], by_day: dict, benchmark: dict) -> dict:
    """Reconcile every day, then attribute cycles without changing any original fill.

    The frozen SMC runs have no booked corporate actions while holding. Reject
    rather than silently misattribute other journal types or unknown valuations.
    """
    snapshots = result["daily_accounts"]
    days = [s["date"] for s in snapshots]
    if (not days or days != sorted(set(days)) or len(days) > 1500
            or days[0] < "2020-01-01" or days[-1] > "2024-12-31"
            or result["performance"] is None or result["first_unknown_valuation_date"] is not None):
        raise ValueError("unsupported or unknown account timeline")
    journal = result["journal"]
    if len(journal) > 10000 or any(j["kind"] != "fill" for j in journal):
        raise ValueError("requires action-aware attribution; never ignore non-fill journal events")
    if [j["date"] for j in journal] != sorted(j["date"] for j in journal) or any(j["date"] not in days for j in journal):
        raise ValueError("invalid fill timeline")
    successful = [a for a in result["attempts"] if a["filled"]]
    if len(successful) != len(journal):
        raise ValueError("unmatched filled attempts")
    intents = [i for s in scans for i in s["signals"] if days[0] <= i["confirmed_on"] <= days[-1]]
    signal_map = {(i["code"], i["earliest_entry_session"]): i for i in intents}
    if len(signal_map) != len(intents):
        raise ValueError("ambiguous original intent")
    grouped = defaultdict(list)
    for fill, attempt in zip(journal, successful, strict=True):
        if any(fill[k] != attempt[k] for k in ("date", "code", "side")) or fill["quantity"] != attempt["filled"]:
            raise ValueError("attempt and fill identity/order mismatch")
        grouped[fill["date"]].append((fill, attempt))
    initial = number(result["performance"]["initial_equity"])
    cash, total_fee, total_slippage = initial, ZERO, ZERO
    active, cycles = {}, []
    component_totals = defaultdict(lambda: ZERO)
    for snapshot in snapshots:
        day = snapshot["date"]
        if snapshot["net_assets"] is None or snapshot["unknown_claims"] or snapshot["receivables"] or snapshot["tax_reserve"]:
            raise ValueError("unknown valuation or action claims require another attribution model")
        for fill, attempt in grouped[day]:
            code, side, qty = fill["code"], fill["side"], fill["quantity"]
            if type(qty) is not int or qty <= 0 or side not in {"buy", "sell"}:
                raise ValueError("invalid fill identity")
            price, fee, notional = (number(fill[k]) for k in ("price", "fee", "notional"))
            _equal(price * qty, notional, "fill notional")
            reference = number(by_day[day][code]["open"] if side == "buy" else attempt["reference"])
            if reference <= 0 or price <= 0 or attempt["phase"] not in {"open", "intraday"}:
                raise ValueError("invalid fill reference/phase")
            if attempt["phase"] == "open":
                _equal(reference, by_day[day][code]["open"], "opening reference")
            parts = fee_components(day, notional, side, fee)
            for name, value in parts.items():
                component_totals[name] += value
            slip = (price - reference) * qty * (1 if side == "buy" else -1)
            if side == "buy":
                if code in active or attempt["phase"] != "open":
                    raise ValueError("unexpected pyramiding or intraday entry")
                signal = signal_map.get((code, day))
                if signal is None or signal["confirmed_on"] >= day:
                    raise ValueError("missing causal entry signal")
                cycle = {"code": code, "opened": day, "closed": None, "signal": signal,
                         "entry_quantity": qty, "remaining": qty, "entry_price": price,
                         "entry_reference": reference, "buy_notional": notional, "sell_notional": ZERO,
                         "fees": ZERO, "slippage": ZERO, "exits": []}
                cycles.append(cycle)
                active[code] = cycle
                cash -= notional + fee
            else:
                if code not in active or active[code]["remaining"] < qty or active[code]["opened"] >= day:
                    raise ValueError("inventory/T+1 mismatch")
                cycle = active[code]
                cycle["remaining"] -= qty
                cycle["sell_notional"] += notional
                cycle["exits"].append({**fill, "phase": attempt["phase"], "exit_reason": attempt["exit"],
                                       "reference": reference, "slippage": slip})
                cash += notional - fee
                if not cycle["remaining"]:
                    cycle["closed"] = day
                    del active[code]
            cycle["fees"] += fee
            cycle["slippage"] += slip
            total_fee += fee
            total_slippage += slip
        positions = {p["code"]: p for p in snapshot["positions"]}
        if {c: v["remaining"] for c, v in active.items()} != {c: p["quantity"] for c, p in positions.items()}:
            raise ValueError("position mismatch")
        market = ZERO
        for code, position in positions.items():
            value = number(by_day[day][code]["close"]) * position["quantity"]
            _equal(value, position["value"], "position mark")
            market += value
        _equal(cash, snapshot["cash"], "daily cash")
        _equal(market, snapshot["market_value"], "daily market value")
        _equal(cash + market, snapshot["net_assets"], "daily NAV")
    for cycle in cycles:
        last = cycle["closed"] or days[-1]
        cycle["held_sessions"] = days.index(last) - days.index(cycle["opened"]) + 1
        cycle["ending_value"] = number(by_day[days[-1]][cycle["code"]]["close"]) * cycle["remaining"] if cycle["remaining"] else ZERO
        cycle["net_pnl"] = cycle["sell_notional"] + cycle["ending_value"] - cycle["buy_notional"] - cycle["fees"]
        cycle["fixed_path_before_fees_slippage"] = cycle["net_pnl"] + cycle["fees"] + cycle["slippage"]
        cycle["terminal_reason"] = cycle["exits"][-1]["exit_reason"] if cycle["closed"] else "open_at_period_end"
        cycle["stop_fraction_at_entry"] = 1 - number(cycle["signal"]["stop_reference"]) / cycle["entry_price"]
        cycle["path"] = held_path(cycle, days, by_day, benchmark)
    closed = [c for c in cycles if c["closed"]]
    net = number(snapshots[-1]["net_assets"]) - initial
    _equal(sum((c["net_pnl"] for c in cycles), ZERO), net, "cycle NAV bridge")
    _equal(total_fee, result["fees"], "fees")
    _equal(total_slippage, result["modeled_slippage"], "trigger-referenced slippage")
    _equal(net / initial, result["performance"]["total_return"], "total return")
    if len(closed) != result["counts"]["round_trips"]:
        raise ValueError("closed cycle count mismatch")
    if len(closed) != len(result["completed_trade_pnls"]):
        raise ValueError("closed PNL count mismatch")
    for computed, recorded in zip(closed, result["completed_trade_pnls"], strict=True):
        _equal(computed["net_pnl"], recorded, "closed cycle PNL")
    reasons = {}
    for reason in sorted({c["terminal_reason"] for c in cycles}):
        group = [c for c in cycles if c["terminal_reason"] == reason]
        reasons[reason] = {"cycles": len(group), "net_pnl": sum((c["net_pnl"] for c in group), ZERO)}
    return _plain({"period": result["period"], "cycles": cycles,
                   "bridge": {"net_pnl": net, "fees": total_fee, "slippage": total_slippage,
                              "fixed_path_before_fees_slippage": net + total_fee + total_slippage,
                              "cost_share_of_net_loss": (total_fee + total_slippage) / -net if net < 0 else None,
                              "interpretation": "Same fills and quantities; cost addback is idle cash, not a counterfactual rerun"},
                   "fee_components": dict(component_totals), "by_terminal_reason": reasons,
                   "closed": {"count": len(closed), "wins": sum(c["net_pnl"] > 0 for c in closed),
                              "gross_wins": sum(c["fixed_path_before_fees_slippage"] > 0 for c in closed),
                              "cost_flipped_losses": sum(c["fixed_path_before_fees_slippage"] > 0 > c["net_pnl"] for c in closed)},
                   "path_status_counts": dict(Counter(c["path"]["status"] for c in cycles)),
                   "daily_accounts_reconciled": len(days), "no_strategy_rerun": True})


def compare_setups(cycles: list[dict], v1_scans: list[dict], v1_result: dict) -> list[dict]:
    """Link by security+sweep date, never by similar-looking later price patterns."""
    signals = {(i["code"], i["sweep_date"]): i for s in v1_scans for i in s["signals"]}
    output = []
    for cycle in cycles:
        old = signals.get((cycle["code"], cycle["signal"]["sweep_date"]))
        attempts = [a for a in v1_result["attempts"] if old and a["code"] == old["code"]
                    and a["side"] == "buy" and a["date"] == old["earliest_entry_session"]]
        relation = "v1_no_signal_for_same_sweep" if old is None else (
            "v1_same_sweep_filled" if any(a["filled"] for a in attempts) else "v1_same_sweep_not_filled")
        output.append({"code": cycle["code"], "opened": cycle["opened"], "sweep_date": cycle["signal"]["sweep_date"],
                       "relation": relation, "v1_confirmed": old["confirmed_on"] if old else None,
                       "v2_confirmed": cycle["signal"]["confirmed_on"], "v1_attempts": attempts,
                       "v2_net_pnl": cycle["net_pnl"], "v2_closed": cycle["closed"],
                       "interpretation": "Descriptive setup link, not isolated causal PNL impact"})
    return output
