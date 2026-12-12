"""Read-only, fixed-trade loss attribution for the frozen historical cohort.

Cost addbacks are idle cash on the ORIGINAL trade path, not counterfactual
backtests. Forward outcome labels are descriptive marks, not executable exits.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from statistics import mean, median

import pandas as pd

from qtrade.backtest.metrics import compute_metrics
from qtrade.strategies.research_reversal import reversal_ranking

D = Decimal
ZERO = D(0)


def _d(value: object) -> Decimal:
    result = D(str(value))
    if not result.is_finite():
        raise ValueError("non-finite attribution input")
    return result


def _equal(left: object, right: object, context: str) -> None:
    if abs(_d(left) - _d(right)) > D("0.000001"):
        raise ValueError(f"reconciliation failed: {context}: {left} != {right}")


def _plain(value: object) -> object:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def index_bars(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, dict]]:
    """Bounded raw historical index; reject duplicates and adjusted/future bars."""
    if not 1 <= len(frames) <= 100 or sum(len(f) for f in frames.values()) > 150000:
        raise ValueError("attribution row/symbol budget exceeded")
    by_day: dict[str, dict[str, dict]] = {}
    for code, frame in frames.items():
        if (len(frame) > 1500 or frame.session_date.duplicated().any()
                or not frame.session_date.is_monotonic_increasing
                or set(frame.adjustflag) != {"3"} or set(frame.vendor_code) != {code}
                or not frame.session_date.between("2020-01-01", "2024-12-31").all()):
            raise ValueError("invalid frozen historical frame")
        for row in frame.to_dict("records"):
            by_day.setdefault(row["session_date"], {})[code] = row
    return by_day


def fee_components(day: str, notional: Decimal, side: str, logged: Decimal) -> dict:
    """Split the FROZEN model fee, retaining its combined cent-rounding residual."""
    if not "2020-01-01" <= day <= "2024-12-31" or side not in {"buy", "sell"} or notional <= 0:
        raise ValueError("unsupported historical fee input")
    base = notional * D("0.0003")
    commission = max(D(5), base)
    stamp = notional * (D("0.001") if day < "2023-08-28" else D("0.0005")) if side == "sell" else ZERO
    transfer = notional * (D("0.00002") if day < "2022-04-29" else D("0.00001"))
    raw = commission + stamp + transfer
    _equal(raw.quantize(D("0.01"), rounding=ROUND_HALF_UP), logged, "fee schedule")
    return {"commission": commission, "stamp": stamp, "transfer": transfer,
            "rounding": logged - raw, "minimum_commission_extra": commission - base}


def attribute_trades(result: dict, by_day: dict[str, dict[str, dict]], events: list[dict]) -> dict:
    """Reconcile cash/claims/positions daily, then bridge net P&L to raw-open P&L."""
    snapshots = result["daily_accounts"]
    days = [s["date"] for s in snapshots]
    if (not days or days != sorted(set(days)) or result["performance"] is None
            or result["first_unknown_valuation_date"] is not None
            or any(s["net_assets"] is None or s["unknown_claims"] for s in snapshots)):
        raise ValueError("unknown valuation or invalid account dates; no attribution")
    initial = _d(result["performance"]["initial_equity"])
    event_map = {e["event_id"]: e for e in events}
    grouped: dict[str, list[dict]] = defaultdict(list)
    journal_days = [j["date"] for j in result["journal"]]
    if journal_days != sorted(journal_days) or not set(journal_days) <= set(days):
        raise ValueError("journal outside account timeline")
    for item in result["journal"]:
        grouped[item["date"]].append(item)
    cash, receivable = initial, ZERO
    quantity: dict[str, int] = defaultdict(int)
    active, claims, cycles = {}, {}, []
    costs = dict.fromkeys(("fees", "slippage", "tax_reserve"), ZERO)
    fees: dict[str, Decimal] = defaultdict(lambda: ZERO)
    fill_types: dict[str, dict] = {}
    fills, notionals, raw_notionals, minimum_count = 0, ZERO, ZERO, 0
    curves, years = [], {}
    for snapshot in snapshots:
        day = snapshot["date"]
        year = years.setdefault(day[:4], {"start_nav": initial if not curves else curves[-1]["net"],
                                         "costs_before": costs.copy()})
        for item in grouped[day]:
            code, kind = item["code"], item["kind"]
            if kind == "fill":
                side, qty = item["side"], item["quantity"]
                if type(qty) is not int or qty <= 0 or side not in {"buy", "sell"}:
                    raise ValueError("invalid fill")
                opened = _d(by_day[day][code]["open"])
                price, notional, fee = (_d(item[k]) for k in ("price", "notional", "fee"))
                if opened <= 0 or price <= 0:
                    raise ValueError("invalid open/fill price")
                _equal(price * qty, notional, "fill notional")
                parts = fee_components(day, notional, side, fee)
                for name, value in parts.items():
                    fees[name] += value
                minimum_count += int(parts["minimum_commission_extra"] > 0)
                reference = opened * qty
                slip = (notional - reference) * (1 if side == "buy" else -1)
                if side == "buy" and code not in active:
                    active[code] = len(cycles)
                    cycles.append({"code": code, "opened": day, "closed": None,
                                   **dict.fromkeys(("buy_reference", "sell_reference", "dividends", "fees",
                                                    "slippage", "tax_reserve", "ending_value"), ZERO)})
                if code not in active or (side == "sell" and qty > quantity[code]):
                    raise ValueError("sell without inventory")
                cycle = cycles[active[code]]
                fill_type = ("entry" if not quantity[code] else "increase") if side == "buy" else (
                    "exit" if qty == quantity[code] else "trim")
                bucket = fill_types.setdefault(fill_type, {"fills": 0, "notional": ZERO, "fees": ZERO, "slippage": ZERO})
                for key, value in (("fills", 1), ("notional", notional), ("fees", fee), ("slippage", slip)):
                    bucket[key] += value
                cycle["buy_reference" if side == "buy" else "sell_reference"] += reference
                cycle["fees"] += fee
                cycle["slippage"] += slip
                cash += -notional - fee if side == "buy" else notional - fee
                quantity[code] += qty if side == "buy" else -qty
                pending_shares = any(c["code"] == code and not c["issued"] and c["has_shares"] for c in claims.values())
                if side == "sell" and not quantity[code] and not pending_shares:
                    cycle["closed"] = day
                    del active[code]
                costs["fees"] += fee
                costs["slippage"] += slip
                fills += 1
                notionals += notional
                raw_notionals += reference
            elif kind == "record_entitlement":
                eid = item["event_id"]
                if eid in claims or code not in active:
                    raise ValueError("duplicate/orphan record entitlement")
                event = event_map[eid]
                if event["record_date"] != day or event["code"] != code:
                    raise ValueError("record date/security mismatch")
                _equal(quantity[code], item["quantity"], "record quantity")
                claims[eid] = {"code": code, "cycle": active[code], "issued": False, "paid": False,
                               "cash": ZERO, "has_shares": _d(event["share_multiplier"]) > 1}
            elif kind == "ex_entitlement":
                claim = claims[item["event_id"]]
                if claim["issued"] or _d(item["fractional_claim"]) != 0:
                    raise ValueError("duplicate or fractional entitlement cannot be attributed")
                claim["issued"] = True
                claim["cash"] = _d(item["cash_receivable"])
                cycle = cycles[claim["cycle"]]
                cycle["dividends"] += claim["cash"]
                tax = _d(item["tax_reserve"])
                cycle["tax_reserve"] += tax
                costs["tax_reserve"] += tax
                receivable += claim["cash"]
                quantity[code] += item["whole_shares"]
            elif kind == "dividend_paid":
                claim = claims[item["event_id"]]
                if claim["paid"] or not claim["issued"]:
                    raise ValueError("duplicate/unissued cash payment")
                _equal(claim["cash"], item["cash"], "dividend payment")
                claim["paid"] = True
                cash += claim["cash"]
                receivable -= claim["cash"]
            else:
                raise ValueError(f"unsupported journal kind: {kind}")
        expected_positions = {c: q for c, q in quantity.items() if q}
        if expected_positions != {p["code"]: p["quantity"] for p in snapshot["positions"]}:
            raise ValueError("position reconciliation failed")
        market = ZERO
        for position in snapshot["positions"]:
            value = _d(by_day[day][position["code"]]["close"]) * position["quantity"]
            _equal(value, position["value"], "position mark")
            market += value
        for key, value in (("cash", cash), ("receivables", receivable), ("market_value", market),
                           ("tax_reserve", costs["tax_reserve"]),
                           ("net_assets", cash + receivable + market - costs["tax_reserve"])):
            _equal(value, snapshot[key], f"{day} {key}")
        net = _d(snapshot["net_assets"])
        gross = net + sum(costs.values(), ZERO)
        curves.append({"date": day, "net": net, "add_fees": net + costs["fees"],
                       "add_fees_slippage": gross - costs["tax_reserve"], "gross": gross})
        year.update(end_nav=net, net_pnl=net - year["start_nav"],
                    **{k: costs[k] - year["costs_before"][k] for k in costs})
    for position in snapshots[-1]["positions"]:
        cycles[active[position["code"]]]["ending_value"] += _d(position["value"])
    indices = {day: i for i, day in enumerate(days)}
    for cycle in cycles:
        cycle["gross_pnl"] = cycle["sell_reference"] - cycle["buy_reference"] + cycle["dividends"] + cycle["ending_value"]
        cycle["net_pnl"] = cycle["gross_pnl"] - sum((cycle[k] for k in costs), ZERO)
        cycle["holding_sessions"] = indices[cycle["closed"] or days[-1]] - indices[cycle["opened"]]
    closed = [c for c in cycles if c["closed"]]
    if len(closed) != len(result["completed_trade_pnls"]) or fills != result["counts"]["fills"]:
        raise ValueError("cycle/fill count reconciliation failed")
    for cycle, original in zip(closed, result["completed_trade_pnls"], strict=True):
        _equal(cycle["net_pnl"], original, "closed cycle P&L")
    net_pnl = curves[-1]["net"] - initial
    _equal(sum((c["net_pnl"] for c in cycles), ZERO), net_pnl, "all cycle P&L")
    _equal(costs["fees"], result["fees"], "all fees")
    _equal(notionals, result["performance"]["raw"]["traded_notional"], "all turnover")
    for year in years.values():
        year.pop("costs_before")
        year["gross_pnl"] = year["net_pnl"] + sum((year[k] for k in costs), ZERO)
    names: dict[str, dict] = {}
    for cycle in cycles:
        bucket = names.setdefault(cycle["code"], dict.fromkeys(("gross_pnl", "net_pnl", *costs), ZERO))
        for key in bucket:
            bucket[key] += cycle[key]
    churn = [len(set(b["selected"]) - set(a["selected"])) / len(b["selected"])
             for a, b in zip(result["decisions"][:-1], result["decisions"][1:], strict=True) if b["selected"]]
    metrics = {}
    before = datetime.fromisoformat(days[0]) - timedelta(days=1)
    for key in ("net", "add_fees", "add_fees_slippage", "gross"):
        curve = [(before, initial)] + [(datetime.fromisoformat(c["date"]), c[key]) for c in curves]
        measured = asdict(compute_metrics(curve, risk_free=0.02))
        metrics[key] = {k: measured[k] for k in ("total_return", "annual_return", "max_drawdown",
                                                "annual_volatility", "sharpe", "sortino", "final_equity")}
    return _plain({"bridge": {"initial": initial, "net_pnl": net_pnl, **costs,
                              "gross_pnl": net_pnl + sum(costs.values(), ZERO),
                              "cost_share_of_net_loss": sum(costs.values(), ZERO) / -net_pnl if net_pnl < 0 else None},
                   "fee_components": dict(fees), "minimum_commission_fills": minimum_count,
                   "slippage_reference_5bp": raw_notionals * D("0.0005"),
                   "slippage_tick_rounding_difference": costs["slippage"] - raw_notionals * D("0.0005"),
                   "original_performance": result["performance"], "diagnostic_curve_metrics": metrics,
                   "curve_interpretation": "Same trades; costs added to idle cash. NOT a zero-cost rerun.",
                   "fill_types": fill_types, "mean_selected_name_replacement": mean(churn) if churn else None,
                   "closed_cycles": {"count": len(closed),
                                     "net_win_rate": mean(c["net_pnl"] > 0 for c in closed) if closed else None,
                                     "gross_win_rate": mean(c["gross_pnl"] > 0 for c in closed) if closed else None,
                                     "gross_positive_net_negative": sum(c["gross_pnl"] > 0 > c["net_pnl"] for c in closed),
                                     "median_holding_sessions": median(c["holding_sessions"] for c in closed) if closed else None},
                   "annual": years, "symbols": names, "cycles": cycles, "daily_bridges": curves,
                   "reconciliation": {"all_daily_accounts": len(days), "closed_cycles": len(closed),
                                      "all_cycle_pnl_matches_nav": True}})


def forward_mark(code: str, horizon: list[str], by_day: dict[str, dict[str, dict]],
                 events: list[dict], delistings: dict[str, str]) -> tuple[float | None, str | None]:
    """One hypothetical share, entry-open to horizon-close, actual record entitlements.

    Fractional shares here are ONLY continuous return labels. They are never fed
    to account execution. A missing/halted/delisted horizon is explicitly unknown.
    """
    if len(horizon) != 5 or horizon != sorted(set(horizon)):
        raise ValueError("expected five ordered sessions")
    rows = []
    for day in horizon:
        if code in delistings and day >= delistings[code]:
            return None, "delisted"
        row = by_day[day].get(code)
        if row is None:
            return None, "missing_bar"
        if row["vendor_trade_status"] != "1" or row["observed_activity_blocked"]:
            return None, "halt_or_ambiguous_activity"
        try:
            if _d(row["open"]) <= 0 or _d(row["close"]) <= 0:
                return None, "invalid_price"
        except (ValueError, ArithmeticError):
            return None, "invalid_price"
        rows.append(row)
    shares, cash, recorded = D(1), ZERO, {}
    for day in horizon:
        for event in events:
            eid = event["event_id"]
            if event["ex_date"] == day and eid in recorded:
                cash += recorded[eid] * _d(event["cash_per_share_before_tax"])
                shares += recorded[eid] * (_d(event["share_multiplier"]) - 1)
        for event in events:
            if event["record_date"] == day:
                recorded[event["event_id"]] = shares
    return float((shares * _d(rows[-1]["close"]) + cash) / _d(rows[0]["open"]) - 1), None


def diagnose_signal(result: dict, by_day: dict[str, dict[str, dict]],
                    events: list[dict], delistings: dict[str, str]) -> dict:
    """Fixed decision membership; complete-window paired labels, no survivor drop."""
    days = sorted(by_day)
    indices = {day: i for i, day in enumerate(days)}
    action_map = {(e["code"], e["ex_date"]): e for e in events}
    per_code: dict[str, list[dict]] = defaultdict(list)
    for event in events:
        per_code[event["code"]].append(event)
    windows = []
    for decision in result["decisions"]:
        day = decision["date"]
        i = indices[day]
        ranking = reversal_ranking([by_day[d] for d in days[max(0, i - 5):i + 1]], action_map)
        if [c for c, _ in ranking[:5]] != decision["selected"]:
            raise ValueError("original selection cannot be reproduced")
        for (code, score), (old_code, old_score) in zip(ranking[:5], decision["scores"], strict=True):
            if code != old_code or abs(score - old_score) > 1e-12:
                raise ValueError("original signal score mismatch")
        window = {"date": day, "eligible": len(ranking), "selected": decision["selected"]}
        windows.append(window)
        horizon = days[i + 1:i + 6]
        if len(horizon) != 5 or horizon[-1] > result["period"][1]:
            window["status"] = "period_boundary"
            continue
        labels, unknown = {}, {}
        for code, _ in ranking:
            value, reason = forward_mark(code, horizon, by_day, per_code[code], delistings)
            if reason:
                unknown[code] = reason
            else:
                labels[code] = value
        if unknown:
            window.update(status="incomplete_cross_section", unknown=unknown,
                          selected_unknown=sorted(set(unknown) & set(decision["selected"])))
            continue
        if len(ranking) <= len(decision["selected"]) or not decision["selected"]:
            window["status"] = "insufficient_peers"
            continue
        selected = mean(labels[c] for c in decision["selected"])
        peer = mean(labels.values())
        signal_rank = pd.Series([-score for _, score in ranking]).rank()
        label_rank = pd.Series([labels[c] for c, _ in ranking]).rank()
        ic = float(signal_rank.corr(label_rank)) if signal_rank.nunique() > 1 and label_rank.nunique() > 1 else None
        window.update(status="complete", horizon=horizon, selected_mean=selected, eligible_mean=peer,
                      selected_minus_eligible=selected - peer, rank_ic=ic)

    def aggregate(items: list[dict]) -> dict:
        complete = [w for w in items if w["status"] == "complete"]
        ics = [w["rank_ic"] for w in complete if w["rank_ic"] is not None]
        return {"counts": dict(Counter(w["status"] for w in items)), "paired_windows": len(complete),
                "selected_mean": mean(w["selected_mean"] for w in complete) if complete else None,
                "eligible_mean": mean(w["eligible_mean"] for w in complete) if complete else None,
                "selected_minus_eligible": mean(w["selected_minus_eligible"] for w in complete) if complete else None,
                "positive_excess_fraction": mean(w["selected_minus_eligible"] > 0 for w in complete) if complete else None,
                "rank_ic_mean": mean(ics) if ics else None, "rank_ic_windows": len(ics)}

    return {"summary": aggregate(windows),
            "annual": {year: aggregate([w for w in windows if w["date"].startswith(year)])
                       for year in sorted({w["date"][:4] for w in windows})},
            "interpretation": "Non-executable next-open to fifth-close gross mark; conditional complete-window peer comparison, not a compounded benchmark.",
            "windows": windows}
