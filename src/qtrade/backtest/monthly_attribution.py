"""Read-only attribution of archived fills/marks. No signals, pricing, or broker imports."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from decimal import Decimal

D = Decimal
ZERO = D(0)


def number(value: object) -> Decimal:
    result = D(str(value))
    if not result.is_finite():
        raise ValueError("Non-finite archived amount")
    return result


def equal(left: object, right: object, label: str) -> None:
    if abs(number(left) - number(right)) > D("0.000001"):
        raise ValueError(f"Reconciliation failed: {label}: {left} != {right}")


def _group(peak: dict | None, invested: Decimal) -> str:
    if peak is None:
        return "unobserved"
    if peak["pnl"] <= 0:
        return "no_positive"
    return "positive_below_5pct" if peak["pnl"] < invested * D(".05") else "positive_at_least_5pct"


def _exit_detail(cycle: dict, archive: dict, calendar: dict[str, int]) -> dict:
    code, opened, closed = cycle["code"], cycle["opened"], cycle["closed"]
    end = closed or archive["period"][1]
    decisions = [d for d in archive["decisions"] if opened <= d["date"] <= end]
    pending = [d["pending_exits"][code] for d in decisions if code in d["pending_exits"]]
    dates = {p["date"] for p in pending}
    if len(dates) > 1:
        raise ValueError("Exit intent changed within one cycle")
    trigger = next(iter(dates), None)
    attempts = [a for a in archive["attempts"]
                if a["code"] == code and a["side"] == "sell" and opened <= a["date"] <= end]
    if attempts and (trigger is None or any(a["signal_date"] != trigger for a in attempts)):
        raise ValueError("Sell attempt without archived matching intent")
    if closed and (not attempts or attempts[-1]["date"] != closed):
        raise ValueError("Closed cycle has no final sell attempt")
    reviews = {r["date"]: r for r in archive["month_reviews"]}
    if trigger and (trigger not in reviews or code not in reviews[trigger]["pending_exits"]):
        raise ValueError("Exit missing from month-end review")
    points = {p["date"]: p for p in cycle["points"]}
    peak = cycle["peak"]
    row = {"code": code, "opened": opened, "closed": closed, "trigger": trigger,
           "status": "closed" if closed else ("pending_at_boundary" if trigger else "open_no_exit"),
           "first_attempt": attempts[0]["date"] if attempts else None,
           "attempts": len(attempts), "failed_attempts": sum(not a["filled"] for a in attempts),
           "partial_attempts": sum(bool(a["filled"] and a["remaining"]) for a in attempts),
           "rejection_reasons": dict(Counter(a["reason"] for a in attempts if a["reason"])),
           "first_attempt_session_lag": calendar[attempts[0]["date"]] - calendar[trigger] if attempts else None,
           "first_review_after_peak": None, "retained_reviews_after_peak": 0,
           "decomposition": None, "decomposition_status": "not_positive_peak_closed_loss"}
    if not (closed and peak and peak["pnl"] > 0 and cycle["net_pnl"] < 0):
        return row
    if peak["date"] > trigger:
        row["decomposition_status"] = "peak_after_exit_signal"
        return row
    between = sorted(d for d in reviews if peak["date"] <= d <= trigger)
    first = between[0]
    if any(d not in points for d in (first, trigger, attempts[0]["date"], closed)):
        raise ValueError("Missing archived mark for exit attribution")
    row["first_review_after_peak"] = first
    row["retained_reviews_after_peak"] = sum(
        code in {item[0] for item in reviews[d]["selected"]} for d in between if d < trigger)
    peak_pnl = peak["pnl"]
    review_pnl, trigger_pnl = points[first]["pnl"], points[trigger]["pnl"]
    attempted_pnl, closed_pnl = points[attempts[0]["date"]]["pnl"], points[closed]["pnl"]
    parts = {"peak_to_first_review": peak_pnl - review_pnl,
             "first_review_to_exit_signal": review_pnl - trigger_pnl,
             "exit_signal_to_first_attempt": trigger_pnl - attempted_pnl,
             "first_attempt_to_close": attempted_pnl - closed_pnl,
             "post_close_entitlements": closed_pnl - cycle["net_pnl"]}
    equal(sum(parts.values()), peak_pnl - cycle["net_pnl"], "exit decomposition")
    row.update(decomposition=parts, decomposition_status="reconciled")
    return row


def attribute(archive: dict, check_budget: Callable[[], None] = lambda: None) -> dict:
    """Aggregate frozen observations and reconcile every day; never create new trades."""
    if archive["schema"] != "monthly_momentum_accounting_v1":
        raise ValueError("Unsupported archive schema")
    start, end = archive["period"]
    if not "2020-01-01" <= start <= end <= "2024-12-31":
        raise ValueError("Forbidden period")
    daily = archive["daily_accounts"]
    dates = [p["date"] for p in daily]
    if not 1 <= len(dates) <= 600 or dates != sorted(set(dates)) or (dates[0], dates[-1]) != (start, end):
        raise ValueError("Invalid daily archive coverage")
    for key in ("journal", "decisions", "attempts", "month_reviews"):
        rows = archive[key]
        ds = [r["date"] for r in rows]
        if ds != sorted(ds) or any(d not in dates for d in ds):
            raise ValueError(f"Invalid dated archive: {key}")
    if [d["date"] for d in archive["decisions"]] != dates:
        raise ValueError("Missing daily decisions")
    sell_fills = Counter((j["date"], j["code"], j["quantity"]) for j in archive["journal"]
                         if j["kind"] == "fill" and j["side"] == "sell")
    sell_attempts = Counter((a["date"], a["code"], a["filled"]) for a in archive["attempts"]
                            if a["side"] == "sell" and a["filled"])
    if sell_fills != sell_attempts:
        raise ValueError("Sell attempts disagree with actual fills")
    if archive["first_unknown_valuation_date"] or archive["performance"] is None:
        raise ValueError("Unknown account valuation")
    completed = {(c["code"], c["opened"]): c for c in archive["completed_cycles"]}
    if len(completed) != len(archive["completed_cycles"]):
        raise ValueError("Duplicate completed cycles")
    buys = [j for j in archive["journal"] if j["kind"] == "fill" and j["side"] == "buy"]
    if not 1 <= len(buys) <= 100:
        raise ValueError("Cycle budget exceeded")
    cycles, by_code = [], defaultdict(list)
    for buy in buys:
        code, opened = buy["code"], buy["date"]
        closed = completed.get((code, opened), {}).get("closed")
        if closed and (closed not in dates or closed < opened):
            raise ValueError("Invalid close date")
        if by_code[code] and (not by_code[code][-1]["closed"] or by_code[code][-1]["closed"] >= opened):
            raise ValueError("Unsupported same-cycle add or overlapping cycles")
        c = {"code": code, "opened": opened, "closed": closed,
             "buys": ZERO, "sells": ZERO, "dividends": ZERO, "tax_reserve": ZERO,
             "quantity": 0, "points": []}
        cycles.append(c)
        by_code[code].append(c)

    def owner(code: str, day: str) -> dict:
        found = [c for c in by_code[code] if c["opened"] <= day <= (c["closed"] or end)]
        if len(found) != 1:
            raise ValueError("Ambiguous archived cycle owner")
        return found[0]

    journal_by_day = defaultdict(list)
    for j in archive["journal"]:
        journal_by_day[j["date"]].append(j)
    claims = {}
    initial = number(archive["performance"]["initial_equity"])
    for snapshot in daily:
        check_budget()
        day = snapshot["date"]
        if snapshot["unknown_claims"] or snapshot["net_assets"] is None:
            raise ValueError("Unknown marked position")
        for j in journal_by_day[day]:
            kind = j["kind"]
            if kind == "fill":
                c = owner(j["code"], day)
                qty = j["quantity"]
                if type(qty) is not int or qty <= 0 or j["side"] not in {"buy", "sell"}:
                    raise ValueError("Invalid archived fill")
                equal(number(j["price"]) * qty, j["notional"], "fill notional")
                if j["side"] == "buy":
                    c["buys"] += number(j["notional"]) + number(j["fee"])
                    c["quantity"] += qty
                else:
                    c["sells"] += number(j["notional"]) - number(j["fee"])
                    c["quantity"] -= qty
                if c["quantity"] < 0:
                    raise ValueError("Negative archived position")
            elif kind == "record_entitlement":
                if j["event_id"] in claims:
                    raise ValueError("Duplicate entitlement record")
                c = owner(j["code"], day)
                equal(c["quantity"], j["quantity"], "record quantity")
                claims[j["event_id"]] = {"owner": c, "issued": False, "paid": False,
                                         "cash": ZERO, "quantity": j["quantity"]}
            elif kind == "ex_entitlement":
                claim = claims[j["event_id"]]
                c = claim["owner"]
                if claim["issued"] or number(j["fractional_claim"]) != 0 or c["code"] != j["code"]:
                    raise ValueError("Duplicate or ambiguous entitlement")
                equal(claim["quantity"], j["recorded_quantity"], "ex quantity")
                claim.update(issued=True, cash=number(j["cash_receivable"]))
                c["dividends"] += claim["cash"]
                c["tax_reserve"] += number(j["tax_reserve"])
                c["quantity"] += j["whole_shares"]
            elif kind == "dividend_paid":
                claim = claims[j["event_id"]]
                if not claim["issued"] or claim["paid"] or claim["owner"]["code"] != j["code"]:
                    raise ValueError("Invalid dividend payment")
                equal(claim["cash"], j["cash"], "paid dividend")
                claim["paid"] = True
            else:
                raise ValueError(f"Unsupported journal kind: {kind}")
        positions = {p["code"]: p for p in snapshot["positions"]}
        if len(positions) != len(snapshot["positions"]):
            raise ValueError("Duplicate marked position")
        expected_qty = defaultdict(int)
        for c in cycles:
            expected_qty[c["code"]] += c["quantity"]
        if {k: v for k, v in expected_qty.items() if v} != {k: v["quantity"] for k, v in positions.items()}:
            raise ValueError("Archived quantity mismatch")
        market = sum((number(p["value"]) for p in positions.values()), ZERO)
        equal(market, snapshot["market_value"], "market value")
        equal(sum((c["tax_reserve"] for c in cycles), ZERO), snapshot["tax_reserve"], "tax reserve")
        equal(sum((c["cash"] for c in claims.values() if c["issued"] and not c["paid"]), ZERO),
              snapshot["receivables"], "receivables")
        net_total = ZERO
        for c in cycles:
            if c["opened"] > day:
                continue
            pos = positions.get(c["code"]) if c["quantity"] else None
            marked = number(pos["value"]) if pos else ZERO
            pnl = c["sells"] + c["dividends"] - c["buys"] - c["tax_reserve"] + marked
            net_total += pnl
            c["net_pnl"] = pnl
            if day <= (c["closed"] or end):
                observable = bool(pos and pos["sellable"] == pos["quantity"] and day > c["opened"]
                                  and c["code"] not in snapshot["indicative_halted_marks"]
                                  and pos["status"] == "marked")
                c["points"].append({"date": day, "pnl": pnl, "value": marked,
                                    "quantity": c["quantity"], "observable": observable})
        equal(net_total, number(snapshot["net_assets"]) - initial, f"daily net assets {day}")
        equal(number(snapshot["cash"]) + number(snapshot["receivables"]) + market
              - number(snapshot["tax_reserve"]), snapshot["net_assets"], "account components")
    calendar = {day: i for i, day in enumerate(dates)}
    for c in cycles:
        if c["closed"]:
            original = completed[(c["code"], c["opened"])]
            for key in ("buys", "sells", "dividends", "tax_reserve"):
                equal(c[key], original[key], f"completed {key}")
            equal(c["quantity"], 0, "closed quantity")
        marks = [p for p in c["points"] if p["quantity"] > 0]
        observable = [p for p in marks if p["observable"]]
        c["peak"] = max(observable, key=lambda p: p["pnl"], default=None)
        c["all_marks_peak"] = max(marks, key=lambda p: p["pnl"], default=None)
        c["peak_return_on_initial_cost"] = c["peak"]["pnl"] / c["buys"] if c["peak"] else None
        c["profit_group"] = _group(c["peak"], c["buys"])
        c["peak_to_end_pnl_change"] = c["peak"]["pnl"] - c["net_pnl"] if c["peak"] else None
        c["exit"] = _exit_detail(c, archive, calendar)
    actual_closed = [c for c in cycles if c["closed"]]
    if len(actual_closed) != len(completed) or len(cycles) - len(actual_closed) != archive["open_cycles"]:
        raise ValueError("Cycle count mismatch")
    if sorted(c["net_pnl"] for c in actual_closed) != sorted(number(p) for p in archive["completed_trade_pnls"]):
        raise ValueError("Completed net PNL mismatch")
    equal(sum((c["net_pnl"] for c in cycles), ZERO),
          number(archive["performance"]["final_equity"]) - initial, "final equity")
    symbols = []
    for code, cs in by_code.items():
        closed_pnl = sum((c["net_pnl"] for c in cs if c["closed"]), ZERO)
        open_pnl = sum((c["net_pnl"] for c in cs if not c["closed"]), ZERO)
        symbols.append({"code": code, "closed_cycles": sum(bool(c["closed"]) for c in cs),
                        "open_cycles": sum(not c["closed"] for c in cs),
                        "closed_pnl": closed_pnl, "open_pnl": open_pnl, "net_pnl": closed_pnl + open_pnl})
    symbols.sort(key=lambda r: (-r["net_pnl"], r["code"]))
    positive_symbols = [s["net_pnl"] for s in symbols if s["net_pnl"] > 0]
    losses = [c for c in actual_closed if c["net_pnl"] < 0]
    groups = []
    for group in ("no_positive", "positive_below_5pct", "positive_at_least_5pct", "unobserved"):
        cs = [c for c in losses if c["profit_group"] == group]
        groups.append({"group": group, "cycles": len(cs), "net_pnl": sum((c["net_pnl"] for c in cs), ZERO),
                       "positive_peak_sum": sum((max(ZERO, c["peak"]["pnl"]) for c in cs if c["peak"]), ZERO),
                       "peak_to_end_change_sum": sum((c["peak_to_end_pnl_change"] for c in cs if c["peak"]), ZERO)})
    parts = defaultdict(lambda: ZERO)
    for c in cycles:
        for key, value in (c["exit"]["decomposition"] or {}).items():
            parts[key] += value
    return {"period": archive["period"], "symbols": symbols, "cycles": cycles,
            "summary": {"account_pnl": sum((c["net_pnl"] for c in cycles), ZERO),
                        "closed_pnl": sum((c["net_pnl"] for c in actual_closed), ZERO),
                        "open_pnl": sum((c["net_pnl"] for c in cycles if not c["closed"]), ZERO),
                        "closed_cycles": len(actual_closed), "open_cycles": archive["open_cycles"],
                        "top_three_positive_symbol_share": (sum(positive_symbols[:3]) / sum(positive_symbols)
                                                            if positive_symbols else None),
                        "positive_symbol_pnl_sum": sum(positive_symbols, ZERO),
                        "loss_groups": groups, "exit_decomposition": dict(parts),
                        "failed_sell_attempts": sum(c["exit"]["failed_attempts"] for c in cycles),
                        "partial_sell_attempts": sum(c["exit"]["partial_attempts"] for c in cycles),
                        "daily_reconciliations": len(dates), "closed_reconciliations": len(actual_closed)}}


def json_ready(value: object) -> object:
    """Use decimal strings for exact money rather than binary-float serialization."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    return value
