"""Exploratory attribution of archived fills, grouped once at entry, not a new portfolio."""

from __future__ import annotations

import json
from collections import defaultdict
from decimal import Decimal as D
from hashlib import sha256

from qtrade.backtest.amihud_attribution import controls
from qtrade.data.research_swing_prefix import stock_prefix
from scripts.study_amihud_sources import PRICES, ROOT, saved


def audit(ledger: dict, panel: dict, history: dict, result: dict) -> dict:
    calendar = [m["date"] for m in ledger["marks"]]
    index = {c: {r["session_date"]: i for i, r in enumerate(seq)} for c, seq in history.items()}
    low = {}
    for p in result["periods"]:
        d = p["date"]
        amount = {}
        for c in panel[d]["labels"]:
            end = index[c][d] + 1
            amount[c] = -controls(history[c][end - 60 : end])["low_amount"]
        low[d] = set(sorted(amount, key=lambda c: (amount[c], c))[:10])
        if len(low[d].intersection(ledger["schedule"][d])) != p["stats"]["low_amount"]["overlap"]:
            raise ValueError("Top-ten membership mismatch")
    active, cycles = {}, []
    exposure = defaultdict(D)
    next_mark = 0

    def mark_until(end: int) -> None:
        nonlocal next_mark
        for mark in ledger["marks"][next_mark:end]:
            mv = D(0)
            for c, lot in active.items():
                value = lot["shares"] * D(str(history[c][index[c][mark["date"]]]["close"]))
                exposure[lot["group"]] += value
                mv += value
            if mv != D(str(mark["market_value"])):
                raise ValueError("Daily exposure mismatch")
        next_mark = end

    for e in ledger["journal"]:
        c = e["code"]
        i = calendar.index(e["date"])
        mark_until(i)
        if e["kind"] == "fill":
            value, fee = D(e["notional"]), D(e["fee"])
            if e["side"] == "buy":
                if not i or c in active or c not in ledger["schedule"][calendar[i - 1]]:
                    raise ValueError("Unexpected entry")
                group = "both" if c in low[calendar[i - 1]] else "only_amihud"
                active[c] = dict(
                    code=c,
                    group=group,
                    bought=value,
                    pnl=-value - fee,
                    shares=e["quantity"],
                    start=i,
                    end=None,
                )
                cycles.append(active[c])
            elif e["side"] == "sell":
                x = active[c]
                if x["shares"] < e["quantity"] or i <= x["start"]:
                    raise ValueError("Invalid sale")
                x["shares"] -= e["quantity"]
                x["pnl"] += value - fee
                if not x["shares"]:
                    x["end"] = i
                    del active[c]
            else:
                raise ValueError("Unknown side")
        elif e["kind"] == "ex_entitlement":
            active[c]["shares"] += e["whole_shares"]
            active[c]["pnl"] += D(e["cash_receivable"]) - D(e["tax_reserve"])
        elif e["kind"] not in ("record_entitlement", "dividend_paid"):
            raise ValueError("Unknown event")
    mark_until(len(calendar))
    for c, x in active.items():
        x["pnl"] += x["shares"] * D(str(history[c][index[c][calendar[-1]]]["close"]))
    by_code = defaultdict(D)
    for x in cycles:
        by_code[x["code"]] += x["pnl"]
    if by_code != {c: D(str(v)) for c, v in result["contribution"].items()}:
        raise ValueError("Cash-flow attribution mismatch")
    groups = {}
    for g in ("both", "only_amihud"):
        part = [x for x in cycles if x["group"] == g]
        done = [x for x in part if x["end"] is not None]
        groups[g] = {
            "entries": len(part),
            "symbols": len({x["code"] for x in part}),
            "bought": sum(x["bought"] for x in part),
            "closed": len(done),
            "wins": sum(x["pnl"] > 0 for x in done),
            "closed_net": sum(x["pnl"] for x in done),
            "marked_net": sum(x["pnl"] for x in part),
            "position_days": sum((x["end"] or len(calendar)) - x["start"] for x in part),
            "market_value_days": exposure[g],
        }
    return groups


def main() -> None:
    out = ROOT / "data/research/amihud_sources_v1"
    hashes = json.loads((out / "protocol.json").read_text())["prefix_sha256"]
    history = {}
    for c, digest in hashes.items():
        history[c] = stock_prefix(sorted(PRICES.glob(c + ".*.json.gz"))[0], c)
        if sha256(json.dumps(history[c], allow_nan=False).encode()).hexdigest() != digest:
            raise ValueError("Input changed")
    for stage in ("train", "validation"):
        _, panel, account, _ = saved(stage)
        result = json.loads((out / f"{stage}.json").read_text())
        print(stage, json.dumps(audit(account, panel, history, result), default=str))


if __name__ == "__main__":
    main()
