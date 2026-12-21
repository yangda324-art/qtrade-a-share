"""Offline attribution on the two saved research panels, plus a 2023 runoff check."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import defaultdict
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_persistence import checked, limits, usage

PLAN = ROOT / "research/amihud_sources_v1/PLAN.md"
PIN = "871823ab1d48c8b8384e0bf8caead334338d2318f6741f903a9e5a63d6b4e445"
SOURCES = {
    "train": (
        "ashare_swing_v3",
        "c4970df0a5a608eb930432223ed7e9a629b252fbd4e52328b116c8914551271e",
    ),
    "validation": (
        "ashare_swing_followup_v1",
        "27f95aae1c1753506e98c01e3fbf11e76e7b8b1b5849c1773e2e96deb2f99464",
    ),
}
PRICES = ROOT / "research/short_term_reversal_v2/bundle_2026-11-05_retry1/prices"


def saved(name: str) -> tuple:
    folder, digest = SOURCES[name]
    path = ROOT / "data/research" / folder
    result = json.loads(checked(path / f"{name}.json", digest))

    def get(key: str) -> dict:
        raw = checked(path / f"{name}_{key}.json.gz", result["sha256"][key])
        return json.loads(gzip.decompress(raw))

    return (
        result["arms"]["illiquidity"]["periods"],
        get("observations"),
        get("illiquidity"),
        get("baseline"),
    )


def positions(ledger: dict, tape: dict, day: str) -> tuple[dict, dict, dict]:
    """Reconstruct security-level net cash flows including receivables and reserves."""
    shares, flows = defaultdict(int), defaultdict(D)
    for e in ledger["journal"]:
        if e["date"] > day:
            break
        c = e["code"]
        if e["kind"] == "fill":
            side = 1 if e["side"] == "buy" else -1
            shares[c] += side * e["quantity"]
            flows[c] -= side * D(e["notional"]) + D(e["fee"])
        elif e["kind"] == "ex_entitlement":
            shares[c] += e["whole_shares"]
            flows[c] += D(e["cash_receivable"]) - D(e["tax_reserve"])
    held = {c: q for c, q in shares.items() if q}
    mark = next(m for m in ledger["marks"] if m["date"] == day)
    market = D(0)
    for c, q in held.items():
        value = q * D(str(tape[day][c]["close"]))
        flows[c] += value
        market += value
    if market != D(str(mark["market_value"])) or sum(flows.values()) + 3500000 != D(
        str(mark["net_assets"])
    ):
        raise ValueError("Attribution does not reconcile to archived account")
    return held, mark, dict(sorted(flows.items(), key=lambda kv: -kv[1]))


def runoff(ledger: dict, tape: dict, eligible: set[str]) -> dict:
    """Only the last liquidation leg is new. Do not replay preceding trades."""
    from qtrade.backtest.swing_runoff import reserve_exit
    from qtrade.execution.historical_account import Lot
    from qtrade.execution.historical_swing import SwingAccount
    from qtrade.risk.research_rules import checked_open, sell_quantity

    dates = [m["date"] for m in ledger["marks"]]
    schedule = reserve_exit(dates, ledger["schedule"])
    signal = max(schedule)
    held, mark, _ = positions(ledger, tape, signal)
    if (
        mark["receivables"]
        or not set(held) <= eligible
        or any(e["kind"] != "fill" and e["date"] >= signal for e in ledger["journal"])
    ):
        raise ValueError("Need verified event handling for this tail")
    # Only pre-existing sellable inventory is carried across. No new purchases,
    # distributions or pending listing restrictions in this audited tail.
    if any(
        e.get("shares_sellable_from") and e["shares_sellable_from"] > signal
        for e in ledger["journal"]
    ):
        raise ValueError("Outstanding listing restrictions")
    book = SwingAccount(D(str(mark["cash"])), [])
    book.tax_reserve = D(str(mark["tax_reserve"]))
    for c, q in held.items():
        book.lots[c] = [Lot(q, signal)]
        book.active_cycles[c] = len(book.cycles)
        book.cycles.append({"sells": D(0)})
    attempts = []
    tail = dates[dates.index(signal) :]
    for prev, d in zip(tail[:-1], tail[1:], strict=True):
        book.begin_day(d)
        for c in sorted(book.active_cycles):
            r, p = tape[d][c], tape[prev][c]
            if abs(r["preclose"] - p["close"]) > 0.011:
                raise ValueError("Unknown price change at exit")
            _, reason = checked_open(c, d, "sell", r)
            cap = 0 if p["observed_activity_blocked"] else int(p["volume"] // 100)
            held_now = book.quantity(c)
            n = 0 if reason else sell_quantity(c, held_now, book.available(c), held_now, cap)
            if n:
                book.trade(c, "sell", n, D(str(r["open"])))
            attempts.append(
                {
                    "date": d,
                    "code": c,
                    "filled": n,
                    "remaining": book.quantity(c),
                    "reason": reason or ("volume_or_lock" if n < held_now else None),
                }
            )
        book.close_day()
        if not book.active_cycles:
            break
    cleared = not book.active_cycles
    return {
        "signal": signal,
        "first": tail[1],
        "reserve": len(tail) - 2,
        "starting_positions": held,
        "attempts": attempts,
        "fills": book.journal,
        "cleared": cleared,
        "last": book.day,
        "remaining": sorted(book.active_cycles),
        "net": float(book.cash - book.tax_reserve - 3500000) if cleared else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    from qtrade.backtest.amihud_attribution import analyze
    from qtrade.data.research_swing_prefix import stock_prefix

    plan = checked(PLAN, PIN).decode()
    daily, hashes = {}, {}
    for code in sorted({p.name[:9] for p in PRICES.glob("*.json.gz")}):
        path = sorted(PRICES.glob(code + ".*.json.gz"))[0]
        daily[code] = stock_prefix(path, code)
        hashes[code] = sha256(json.dumps(daily[code], allow_nan=False).encode()).hexdigest()
    if len(daily) != 100 or sum(map(len, daily.values())) != 95548:
        raise ValueError("Unexpected historical panel size")
    tape = defaultdict(dict)
    for c, seq in daily.items():
        for r in seq:
            tape[r["session_date"]][c] = r
    if len(tape) != 970 or max(tape) != "2023-12-29":
        raise ValueError("Calendar mismatch")
    paths = [
        "scripts/study_amihud_sources.py",
        "src/qtrade/data/research_swing_prefix.py",
        "src/qtrade/backtest/amihud_attribution.py",
        "src/qtrade/backtest/swing_runoff.py",
        "src/qtrade/backtest/swing_study.py",
        "src/qtrade/execution/historical_swing.py",
        "src/qtrade/execution/historical_account.py",
        "src/qtrade/risk/research_rules.py",
        "tests/test_amihud_sources.py",
    ]
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        {
            "plan": plan,
            "plan_sha256": PIN,
            "sources": SOURCES,
            "prefix_sha256": hashes,
            "code_sha256": {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in paths},
        },
    )
    try:
        for name in SOURCES:
            original, panel, ledger, baseline = saved(name)
            if max(o["exit"] for o in panel.values()) > "2023-12-29":
                raise ValueError("Date cutoff")
            result = analyze(panel, daily)
            for old, new in zip(original, result["periods"], strict=True):
                if old["date"] != new["date"] or any(
                    abs(old[k] - new["stats"]["amihud"][k]) > 1e-10 for k in ("ic", "top", "lift")
                ):
                    raise ValueError("Original prediction mismatch")
            d = ledger["marks"][-1]["date"]
            _, _, pnl = positions(ledger, tape, d)
            result["contribution"] = {k: float(v) for k, v in pnl.items()}
            result["net"] = float(sum(pnl.values()))
            if name == "validation":
                final = panel[max(panel)]
                if final["rights"] != 0:
                    raise ValueError("Nonempty final action window")
                result["runoff"] = {
                    k: runoff(x, tape, set(final["labels"]))
                    for k, x in (("illiquidity", ledger), ("baseline", baseline))
                }
            _write_new(out / f"{name}.json", result)
    except Exception as exc:
        _write_new(out / "failure.json", {"failure": repr(exc)})
        raise
    metrics = usage(started)
    _write_new(out / "usage.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
