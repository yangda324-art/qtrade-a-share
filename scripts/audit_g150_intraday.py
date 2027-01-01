"""Offline Phase 26: reconcile three samples and measure capacity, never add fills."""

from __future__ import annotations

import json
import tarfile
import time
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from qtrade.backtest.funding_retry import retry_amount
from qtrade.backtest.size_robustness import capacity
from qtrade.data.research_etf_minutes import BAR_ENDS, FIELDS
from qtrade.execution.historical_account import number
from qtrade.execution.historical_batch import Demand, allocate
from qtrade.execution.historical_swing import costs
from scripts import prepare_early_inputs as guard
from scripts import report_g150_continuous as baseline

study = baseline.study
NAME = "ashare_g150_intraday_v1"
PLAN = study.PLAN.parents[1] / NAME / "PLAN.md"
PIN = "782c7e5be531543417498424423baa169219e64a11f4eb164496f142c072ee9d"
OUT = study.OUT.parent / NAME
PILOT = (("sh.600190", "2020-02-10"), ("sh.688084", "2024-02-01"), ("sz.000869", "2026-01-28"))
ZERO = D(0)


def verify_sample(payload: dict, quote: dict) -> dict:
    code, day = quote["code"], quote["date"]
    rows = payload["rows"]
    if tuple(payload["fields"]) != FIELDS or len(rows) != len(BAR_ENDS):
        raise ValueError("Unexpected fields or missing five-minute intervals")
    candles, inactive, inconsistent = [], [], []
    for r, end in zip(rows, BAR_ENDS, strict=True):
        stamp = day.replace("-", "") + end.strftime("%H%M%S") + "000"
        if (r[0], r[1], r[2], r[9]) != (day, stamp, code, "3"):
            raise ValueError("Wrong date, clock, stock or adjustment")
        op, hi, lo, close, vol, cash = map(D, r[3:9])
        if not (0 < lo <= min(op, close) <= max(op, close) <= hi) or any(
            p % D("0.01") for p in (op, hi, lo, close)
        ):
            raise ValueError("Invalid prices")
        if vol < 0 or vol % 1 or cash < 0:
            raise ValueError("Invalid activity")
        label = end.strftime("%H:%M")
        if not vol:
            inactive.append(label)
        if not lo * vol <= cash <= hi * vol:
            inconsistent.append(label)
        candles.append((op, hi, lo, close, vol, cash))
    op, hi, lo, close, volume, amount = zip(*candles, strict=True)
    prices_match = (op[0], max(hi), min(lo), close[-1]) == tuple(
        D(quote[k]) for k in ("open", "high", "low", "close")
    )
    shares = sum(volume) - D(quote["volume"])
    yuan = sum(amount) - D(quote["amount"])
    ok = (
        prices_match
        and shares == 0
        and abs(yuan) <= 1
        and not inconsistent
        and min(volume[:2]) > 0
        and quote["adjustflag"] == "3"
    )
    return dict(
        code=code,
        day=day,
        bars=len(rows),
        prices_match=prices_match,
        shares_diff=int(shares),
        yuan_diff=float(yuan),
        inactive=inactive,
        inconsistent=inconsistent,
        opening=rows[:2],
        passed=ok,
    )


def read_quotes(requested: dict) -> dict:
    """Filter by date inside each archived instrument; never materialize a market panel."""
    quotes = {}
    with tarfile.open(study.checked(guard.raw.ARCHIVE, guard.raw.PIN), "r:") as archive:
        for c, dates in sorted(requested.items()):
            prefix = "CN_SSE_" if c.startswith("sh.") else "CN_SZSE_"
            member = archive.getmember("raw/bars_daily/" + prefix + c[3:] + ".parquet")
            with archive.extractfile(member) as stream:
                table = pq.ParquetFile(pa.BufferReader(stream.read())).read(use_threads=False)
            selected = table.filter(pc.is_in(table["date"], value_set=pa.array(sorted(dates))))
            for q in selected.to_pylist():
                key = (c, q["date"])
                if q["code"] != c or key in quotes or q["adjustflag"] != "3":
                    raise ValueError(f"Ambiguous daily source: {key}")
                quotes[key] = q
    if len(quotes) != sum(map(len, requested.values())):
        raise ValueError("Missing reference bars")
    return quotes


def rotations(book: dict):
    entries, buys = defaultdict(list), defaultdict(list)
    for event in book["journal"]:
        entries[event["date"]].append(event)
    for order in book["attempts"]:
        if order["side"] == "buy":
            buys[order["date"]].append(order)
    held = Counter()
    marks = book["marks"]
    for i, mark in enumerate(marks):
        day = mark["date"]
        for e in entries[day]:
            if e["kind"] == "ex_entitlement":
                held[e["code"]] += e["whole_shares"]
            elif e["kind"] == "fill":
                held[e["code"]] += e["quantity"] * (1 if e["side"] == "buy" else -1)
            elif e["kind"] not in {"record_entitlement", "dividend_paid"}:
                raise ValueError("Unsupported position change")
        if min(held.values(), default=0) < 0 or len(+held) > 20 or mark["delisted_value"]:
            raise ValueError("Unknown opening position")
        if i and book["schedule"].get(marks[i - 1]["date"]):
            nxt = marks[i + 1]
            yield marks[i - 1], mark, nxt, +held, entries[day], buys[day], buys[nxt["date"]]


def funding(events: list, prev: dict, value: D) -> tuple:
    """Rebuild the post-auction account without crediting closing dividend payments."""
    cash = number(prev["cash"]) - number(prev["tax_reserve"])
    recv, released = number(prev["receivables"]), ZERO
    for e in events:
        if e["kind"] == "ex_entitlement":
            recv += D(e["cash_receivable"])
            cash -= D(e["tax_reserve"])
        elif e["kind"] == "fill":
            gross, fee = D(e["notional"]), D(e["fee"])
            if e["side"] == "sell":
                released += gross - fee
                cash += gross - fee
            else:
                cash -= gross + fee
    nav = cash + recv + value
    if nav <= 0 or cash < 0:
        raise ValueError("Invalid post-open balance")
    funds = max(ZERO, min(cash, released, nav * D(".80") - value))
    return nav, released, funds


def size_budget(day: str, demands: dict, held: dict, funds: D) -> tuple:
    """Price grid for measuring notional room only. No account mutation or fills."""
    gross, count = ZERO, 0
    for retained, slots in ((True, len(held)), (False, 20 - len(held))):
        batch = {c: d for c, d in demands.items() if (c in held) == retained}
        for c, qty in allocate(day, batch, funds, slots).items():
            if qty:
                notional = batch[c].price * qty
                gross += notional
                funds -= notional + sum(costs(day, notional, "buy").values())
                count += 1
    if funds < 0:
        raise ValueError("Funding overrun")
    return gross, count


def measure(
    quotes: dict,
    prev: dict,
    mark: dict,
    nxt: dict,
    held: dict,
    events: list,
    orders: list,
    following: list,
) -> dict:
    day, signal = mark["date"], prev["date"]
    value = sum((q * D(quotes[c, day]["open"]) for c, q in held.items()), ZERO)
    nav, released, funds = funding(events, prev, value)
    pool, carry = {}, {}
    exhausted = 0
    for a in orders:
        c, qty = a["code"], a["quantity"]
        if a["reason"] not in (None, "batch_budget_slots_or_volume"):
            if qty:
                raise ValueError("Blocked auction order has shares")
            continue
        q, old = quotes[c, day], quotes[c, signal]
        price = D(q["open"])
        row = dict(
            open=q["open"],
            preclose=q["preclose"],
            vendor_is_st=q["isST"],
            vendor_trade_status=q["tradestatus"],
            observed_activity_blocked=False,
        )
        prior = dict(
            volume=old["volume"],
            vendor_trade_status=old["tradestatus"],
            observed_activity_blocked=D(old["volume"]) <= 0 or D(old["amount"]) <= 0,
        )
        fee = sum(costs(day, price * qty, "buy").values()) if qty else ZERO
        # The original order reason has already removed blocked ex-date entries.
        left = retry_amount(day, c, row, prior, set(), D(a["budget"]), qty, fee)
        if not left:
            continue
        carry[c] = left
        remaining = capacity(c, prior) - qty
        if remaining < 0:
            raise ValueError("Exceeded prior capacity")
        exhausted += int(not remaining)
        budget = min(left, nav * D(".04") - held.get(c, 0) * price)
        if remaining and budget > 0:
            pool[c] = Demand(price, budget, remaining)
    gross, count = size_budget(day, pool, held, funds)
    # Only now inspect second-day records to reconcile and report the baseline.
    if len(following) != len(carry) or carry != {
        a["code"]: D(a["remainder"]) for a in following if a.get("topup")
    }:
        raise ValueError("Prior carry mismatch: " + day)
    return dict(
        signal=signal,
        day=day,
        sold_net=float(released),
        headroom=float(funds),
        open_nav=float(nav),
        open_weight=float(value / nav),
        retry_names=len(carry),
        exhausted=exhausted,
        residual_names=len(pool),
        budget_names=count,
        static_notional=float(gross),
        static_weight=float(gross / nav),
        first=mark["market_value"] / mark["net_assets"],
        second=nxt["market_value"] / nxt["net_assets"],
    )


def audit() -> None:
    start = time.monotonic()
    study.r.old.limits()
    study.checked(PLAN, PIN)
    study.mpt.engine()
    study.extend()
    accounts = {
        p: baseline.accounts(p, sha)["2"][0][0]
        for p, sha in (("development", baseline.DEV), ("validation", baseline.TEST))
    }
    requested = defaultdict(set)
    for b in accounts.values():
        for prev, m, _, held, _, orders, _ in rotations(b):
            for c in held:
                requested[c].add(m["date"])
            for a in orders:
                requested[a["code"]].update((prev["date"], m["date"]))
    quotes = read_quotes(requested)
    samples = []
    for c, day in PILOT:
        path = OUT / "pilot" / f"{c}_{day}.json"
        samples.append(
            verify_sample(json.loads(path.read_bytes()), quotes[c, day])
            | dict(sha256=study.fingerprint(path))
        )
    frames = []
    stats = {}
    for phase, b in accounts.items():
        df = pd.DataFrame(measure(quotes, *row) for row in rotations(b))
        df.insert(0, "period", phase)
        frames.append(df)
        sold = df.loc[df.sold_net > 0]
        path = study.daily_path(b)
        stats[phase] = dict(
            names=len(set().union(*b["schedule"].values())),
            baseline=study.metrics(path),
            rotations=len(df),
            sold_days=len(sold),
            eligible_days=int((sold.static_notional > 0).sum()),
            first=df["first"].mean(),
            second=df["second"].mean(),
            day_one_only=df.static_weight.sum() / len(path),
            sold_means=sold.select_dtypes("number").mean().to_dict(),
            sold_totals=sold[["retry_names", "exhausted", "residual_names", "budget_names"]]
            .sum()
            .to_dict(),
        )
        print(phase, stats[phase], flush=True)
    out = OUT / "diagnostic"
    out.mkdir()
    file = out / "rotations.csv"
    pd.concat(frames).to_csv(file, index=False, mode="x")
    print(
        study.save(
            out / "summary.json",
            dict(
                protocol=PIN,
                script=study.fingerprint(Path(__file__)),
                rotations=study.fingerprint(file),
                ledgers=[baseline.DEV, baseline.TEST],
                archive=guard.raw.PIN,
                samples=samples,
                stats=stats,
                usage=study.mpt.usage(start),
            ),
        )
    )
