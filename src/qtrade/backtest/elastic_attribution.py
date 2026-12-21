"""Read-only P&L accounting and cross-sectional attribution, never order generation."""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal

import numpy as np
import pandas as pd

from qtrade.backtest.swing_study import START
from qtrade.execution.historical_account import number

STYLES = ["total", "float", "Price_Chg20D", "Price_Chg120D"]
PARTS = ["market", "size", "reversal", "residual", "outside", "tax", "cost"]
ORDER = ["size_first", "size_last", "reversal_first", "reversal_last"]


def ledger_rows(ledger: dict, trading: list[str], signals: list[str], tape: dict) -> pd.DataFrame:
    """Split each recorded stock-day at the execution open. Recognize rights only on ex-date."""
    marks = ledger["marks"]
    if [m["date"] for m in marks] != trading or trading != sorted(set(trading)):
        raise ValueError("Incomplete daily ledger")
    events = defaultdict(list)
    for event in ledger["journal"]:
        if event["date"] not in trading:
            raise ValueError("Unexpected journal date")
        events[event["date"]].append(event)
    held, flows = Counter(), defaultdict(Decimal)
    rows = []
    nav = START
    previous = signal = None
    for mark in marks:
        day = mark["date"]
        current = previous if previous in signals else signal
        opening = held.copy()
        dividend, tax, buy, sell = (defaultdict(Decimal) for _ in range(4))
        for event in events[day]:
            c = event["code"]
            kind = event["kind"]
            if kind == "ex_entitlement":
                if held[c] != event["recorded_quantity"] or number(event["fractional_claim"]):
                    raise ValueError("Unreconciled rights")
                opening[c] += event["whole_shares"]
                dividend[c] += number(event["cash_receivable"])
                tax[c] += number(event["tax_reserve"])
                flows[c] += number(event["cash_receivable"]) - number(event["tax_reserve"])
            elif kind == "fill":
                side = event["side"]
                value, fee = number(event["notional"]), number(event["fee"])
                if (
                    side not in ("buy", "sell")
                    or value != number(tape[day][c]["open"]) * event["quantity"]
                    or fee != sum(map(number, event["costs"].values()))
                ):
                    raise ValueError("Unexpected recorded fill")
                (buy if side == "buy" else sell)[c] += fee
                flows[c] += (-value if side == "buy" else value) - fee
            elif kind not in ("record_entitlement", "dividend_paid"):
                raise ValueError("Unknown journal item")
        closed = opening.copy()
        for e in events[day]:
            if e["kind"] == "fill":
                closed[e["code"]] += e["quantity"] * (1 if e["side"] == "buy" else -1)
        value = Decimal(0)
        for c in sorted(closed):
            if closed[c] < 0:
                raise ValueError("Negative holding")
            op = number(tape[day][c]["open"])
            close = number(tape[day][c]["close"])
            before = number(tape[previous][c]["close"]) * held[c] if held[c] else Decimal(0)
            value += closed[c] * close
            for leg, t, basis, price, div, reserve, fee in (
                ("night", signal, before, opening[c] * op - before, dividend[c], tax[c], sell[c]),
                ("day", current, closed[c] * op, closed[c] * (close - op), 0, 0, buy[c]),
            ):
                if not (basis or price or div or reserve or fee):
                    continue
                if not t or t >= day:
                    raise ValueError("No prior signal")
                net = price + div - reserve - fee
                nav += net
                rows.append(
                    dict(
                        date=day,
                        signal=t,
                        leg=leg,
                        code=c,
                        basis=float(basis),
                        price=float(price),
                        dividend=float(div),
                        tax=-float(reserve),
                        cost=-float(fee),
                        net=float(net),
                    )
                )
        if nav != number(mark["net_assets"]) or value != number(mark["market_value"]):
            raise ValueError(f"Ledger difference at {day}")
        held = +closed
        previous, signal = day, current
    if held or number(marks[-1]["receivables"]):
        raise ValueError("Unsettled ledger")
    frame = pd.DataFrame(rows)
    totals = frame.groupby("code").net.sum()
    if set(flows) != set(totals.index) or any(
        abs(totals[c] - float(v)) > 1e-5 for c, v in flows.items()
    ):
        raise ValueError("Symbol cash-flow mismatch")
    return frame


def state(history: np.ndarray) -> dict:
    """Trailing stock returns and volatility for the known eligible universe only."""
    if history.shape[0] != 240 or not np.isfinite(history).all():
        raise ValueError("Invalid trailing returns")
    trailing = (1 + history[-20:]).prod(axis=0) - 1
    daily = history.mean(axis=1)
    recent = daily[-20:].std(ddof=1)
    previous = daily[-140:-20].std(ddof=1)
    if previous <= 0:
        raise ValueError("Constant prior pool")
    return dict(
        past20=trailing.mean(),
        breadth=(trailing > 0).mean(),
        vol_ratio=recent / previous,
        up=bool(trailing.mean() > 0),
        broad=bool((trailing > 0).mean() > 0.5),
        volatile=bool(recent > previous),
    )


def projection(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Orthogonal decomposition of observed outcomes, not a forecast."""
    centered = x - x.mean(axis=0)
    q, r = np.linalg.qr(centered)
    if np.linalg.matrix_rank(r) != x.shape[1]:
        raise ValueError("Indistinguishable styles")
    return q @ (q.T @ y)


def split(x: np.ndarray, returns: np.ndarray) -> dict:
    """Average both orderings so a correlated component is never counted twice."""
    market = returns.mean(axis=0, keepdims=True)
    y = returns - market
    size = projection(x[:, :2], y)
    reversal = projection(x[:, 2:], y)
    both = projection(x, y)
    return dict(
        market=np.broadcast_to(market, y.shape),
        size=(size + both - reversal) / 2,
        reversal=(reversal + both - size) / 2,
        residual=y - both,
        size_first=size,
        size_last=both - reversal,
        reversal_first=reversal,
        reversal_last=both - size,
    )


def decompose(
    rows: pd.DataFrame, xs: dict, calendar: list[str], tape: dict, actions: dict
) -> tuple:
    """Explain exact dollar P&L by mark interval, holding the signal-day styles fixed."""
    output = []
    market = []
    for signal, book in rows.groupby("signal"):
        x = xs[signal][STYLES]
        codes = list(x.index)
        intervals = list(book.groupby(["date", "leg"], sort=True).groups)
        values = []
        for day, leg in intervals:
            if leg == "night":
                prev = calendar[calendar.index(day) - 1]
                array = [
                    (
                        tape[day][c]["open"]
                        * float(actions.get((c, day), {}).get("share_multiplier", 1))
                        + float(actions.get((c, day), {}).get("cash_per_share_before_tax", 0))
                    )
                    / tape[prev][c]["close"]
                    - 1
                    for c in codes
                ]
            else:
                array = [tape[day][c]["close"] / tape[day][c]["open"] - 1 for c in codes]
            values.append(array)
            market.append(dict(date=day, leg=leg, pool=float(np.mean(array))))
        gross = np.asarray(values).T
        factors = split(x.to_numpy(), gross)
        idx = x.index.get_indexer(book.code)
        valid = idx >= 0
        j = pd.MultiIndex.from_tuples(intervals).get_indexer(
            pd.MultiIndex.from_frame(book[["date", "leg"]])
        )
        if (j < 0).any():
            raise ValueError("Unmatched interval")
        detail = book.copy()
        for k, v in factors.items():
            detail[k] = np.where(valid, v[idx, j] * book.basis, 0.0)
        detail["outside"] = np.where(valid, 0.0, book.price + book.dividend)
        pct = (x.rank() - 1) / (len(x) - 1)
        for k in STYLES:
            detail[k] = np.where(valid, pct[k].to_numpy()[idx], np.nan)
        if not np.allclose(detail[PARTS].sum(axis=1), detail.net, atol=1e-5, rtol=0):
            raise ValueError("Unexplained stock P&L")
        output.append(detail)
    path = pd.DataFrame(market)
    if path.duplicated(["date", "leg"]).any():
        raise ValueError("Overlapping signals")
    pool = (1 + path.set_index(["date", "leg"]).pool).groupby(level=0).prod() - 1
    return pd.concat(output, ignore_index=True), pool


def contrast(detail: pd.DataFrame, key: str) -> pd.DataFrame:
    cols = ["net", "price", "dividend", *PARTS, *ORDER]
    a, b = [detail[detail.model == k].groupby(key)[cols].sum() for k in ("elastic", "ols")]
    result = a.subtract(b, fill_value=0)
    result["ols"] = b.net.reindex(result.index, fill_value=0)
    result["elastic"] = a.net.reindex(result.index, fill_value=0)
    return result.sort_index()


def stress(frame: pd.DataFrame, drop: list) -> dict:
    if len(set(drop)) != len(drop) or not set(drop) <= set(frame.index):
        raise ValueError("Unknown or repeated attribution unit")
    return dict(
        removed=drop,
        contribution=float(frame.loc[drop, "net"].sum()),
        remaining=float(frame.drop(index=drop).net.sum()),
    )
