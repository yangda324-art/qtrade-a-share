"""Read-only attribution and preregistered decisions for the fixed Phase 8 accounts."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from qtrade.backtest import elastic_market_benchmark as bm
from qtrade.backtest.swing_study import START


def account_legs(book: dict, stats: dict, prices: dict) -> tuple:
    """Track money actually at risk before opening trades and immediately afterwards."""
    events = defaultdict(list)
    for e in book["journal"]:
        events[e["date"]].append(e)
    shares = Counter()
    flows = defaultdict(float)
    profits = []
    held = {}
    assets = float(START)
    legs = []
    for mark in book["marks"]:
        d = mark["date"]
        legs.append((d, "night", held, assets))
        prev_value = sum(held.values())
        opening = assets - prev_value
        for e in events[d]:
            c = e["code"]
            if e["kind"] == "ex_entitlement":
                shares[c] += e["whole_shares"]
                value = float(e["cash_receivable"]) - float(e["tax_reserve"])
                opening += value
                flows[c] += value
            elif e["kind"] == "delisting_valuation":
                opening += float(e["valuation"])
                del shares[c], flows[c]
            elif e["kind"] not in ("fill", "record_entitlement", "dividend_paid"):
                raise ValueError("Unknown journal item")
        opening += sum(prices[c][d][0] * q for c, q in shares.items())
        sold = set()
        bought = set()
        for e in events[d]:
            if e["kind"] != "fill":
                continue
            c = e["code"]
            side = e["side"]
            fee = float(e["fee"])
            opening -= fee
            sign = 1 if side == "buy" else -1
            group = bought if sign == 1 else sold
            if c in group or c in (sold if sign == 1 else bought):
                raise ValueError("Repeated or same-day round trip")
            group.add(c)
            shares[c] += sign * e["quantity"]
            flows[c] -= sign * float(e["notional"]) + fee
            if shares[c] < 0:
                raise ValueError("Oversold position")
            if shares[c] == 0:
                del shares[c]
                profits.append(flows.pop(c))
        day_open = {c: q * prices[c][d][0] for c, q in shares.items()}
        legs.append((d, "day", day_open, opening))
        held = {c: q * prices[c][d][1] for c, q in shares.items()}
        assets = mark["net_assets"]
        if not np.allclose(
            [sum(held.values()), opening + sum(held.values()) - sum(day_open.values())],
            [mark["market_value"], assets],
            rtol=0,
            atol=1e-5,
        ):
            raise ValueError("Opening/close balance mismatch: " + d)
    gains = np.asarray(profits)
    if (
        shares
        or len(gains) != stats["cycles"]
        or not np.isclose((gains > 1e-6).mean(), stats["win_rate"])
        or (
            not stats["delisted_cycles"]
            and not np.isclose(gains.sum(), stats["net"], rtol=0, atol=1e-5)
        )
    ):
        raise ValueError("Cycle mismatch")
    payoff = (
        float(-gains[gains > 1e-6].mean() / gains[gains < -1e-6].mean())
        if gains.max() > 1e-6 and gains.min() < -1e-6
        else None
    )
    return legs, payoff


def benchmarks(legs: list, peers: dict, exit_day: str) -> tuple:
    """Partial-day matching, with a market fallback only for unmatched legacy names."""
    rows = []
    total = unmatched = 0.0
    for day, leg, pos, assets in legs:
        basis = sum(pos.values())
        if (day, leg) not in peers:
            if basis:
                raise ValueError("Uncovered invested segment: " + day)
            rows.append((0.0, 0.0, 0.0, 0.0))
            continue
        pool, cells, lookup = peers[day, leg]
        total += basis
        money = 0.0
        for c, value in pos.items():
            if c not in lookup:
                money += value * pool
                unmatched += value
            else:
                money += value * cells[lookup[c]]
        market = pool if day < exit_day or (day == exit_day and leg == "night") else 0.0
        rows.append((pool, money / basis if basis else pool, basis / assets, market))
    a = np.asarray(rows).reshape(-1, 2, 4)
    w = a[:, :, 2]
    table = {
        "market": bm.compound(a[:, 0, 3], a[:, 1, 3], np.ones_like(w)),
        "matched": bm.compound(a[:, 0, 0], a[:, 1, 0], w),
        "style": bm.compound(a[:, 0, 1], a[:, 1, 1], w),
        "overnight": w[:, 0],
        "intraday": w[:, 1],
    }
    return pd.DataFrame(table, index=[x[0] for x in legs[::2]]), unmatched / total


def utilization(weight: pd.Series, plan: dict) -> dict:
    dates = sorted(plan)
    spans = np.array(
        [weight.loc[d:end].to_numpy()[1:] for d, end in zip(dates[:-1], dates[1:], strict=True)]
    )
    if spans.shape != (len(plan) - 1, 20):
        raise ValueError("Expected a 20-session rebalance")
    odd, even = spans[::2].mean(), spans[1::2].mean()
    return dict(
        odd=odd,
        even=even,
        gap=abs(odd - even),
        active=spans.mean(),
        first=spans[:, 0].mean(),
        following=spans[:, 1:].mean(),
        inactive_days=len(weight) - spans.size,
    )


def verdict(data: pd.DataFrame) -> dict:
    if (
        len(data) != 3
        or set(data.year) != {"2024", "2025", "2026"}
        or set(data.version) != {"new"}
        or data.model.nunique() != 1
    ):
        raise ValueError("Require three comparable revised accounts")
    full = data[data.year != "2026"]
    values = dict(
        positive=int((data["return"] > 0).sum()),
        beats=int((data.excess > 0).sum()),
        mean_sharpe=float(data.sharpe.mean()),
        worst=float(data.drawdown.max()),
        mean_weight=float(data.exposure.mean()),
        full_return=float(full["return"].mean()),
        full_excess=float(full.excess.mean()),
        full_independent=float(full.independent.mean()),
    )
    if not np.isfinite(
        data[
            ["return", "sharpe", "drawdown", "exposure", "excess", "independent", "unmatched"]
        ].to_numpy()
    ).all():
        raise ValueError("Incomplete account evidence")
    research = dict(
        profits=values["positive"] >= 2,
        excess=values["beats"] >= 2,
        sharpe=values["mean_sharpe"] > 0.8,
        drawdown=values["worst"] <= 0.25,
        exposure=values["mean_weight"] >= 0.7,
    )
    showcase = dict(
        net=values["full_return"] >= 0.15,
        excess=values["full_excess"] >= 0.05,
        independent=values["full_independent"] >= 0.03,
        drawdown=values["worst"] <= 0.20,
        sharpe=values["mean_sharpe"] >= 1.0,
        coverage=bool((data.unmatched <= 0.01).all()),
    )
    decision = (
        "stop"
        if not all(research.values())
        else "showcase"
        if all(showcase.values())
        else "research"
    )
    return dict(decision=decision, metrics=values, research=research, showcase=showcase)
