"""Paired historical residual-reversal event study. No portfolio aggregation."""

from __future__ import annotations

from collections import Counter

import numpy as np

from qtrade.backtest.etf_bos import INITIAL_CASH, _reference_bands
from qtrade.backtest.etf_bos_participation import UnresolvedExit
from qtrade.backtest.etf_class_neutral import group_samples
from qtrade.backtest.etf_factor_decay import HORIZONS, reserve
from qtrade.backtest.etf_intraday_momentum import replay_day
from qtrade.backtest.etf_momentum_stats import blocks
from qtrade.backtest.etf_opening_edge import _ratios, _summary
from qtrade.data.research_etf_flow import FlowBar
from qtrade.strategies.etf_intraday_momentum import change_bp
from qtrade.strategies.etf_peer_momentum import PEERS

BUYS = (6, 12, 18)
MINUTES = (30, 60, 90, 120)
KEYS = tuple(f"m{m}" for m in MINUTES) + ("late",)
LATE = next(h for h in HORIZONS if h.key == "late")
Session = tuple[FlowBar, ...]


def exits(buy: int) -> tuple[int, ...]:
    """Zero-based bars; the archived grid has no fictitious lunch bars."""
    if buy not in BUYS:
        raise ValueError("Need a common morning entry")
    return tuple(buy + m // 5 - 1 for m in MINUTES) + (LATE.sell,)


def labels(bars: Session, buy: int) -> list[float]:
    return [change_bp(bars[buy].open, bars[i].close) for i in exits(buy)]


def picks(scores: np.ndarray, symbols: list[str]) -> np.ndarray:
    if (
        scores.ndim != 3
        or scores.shape[1:] != (len(BUYS), len(symbols))
        or not np.isfinite(scores).all()
        or sorted(symbols) != sorted(s for group in PEERS.values() for s in group)
    ):
        raise ValueError("Incomplete morning peer panel")
    chosen = np.zeros_like(scores, dtype=bool)
    for members in PEERS.values():
        idx = np.array([symbols.index(s) for s in sorted(members)])
        rank = np.argsort(-scores[..., idx], axis=-1, kind="stable")
        np.put_along_axis(chosen, idx[rank[..., :2]], True, axis=-1)
    return chosen


def matched_event(history: list[Session], bars: Session, buy: int) -> dict:
    cap = reserve(history, LATE, bars[0].end.date())
    band = _reference_bands(history[-1][-2:])[0]
    row = {"signal": bars[buy - 1].end, "ceiling": cap, "outcomes": {}}
    for key, sell in zip(KEYS, exits(buy), strict=True):
        remaining = 0
        try:
            ledger = replay_day(
                bars, band, INITIAL_CASH, cap, active=True, buy_index=buy, sell_index=sell
            )
            if not ledger.trades:
                if row["outcomes"]:
                    raise ValueError("Entry changed across exit windows")
                # Entry logic is independent of sell time. No replacements.
                return {**row, "skip": next(iter(ledger.skips))}
            (trade,) = ledger.trades
        except UnresolvedExit as err:
            trade, remaining = err.trade, err.remaining
        if (
            trade["order_at"] != row["signal"]
            or row.setdefault("entry", trade["entry"]) != trade["entry"]
        ):
            raise ValueError("Mismatched historical order")
        row["buy_status"] = trade["buy_status"]
        row["outcomes"][key] = {
            "scheduled": bars[sell].end,
            "sales": trade["sales"],
            "remaining": remaining,
            **{k: trade.get(k) for k in ("gross", "fees", "slippage", "net")},
        }
    return row


def costs(events: list[dict], days: list[str], draws: np.ndarray) -> dict:
    """Aggregate cash flows by day before paired resampling, retaining failed exits."""
    by_day = {day: i for i, day in enumerate(days)}
    fills = [e for e in events if "entry" in e]
    amounts = np.zeros(len(days))
    for e in fills:
        amounts[by_day[e["day"]]] += float(e["entry"]["notional"])
    summary = {
        "attempts": len(events),
        "fills": len(fills),
        "skips": dict(Counter(e["skip"] for e in events if "skip" in e)),
        "partial_buys": sum(e["buy_status"] == "partial" for e in fills),
        "notional": float(amounts.sum()),
        "windows": {},
    }
    base = None
    for key in KEYS:
        outcomes = [e["outcomes"][key] for e in fills]
        row = {
            "unresolved": sum(o["remaining"] > 0 for o in outcomes),
            "retried": sum(len(o["sales"]) > 1 for o in outcomes),
        }
        summary["windows"][key] = row
        if row["unresolved"] or not fills:
            continue
        samples = {}
        for field in ("gross", "fees", "slippage", "net"):
            daily = np.zeros_like(amounts)
            for e, o in zip(fills, outcomes, strict=True):
                daily[by_day[e["day"]]] += float(o[field])
            samples[field] = _ratios(10000 * daily, amounts, draws)
            row[field + "_bp"] = _summary(samples[field])
        net = samples["net"]
        row["net_p01"] = float(np.quantile(net[1:], 0.01)) if np.isfinite(net).all() else None
        if key == KEYS[0]:
            base = net
        elif base is not None:
            row["net_minus_m30_bp"] = _summary(net - base)
    return summary


def study(
    days: list[str], symbols: list[str], scores: np.ndarray, targets: np.ndarray, events: list[dict]
) -> dict:
    if (
        days != sorted(set(days))
        or len(days) != len(scores)
        or not days
        or targets.shape != (*scores.shape, len(KEYS))
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Incomplete date or horizon coverage")
    chosen = picks(scores, symbols)
    expected = {(days[i], BUYS[j], symbols[k]) for i, j, k in zip(*np.nonzero(chosen), strict=True)}
    if (
        len(events) != len(expected)
        or {(e["day"], e["buy"], e["symbol"]) for e in events} != expected
    ):
        raise ValueError("Unpaired execution sample")
    draws = blocks(len(days))
    results = {}
    base = {}
    for h, key in enumerate(KEYS):
        groups, coverage, estimates = {}, {}, {}
        for group, members in PEERS.items():
            mask = np.isin(symbols, members)
            coverage[group], pair = group_samples(
                {"s": scores[..., mask]}, targets[..., mask, h], draws
            )
            groups[group] = {k: _summary(v) for k, v in pair["s"].items()}
            for k, v in pair["s"].items():
                estimates[k] = estimates.get(k, 0) + v / len(PEERS)
        if h == 0:
            base = estimates
        results[key] = {
            "coverage": coverage,
            "themes": groups,
            "equal_theme": {k: _summary(v) for k, v in estimates.items()},
            "minus_m30": {k: _summary(v - base[k]) for k, v in estimates.items()} if h else {},
        }
    return {
        "first": days[0],
        "last": days[-1],
        "days": len(days),
        "price": results,
        "execution": costs(events, days, draws),
    }


def passes(stage: dict, key: str, *, final: bool) -> bool:
    price = stage["price"][key]
    observed = stage["execution"]["windows"][key]
    if observed["unresolved"] or "net_bp" not in observed:
        return False
    return (
        all(c["valid"] >= 0.9 * c["total"] for c in price["coverage"].values())
        and all((price["equal_theme"][field]["value"] or 0) > 0 for field in ("ic", "excess_bp"))
        and (observed["net_bp"]["value"] or 0) > 0
        and (not final or (observed["net_p01"] or 0) > 0)
    )
