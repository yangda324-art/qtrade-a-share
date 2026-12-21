"""Matched-timing inference and isolated historical accounts for the ETF screen."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal

import numpy as np

from qtrade.backtest.etf_bos import INITIAL_CASH
from qtrade.backtest.etf_intraday_momentum import replay_day
from qtrade.backtest.etf_momentum_stats import _interval, blocks, daily_mean
from qtrade.data.research_etf_flow import FlowBar
from qtrade.execution.etf_participation import Band
from qtrade.strategies.etf_ten import SLOTS


def prediction(mask: np.ndarray, labels: np.ndarray) -> dict:
    """Stage means are evaluation controls, never features or entry filters."""
    if mask.shape != labels.shape or mask.dtype != bool or not np.isfinite(labels).all():
        raise ValueError("Incomplete paired labels")
    if not mask.any():
        return {"signals": 0}
    n = len(mask)
    x = mask.reshape(n, -1).astype(float)
    y = labels.reshape(n, -1)
    draws = blocks(n)
    # Resample dates, keeping the joint ETF and clock structure in each day.
    w = np.array([np.bincount(row, minlength=n) for row in draws], dtype=float)
    counts = w @ x
    sums = w @ (x * y).sum(axis=1)
    control = (counts * (w @ y / n)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        lifts = (sums - control) / counts.sum(axis=1)
    average = labels[mask].mean()
    matched = x.sum(axis=0) @ y.mean(axis=0) / x.sum()
    lift = _interval(average - matched, lifts)
    valid = lifts[np.isfinite(lifts)]
    lift["ci995"] = np.quantile(valid, [0.0025, 0.9975]).tolist() if lift["ci95"] else None
    return {
        "signals": int(x.sum()),
        "mean_bp": float(average),
        "matched_bp": float(matched),
        "lift_bp": lift,
        "up_fraction": float((labels[mask] > 0).mean()),
    }


class Book:
    """Sum per-symbol equity paths, with no transfer of cash across symbols."""

    def __init__(self, days: int) -> None:
        self.marks = np.zeros((days, 48))
        self.positions = np.zeros_like(self.marks)
        self.skips: Counter = Counter()
        self.buy = self.gross = self.fees = self.slip = Decimal(0)
        self.wins = self.trades = self.partials = self.retries = 0
        self.active_days: set[int] = set()

    def run_day(
        self,
        day: int,
        cash: Decimal,
        bars: tuple[FlowBar, ...],
        band: Band,
        caps: list[int],
        active: np.ndarray,
    ) -> tuple[Decimal, list[dict]]:
        trades = []
        marks, positions = self.marks[day], self.positions[day]
        marks += float(cash)
        for slot, cap, enter in zip(SLOTS, caps, active, strict=True):
            if not enter:
                continue
            buy, sell = slot + 1, slot + 7
            if trades and trades[-1]["exit_end"] > bars[buy].start:
                self.skips["prior_exit"] += 1
                continue
            ledger = replay_day(bars, band, cash, cap, active=True, buy_index=buy, sell_index=sell)
            self.skips.update(ledger.skips)
            if not ledger.trades:
                continue
            (trade,) = ledger.trades
            # The single-trade helper defaults to a 10:00 signal timestamp.
            trade["signal_end"] = bars[slot - 1].end
            trades.append(trade)
            self.buy += trade["entry"]["notional"]
            self.gross += trade["gross"]
            self.fees += trade["fees"]
            self.slip += trade["slippage"]
            self.trades += 1
            self.wins += trade["net"] > 0
            self.partials += trade["buy_status"] == "partial"
            self.retries += len(trade["sales"]) > 1
            self.active_days.add(day)
            # Add only the incremental path. Earlier sales are already in cash.
            marks[buy:] += [float(m - cash) for m in ledger.marks[buy:]]
            positions[buy:] += [float(v) for v in ledger.positions[buy:]]
            cash = ledger.cash
        return cash, trades

    def report(self, size: int, orders: int) -> dict:
        initial = float(INITIAL_CASH * size)
        net = float(self.gross - self.fees - self.slip)
        curve = np.r_[initial, self.marks.ravel()]
        if (
            abs(curve[-1] - initial - net) > 1e-6
            or self.positions[:, -1].any()
            or self.trades + self.skips.total() != orders
            or (curve <= 0).any()
        ):
            raise ValueError("Unreconciled intraday portfolio")
        daily = np.r_[initial, self.marks[:, -1]]
        pnl = np.diff(daily)
        r = pnl / daily[:-1]
        vol = r.std(ddof=1) if len(r) > 1 else None
        down = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
        return {
            "orders": orders,
            "skips": dict(self.skips),
            "trades": self.trades,
            "partial_buys": self.partials,
            "retried_exits": self.retries,
            "active_days": len(self.active_days),
            "win_rate": self.wins / self.trades if self.trades else None,
            "buy": float(self.buy),
            "gross": float(self.gross),
            "fees": float(self.fees),
            "slippage": float(self.slip),
            "net": net,
            "net_bp": net * 10000 / float(self.buy) if self.buy else None,
            "return": net / initial,
            "sharpe": float(np.sqrt(252) * r.mean() / vol) if vol else None,
            "sortino": float(np.sqrt(252) * r.mean() / down) if down else None,
            "annual_vol": float(vol * np.sqrt(252)) if vol is not None else None,
            "drawdown": float((1 - curve / np.maximum.accumulate(curve)).max()),
            "exposure": float(self.positions.mean() / initial),
            "turnover": float(2 * self.buy + self.gross) / initial,
            "daily_net": daily_mean(pnl),
            "daily_pnl": pnl.round(8).tolist(),
        }


def screen(stage: str, results: dict, order: list[str]) -> list[str]:
    """Only training ranks candidates. The remaining stages can veto, not rerank."""
    if stage not in ("train", "validation", "review"):
        raise ValueError("Unknown stage")
    train = stage == "train"
    base = results["always"]["account"]
    if base["net_bp"] is None:
        raise ValueError("Missing benchmark")
    passed = []
    for name in order:
        item = results[name]
        p, a = item["prediction"], item["account"]
        lift = p.get("lift_bp", {})
        checks = {
            "positive_lift": lift.get("value", 0) > 0,
            "gross_hurdle": p.get("mean_bp", 0) > 5,
            "coverage": a["trades"] >= (30 if train else 15)
            and a["active_days"] >= (15 if train else 10),
            "net": a["net"] > 0,
            "beats_account": a["return"] > base["return"],
            "beats_unit": a["net_bp"] is not None and a["net_bp"] > base["net_bp"],
        }
        if not train:
            checks["risk"] = (a["sharpe"] or 0) >= 1 and a["drawdown"] <= 0.1
        if stage == "review":
            checks["precision"] = all(
                (value.get("ci95") or [0])[0] > 0 for value in (lift, a["daily_net"])
            )
        item["checks"] = checks
        if all(checks.values()):
            passed.append(name)
    if train:
        passed.sort(key=lambda k: -(results[k]["account"]["sharpe"] or 0))
        return passed[:2]
    return passed[:1]
