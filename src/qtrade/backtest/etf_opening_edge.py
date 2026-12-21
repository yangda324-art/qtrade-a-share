"""Execution-aligned targets and paired comparisons for the opening study."""

from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal

import numpy as np

from qtrade.backtest.etf_bos import INITIAL_CASH
from qtrade.backtest.etf_bos_participation import Basket
from qtrade.backtest.etf_intraday_momentum import replay_day
from qtrade.backtest.etf_momentum_stats import _interval, blocks
from qtrade.data.research_etf_flow import FlowBar
from qtrade.execution.etf_participation import Band, _slice, buy_intent
from qtrade.strategies.etf_opening_edge import ARMS, Forecast

FEATURES = ("momentum", "opening")


def estimated_cost_bp(bar: FlowBar, cash: Decimal, ceiling: int) -> float | None:
    """Only the 14:30 bar and known constraints, never the eventual fills."""
    quantity = min(buy_intent(bar, min(cash, INITIAL_CASH)), ceiling)
    if not quantity:
        return None
    planned = _slice(bar.close, quantity)
    return float(20000 * (planned.fee + planned.slippage) / planned.notional)


def shadow_bp(bars: tuple[FlowBar, ...], band: Band, ceiling: int) -> float | None:
    """Constant starting cash, including retries. No fill is a missing label."""
    ledger = replay_day(bars, band, INITIAL_CASH, ceiling, active=True)
    if not ledger.trades:
        return None
    (trade,) = ledger.trades
    return float(10000 * trade["gross"] / trade["entry"]["notional"])


def fit(rows: list[dict]) -> dict:
    usable = [r for r in rows if r["gross_bp"] is not None]
    if not usable:
        raise ValueError("No training labels")
    y = np.array([r["gross_bp"] for r in usable], dtype=float)
    result = {"n": len(usable), "mean": float(y.mean())}
    for key in FEATURES:
        x = np.array([r[key] for r in usable], dtype=float)
        dx = x - x.mean()
        if not np.isfinite(dx).all() or not np.isfinite(y).all() or not dx.any():
            raise ValueError("Invalid training design")
        slope = float(dx @ (y - y.mean()) / (dx @ dx))
        result[key] = asdict(Forecast(float(y.mean() - slope * x.mean()), slope))
    return result


def _ratios(num: np.ndarray, den: np.ndarray, draws: np.ndarray) -> np.ndarray:
    # Index zero is the original sample. Keep the *same* dates in both arms.
    top = np.r_[num.sum(), num[draws].sum(axis=1)]
    bottom = np.r_[den.sum(), den[draws].sum(axis=1)]
    return np.divide(top, bottom, out=np.full(len(top), np.nan), where=bottom > 0)


def _summary(samples: np.ndarray) -> dict:
    return _interval(samples[0], samples[1:])


def predictive_scores(rows: list[dict], days: tuple[str, ...], training: dict) -> dict:
    index = {day: i for i, day in enumerate(days)}
    errors = {k: np.zeros(len(days)) for k in ("mean", *FEATURES)}
    count = 0
    for row in rows:
        if row["gross_bp"] is None:
            continue
        count += 1
        for key, values in errors.items():
            prediction = training["mean"] if key == "mean" else row[key + "_forecast"]
            values[index[row["day"]]] += (row["gross_bp"] - prediction) ** 2
    draws = blocks(len(days))

    def gain(key: str, reference: str) -> dict:
        return _summary(1 - _ratios(errors[key], errors[reference], draws))

    return {
        "n": count,
        "missing": len(rows) - count,
        "r2": {k: gain(k, "mean") for k in FEATURES},
        "opening_gain_vs_momentum": gain("opening", "momentum"),
    }


def portfolio_scores(
    baskets: dict[str, Basket], days: tuple[str, ...], names: dict[str, str]
) -> dict:
    index = {day: i for i, day in enumerate(days)}
    draws = blocks(len(days))
    accounts, returns = {}, {}
    for key in ARMS:
        basket = baskets[key]
        report = basket.report(len(names))
        net, buys = np.zeros((2, len(days)))
        theme = Decimal(0)
        forecast_value = cost_estimate = Decimal(0)
        for trade in basket.trades:
            i = index[trade["entry_end"].date().isoformat()]
            value = trade["entry"]["notional"]
            buys[i] += float(value)
            net[i] += float(trade["net"])
            if "创新药" in names[trade["symbol"]]:
                theme += trade["net"]
            forecast_value += value * Decimal(str(trade["forecast_bp"]))
            cost_estimate += value * Decimal(str(trade["estimated_cost_bp"]))
        total = sum((t["entry"]["notional"] for t in basket.trades), Decimal(0))
        returns[key] = _ratios(net * 10000, buys, draws)
        accounts[key] = {
            **report,
            "buy_notional": total,
            "days_traded": int(np.count_nonzero(buys)),
            "signals": len(basket.trades) + sum(basket.skips.values()),
            "net_bp": _summary(returns[key]),
            "forecast_bp": float(forecast_value / total) if total else None,
            "estimated_cost_bp": float(cost_estimate / total) if total else None,
            "net_without_innovative_drugs": report["net"] - theme,
            "net_without_best_day": float(net.sum() - net.max()),
        }
    return {
        "accounts": accounts,
        "net_bp_gain": _summary(returns["opening_cost"] - returns["momentum"]),
    }


def decision(validation: dict, review: dict) -> dict:
    def positive(metric: dict, *, interval: bool = False) -> bool:
        if interval:
            return metric["ci95"] is not None and metric["ci95"][0] > 0
        return metric["value"] is not None and metric["value"] > 0

    prediction = trading = True
    for result in (validation, review):
        scores, accounts = result["prediction"], result["accounts"]
        prediction &= positive(scores["r2"]["opening"]) and positive(
            scores["opening_gain_vs_momentum"]
        )
        trading &= accounts["opening_cost"]["net"] > max(0, accounts["momentum"]["net"])
        trading &= positive(result["net_bp_gain"])
    return {
        "prediction": prediction
        and positive(review["prediction"]["opening_gain_vs_momentum"], interval=True),
        "trading": trading
        and positive(review["net_bp_gain"], interval=True)
        and positive(review["accounts"]["opening_cost"]["net_bp"], interval=True),
    }
