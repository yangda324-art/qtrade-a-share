"""Paired, date-level inference for two fixed ETF themes."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd

from qtrade.backtest.etf_bos_participation import Basket
from qtrade.backtest.etf_momentum_stats import blocks, daily_mean
from qtrade.backtest.etf_opening_edge import _ratios, _summary
from qtrade.strategies.etf_peer_momentum import ARMS, PEERS


def theme_scores(rows: list[dict], symbols: tuple[str, ...]) -> tuple[dict, dict]:
    """Keep a slot for every date. Missing outcomes never cause a re-ranking."""
    x = pd.DataFrame([r["moves"] for r in rows], columns=symbols, dtype=float)
    y = pd.DataFrame([r["gross_bp"] for r in rows], columns=symbols, dtype=float)
    active = np.array([r["skip"] is None for r in rows])
    complete = y.notna().all(axis=1).to_numpy()
    varies = (y.nunique(axis=1) > 1).to_numpy()
    eligible = active & complete & varies
    values = y.to_numpy()
    masks = {arm: np.array([[s in row[arm] for s in symbols] for row in rows]) for arm in ARMS}
    masks["middle"] = ~(masks["leaders"] | masks["laggards"])
    scores = {
        key: np.where(mask, values, 0).sum(axis=1) / np.maximum(1, mask.sum(axis=1))
        for key, mask in masks.items()
    }
    scores["peer_mean"] = values.mean(axis=1)
    scores["excess"] = scores["leaders"] - scores["peer_mean"]
    scores["spread"] = scores["leaders"] - scores["laggards"]
    rx, ry = x.rank(axis=1).to_numpy(), y.rank(axis=1).to_numpy()
    rx, ry = rx - rx.mean(axis=1, keepdims=True), ry - ry.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        scores["ic"] = (rx * ry).sum(axis=1) / np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1))
    rho = x.corr().to_numpy()[np.triu_indices(len(symbols), k=1)]
    counts = {
        "symbols": len(symbols),
        "min_distinct_moves": int(x.nunique(axis=1).min()),
        "mean_opening_corr": float(rho.mean()) if np.isfinite(rho).all() else None,
        "ties": sum(row["skip"] == "cutoff_tie" for row in rows),
        "missing_opening": sum(row["skip"] == "missing_opening" for row in rows),
        "missing_labels": int(y.isna().sum().sum()),
        "active_incomplete": int((active & ~complete).sum()),
        "active_flat": int((active & complete & ~varies).sum()),
        "eligible_days": int(eligible.sum()),
    }
    return {k: np.where(eligible, v, np.nan) for k, v in scores.items()}, counts


def prediction(rows: list[dict], days: tuple[str, ...]) -> dict:
    scores, counts = {}, {}
    for name, symbols in PEERS.items():
        group = [r for r in rows if r["theme"] == name]
        if tuple(r["day"] for r in group) != days:
            raise ValueError("Unpaired theme dates")
        scores[name], counts[name] = theme_scores(group, symbols)
    valid = np.logical_and.reduce([np.isfinite(s["ic"]) for s in scores.values()])
    draws = blocks(len(days))

    def stats(series: np.ndarray) -> dict:
        return _summary(_ratios(np.where(valid, series, 0), valid.astype(float), draws))

    pooled = {
        key: stats(np.mean([s[key] for s in scores.values()], axis=0)) for key in scores["health"]
    }
    return {
        "common_days": int(valid.sum()),
        "coverage": counts,
        "paired": pooled,
        "themes": {name: {k: stats(v) for k, v in s.items()} for name, s in scores.items()},
    }


def portfolios(baskets: dict[str, Basket], days: tuple[str, ...], size: int) -> dict:
    draws = blocks(len(days))
    index = {day: i for i, day in enumerate(days)}
    accounts, returns = {}, {}
    for arm in ARMS:
        basket = baskets[arm]
        report = basket.report(size)
        net, buys = np.zeros((2, len(days)))
        for trade in basket.trades:
            i = index[trade["entry_end"].date().isoformat()]
            net[i] += float(trade["net"])
            buys[i] += float(trade["entry"]["notional"])
        by_theme = {}
        for theme, symbols in PEERS.items():
            trades = [t for t in basket.trades if t["symbol"] in symbols]
            by_theme[theme] = {
                "trades": len(trades),
                "buys": sum((t["entry"]["notional"] for t in trades), Decimal(0)),
                "net": sum((t["net"] for t in trades), Decimal(0)),
            }
        if sum(t["net"] for t in by_theme.values()) != report["net"]:
            raise ValueError("Theme P&L mismatch")
        returns[arm] = _ratios(net * 10000, buys, draws)
        accounts[arm] = {
            **report,
            "themes": by_theme,
            "signals": len(basket.trades) + sum(basket.skips.values()),
            "days_traded": int(np.count_nonzero(buys)),
            "buy_notional": sum(t["buys"] for t in by_theme.values()),
            "net_bp": _summary(returns[arm]),
            "daily_net": daily_mean(net),
        }
    return {
        "accounts": accounts,
        "net_bp_difference": _summary(returns["leaders"] - returns["laggards"]),
    }


def decision(validation: dict, review: dict) -> dict:
    def lower_positive(item: dict) -> bool:
        return item["ci95"] is not None and item["ci95"][0] > 0

    predictive = profitable = True
    for result in (validation, review):
        for key in ("ic", "excess"):
            value = result["prediction"]["paired"][key]["value"]
            predictive &= value is not None and value > 0
        account = result["accounts"]["leaders"]
        profitable &= account["buy_notional"] > 0 and account["net"] > 0
    paired = review["prediction"]["paired"]
    leaders = review["accounts"]["leaders"]
    predictive &= lower_positive(paired["ic"]) and lower_positive(paired["excess"])
    profitable &= lower_positive(leaders["daily_net"]) and lower_positive(leaders["net_bp"])
    return {"prediction": predictive, "profit": profitable, "adopt": predictive and profitable}
