"""回测绩效指标。

实现的指标：
- 总收益、年化收益、年化波动率、Sharpe、Sortino、Calmar
- 最大回撤（MDD）、回撤持续天数
- 完整交易数、成交笔数、胜率、盈亏比
- 期间换手率、平均/最大仓位暴露

口径：
- 无风险利率默认 2%（A 股 10 年期国债大致水平，可调）
- 年化天数 252（A 股交易日数）
- 收益序列基于权益曲线的日 close
- Sharpe/Sortino 基于日超额收益序列年化，不用年化收益直接除以波动率
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

import numpy as np
import pandas as pd

ANNUAL_DAYS = 252
BACKTEST_METRICS_MODEL = "daily_excess_round_trip_v1"


@dataclass
class Metrics:
    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    max_drawdown_duration_days: int
    win_rate: float
    profit_loss_ratio: float
    n_trades: int
    final_equity: float
    initial_equity: float
    raw: dict = field(default_factory=dict)
    n_fills: int = 0
    turnover: float = 0.0
    average_exposure: float = 0.0
    max_exposure: float = 0.0


def _equity_to_series(equity_curve: list[tuple[datetime, Decimal]]) -> pd.Series:
    if not equity_curve:
        return pd.Series(dtype=float)
    idx = pd.to_datetime([t for t, _ in equity_curve])
    vals = [float(v) for _, v in equity_curve]
    s = pd.Series(vals, index=idx).sort_index()
    # 同一天多 snapshot 时取最后一条
    return s.groupby(s.index.date).last()


def compute_metrics(
    equity_curve: list[tuple[datetime, Decimal]],
    *,
    trade_pnls: list[float] | None = None,
    fill_count: int = 0,
    traded_notional: float = 0.0,
    exposures: list[float] | None = None,
    risk_free: float = 0.02,
) -> Metrics:
    s = _equity_to_series(equity_curve)
    completed_trade_pnls = list(trade_pnls or [])
    clean_exposures = [float(value) for value in (exposures or []) if np.isfinite(value)]
    average_exposure = float(np.mean(clean_exposures)) if clean_exposures else 0.0
    max_exposure = float(np.max(clean_exposures)) if clean_exposures else 0.0
    average_equity = float(s.mean()) if len(s) else 0.0
    turnover = float(traded_notional) / average_equity if average_equity > 1e-12 else 0.0

    if len(s) < 2:
        equity = float(s.iloc[-1]) if len(s) else 0.0
        return Metrics(
            total_return=0.0,
            annual_return=0.0,
            annual_volatility=0.0,
            sharpe=0.0,
            sortino=0.0,
            calmar=0.0,
            max_drawdown=0.0,
            max_drawdown_duration_days=0,
            win_rate=0.0,
            profit_loss_ratio=0.0,
            n_trades=len(completed_trade_pnls),
            final_equity=equity,
            initial_equity=equity,
            raw={
                "risk_free_rate": risk_free,
                "daily_observations": 0,
                "traded_notional": float(traded_notional),
                "average_equity": average_equity,
                "turnover_definition": "gross_traded_notional/average_equity",
                "exposure_definition": "market_value/total_assets",
                "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252",
            },
            n_fills=int(fill_count),
            turnover=turnover,
            average_exposure=average_exposure,
            max_exposure=max_exposure,
        )

    init_eq = float(s.iloc[0])
    final_eq = float(s.iloc[-1])
    total_return = final_eq / init_eq - 1

    rets = s.pct_change().dropna()
    n_days = len(rets)
    annual_return = (1 + total_return) ** (ANNUAL_DAYS / max(n_days, 1)) - 1 if n_days else 0.0
    annual_vol = float(rets.std(ddof=1)) * np.sqrt(ANNUAL_DAYS) if n_days > 1 else 0.0

    daily_risk_free = (1 + risk_free) ** (1 / ANNUAL_DAYS) - 1 if risk_free > -1 else risk_free / ANNUAL_DAYS
    excess_rets = rets - daily_risk_free
    daily_vol = float(excess_rets.std(ddof=1)) if len(excess_rets) > 1 else 0.0
    sharpe = (
        float(excess_rets.mean()) / daily_vol * np.sqrt(ANNUAL_DAYS)
        if daily_vol > 1e-12
        else 0.0
    )

    downside = np.minimum(excess_rets.to_numpy(dtype=float), 0.0)
    downside_vol = float(np.sqrt(np.mean(np.square(downside))) * np.sqrt(ANNUAL_DAYS)) if len(downside) else 0.0
    annualized_excess = float(excess_rets.mean()) * ANNUAL_DAYS if len(excess_rets) else 0.0
    sortino = annualized_excess / downside_vol if downside_vol > 1e-12 else 0.0

    # 最大回撤
    running_max = s.cummax()
    drawdown = (s - running_max) / running_max
    mdd = float(drawdown.min()) if len(drawdown) else 0.0

    # 回撤持续天数：从峰值到最低
    if mdd < 0:
        end = drawdown.idxmin()
        peak_idx = s.loc[:end].idxmax()
        # 索引可能是 date 或 timestamp，统一转 datetime 算差
        peak = pd.Timestamp(peak_idx)
        trough = pd.Timestamp(end)
        mdd_days = (trough - peak).days
    else:
        mdd_days = 0

    calmar = annual_return / abs(mdd) if mdd < 0 else 0.0

    if completed_trade_pnls:
        wins = [p for p in completed_trade_pnls if p > 0]
        losses = [p for p in completed_trade_pnls if p < 0]
        win_rate = len(wins) / len(completed_trade_pnls)
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0
        plr = abs(avg_win / avg_loss) if avg_loss != 0 else 0.0
    else:
        win_rate = 0.0
        plr = 0.0

    return Metrics(
        total_return=total_return,
        annual_return=annual_return,
        annual_volatility=annual_vol,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=mdd,
        max_drawdown_duration_days=int(mdd_days),
        win_rate=win_rate,
        profit_loss_ratio=plr,
        n_trades=len(completed_trade_pnls),
        final_equity=final_eq,
        initial_equity=init_eq,
        raw={
            "risk_free_rate": risk_free,
            "daily_observations": n_days,
            "traded_notional": float(traded_notional),
            "average_equity": average_equity,
            "turnover_definition": "gross_traded_notional/average_equity",
            "exposure_definition": "market_value/total_assets",
            "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252",
        },
        n_fills=int(fill_count),
        turnover=turnover,
        average_exposure=average_exposure,
        max_exposure=max_exposure,
    )
