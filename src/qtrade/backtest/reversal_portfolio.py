"""Bounded offline cost diagnostics, not a tradeability-approved backtest."""
from __future__ import annotations

from dataclasses import asdict
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from qtrade.backtest.factor_portfolio import FactorPortfolioReport, run_factor_portfolio_backtest
from qtrade.backtest.reversal_research import validate_reversal_plan
from qtrade.data.research_audit import _inspect_frame


class _StudyLoader:
    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self.frames = frames

    def get_daily_bars(
        self, symbol: str, *, start: date, end: date, adjust: str, force_refresh: bool = False,
    ) -> pd.DataFrame:
        if adjust != "qfq" or force_refresh:
            raise ValueError("frozen qfq inputs only; no refresh")
        frame = self.frames[symbol]
        return frame[frame.date.between(pd.Timestamp(start), pd.Timestamp(end))].copy()


def _checked_frames(
    plan: dict[str, Any], frames: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex,
) -> dict[str, pd.DataFrame]:
    if (sessions.empty or sessions.has_duplicates or not sessions.is_monotonic_increasing
            or sessions.tz is not None or not sessions.equals(sessions.normalize())):
        raise ValueError("invalid shared session calendar")
    if set(frames) != set(plan["symbols"]):
        raise ValueError("input universe differs from plan")
    start = date.fromisoformat(plan["data_start"])
    end = date.fromisoformat(plan["periods"]["validation"]["end"])
    expected = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
    if expected.empty or len(expected) * len(frames) > plan["resource_limits"]["max_daily_rows"]:
        raise ValueError("empty or oversized study input")
    result = {}
    for symbol, source in frames.items():
        if len(source) > plan["resource_limits"]["max_daily_rows"]:
            raise ValueError("input exceeds row budget")
        # Remove reserved prices before validation, feature or portfolio work.
        frame = source.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame[frame.date.between(pd.Timestamp(start), pd.Timestamp(end))]
        checks, frame = _inspect_frame(frame, symbol=symbol, adjust="qfq", start=start, end=end)
        if checks["errors"]:
            raise ValueError(f"invalid study input {symbol}: {checks['errors']}")
        if (not pd.DatetimeIndex(frame.date).equals(expected) or (frame.volume <= 0).any()):
            raise ValueError(f"incomplete calendar or zero volume: {symbol}; stop, do not compress or filter")
        result[symbol] = frame.reset_index(drop=True)
    return result


def _summary(report: FactorPortfolioReport) -> dict[str, Any]:
    metrics = asdict(report.metrics)
    # This weight simulation has no actual fills or round-trip trade ledger.
    for name in ("win_rate", "profit_loss_ratio", "n_trades", "n_fills"):
        metrics[name] = None
    daily = np.array([day.net_return for day in report.days])
    if len(daily) < 2 or daily.std(ddof=1) <= 1e-12:
        metrics["sharpe"] = None
    daily_rf = 1.02 ** (1 / 252) - 1
    if not (daily < daily_rf).any():
        metrics["sortino"] = None
    return {
        "first_signal": report.days[0].signal_date.isoformat(),
        "first_execution": report.days[0].date.isoformat(),
        "last_valuation": report.days[-1].return_end_date.isoformat(),
        "holding_periods": len(report.days),
        "rebalances_with_turnover": report.rebalance_count,
        "gross_turnover_weight_sum": sum(d.turnover for d in report.days),
        "sum_cost_fractions_not_cumulative_return": report.total_cost_return,
        "holding_model": report.holding_model,
        "metrics": metrics,
    }


def run_reversal_portfolio_diagnostic(
    *, plan: dict[str, Any], protocol: dict[str, Any], frames: dict[str, pd.DataFrame],
    sessions: pd.DatetimeIndex,
) -> dict[str, Any]:
    """Only fixed train/validation scenarios; no ranking, tuning or order path."""
    validate_reversal_plan(plan)
    fixed = {
        "schema": "reversal_portfolio_diagnostic_v1", "factor": "ret_5", "direction": "low",
        "select_quantile": .2, "rebalance_sessions": 5, "rebalance_offset": 0,
        "cost_bps_per_gross_notional": [0, 10, 30], "initial_notional": 100000,
        "benchmark": "same_universe_equal_weight_same_rebalance_schedule_same_cost",
        "periods": ["train", "validation"],
    }
    if any(protocol.get(key) != value for key, value in fixed.items()):
        raise ValueError("unsupported portfolio protocol; no parameter search")
    loader = _StudyLoader(_checked_frames(plan, frames, sessions))
    periods = {}
    for name in protocol["periods"]:
        window = plan["periods"][name]
        common = dict(
            symbols=plan["symbols"], factor_name="ret_5", windows=[5], direction="low",
            start=date.fromisoformat(plan["data_start"]),
            evaluation_start=date.fromisoformat(window["start"]),
            end=date.fromisoformat(window["end"]), rebalance_days=5, rebalance_offset=0,
            initial_equity=100000., slippage_bps=0., respect_tradeability=False,
            adjust="qfq", loader=loader,
        )
        scenarios = []
        for bps in protocol["cost_bps_per_gross_notional"]:
            strategy = run_factor_portfolio_backtest(**common, fee_bps=bps, select_quantile=.2)
            reference = run_factor_portfolio_backtest(**common, fee_bps=bps, select_count=len(plan["symbols"]))
            if [(d.date, d.return_end_date) for d in strategy.days] != [(d.date, d.return_end_date) for d in reference.days]:
                raise ValueError("benchmark dates differ from strategy")
            scenarios.append({
                "cost_bps": bps, "strategy": _summary(strategy), "equal_weight": _summary(reference),
                "relative_wealth_return": strategy.metrics.final_equity / reference.metrics.final_equity - 1,
            })
        periods[name] = {"scenarios": scenarios, "cash_return_assumption": 0.}
    return {
        "schema": "reversal_portfolio_diagnostic_v1",
        "status": "exploratory_unverified_adjustment_and_execution",
        "adjustment_independently_verified": False, "tradability_verified": False,
        "reserved_test_evaluated": False,
        "evaluated_data_end": plan["periods"]["validation"]["end"],
        "symbols": plan["symbols"], "protocol": protocol, "periods": periods,
    }


def portfolio_diagnostic_to_markdown(report: dict[str, Any]) -> str:
    """A compact summary; detailed risk metrics remain in the JSON report."""
    lines = [
        "# Fixed Reversal Portfolio Cost Diagnostic", "",
        f"Status: `{report['status']}`. NOT an executable-profit claim.",
        "Reserved test evaluated: false. All figures use unverified frozen qfq inputs.", "",
        "| Period | Cost per gross notional | Strategy | Equal weight | Relative wealth | Strategy MDD | Gross turnover sum |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, period in report["periods"].items():
        for row in period["scenarios"]:
            m = row["strategy"]["metrics"]
            lines.append(
                f"| {name} | {row['cost_bps']} bp | {m['total_return']:.2%} | "
                f"{row['equal_weight']['metrics']['total_return']:.2%} | "
                f"{row['relative_wealth_return']:.2%} | {m['max_drawdown']:.2%} | "
                f"{row['strategy']['gross_turnover_weight_sum']:.2f}x |"
            )
    lines.extend(["", "## Assumptions", ""])
    lines.extend(f"- {item}" for item in report["protocol"]["assumptions"])
    lines.extend(["", "Trade count / trade win rate are unavailable (no fill ledger), not zero.", ""])
    return "\n".join(lines)
