"""Fixed-hypothesis reversal diagnostics, deliberately without order simulation."""
from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from qtrade.backtest.factors import _daily_buckets, _daily_ics


def validate_reversal_plan(plan: dict[str, Any]) -> None:
    """Only the preregistered V1 hypothesis is supported, not a parameter grid."""
    if (plan["study_id"] != "short_term_reversal_v1" or plan["adjust"] != "qfq"
            or plan["signal"]["base_factor"] != "ret_5"
            or plan["signal"]["direction"] != "low"
            or plan["signal"]["lookback_sessions"] != 5
            or plan["signal"]["industry_neutral"] is not False
            or plan["primary_label"]["horizon_sessions"] != 5
            or plan["secondary_label_horizons"] != [1] or plan["groups"] != 5):
        raise ValueError("unsupported hypothesis: this runner implements the fixed reversal V1 plan only")
    symbols = plan["symbols"]
    if len(set(symbols)) != len(symbols) or not 5 <= len(symbols) <= 30:
        raise ValueError("reversal research requires 5-30 unique symbols")
    limits = plan["resource_limits"]
    if (limits["workers"] != 1 or not len(symbols) <= limits["max_symbols"] <= 30
            or not 1 <= limits["max_daily_rows"] <= 100_000):
        raise ValueError("unsupported resource budget")
    previous_end = None
    for name in ("train", "validation", "reserved_test"):
        window = plan["periods"][name]
        first, last = date.fromisoformat(window["start"]), date.fromisoformat(window["end"])
        if not date.fromisoformat(plan["data_start"]) <= first <= last <= date.fromisoformat(plan["data_end"]):
            raise ValueError("period outside study dates")
        if previous_end is not None and first <= previous_end:
            raise ValueError("study periods overlap or are unordered")
        previous_end = last


def _aligned_closes(
    frames: dict[str, pd.DataFrame], symbols: list[str], sessions: pd.DatetimeIndex,
) -> pd.DataFrame:
    if set(frames) != set(symbols):
        raise ValueError("input universe differs from the fixed plan")
    columns = {}
    for symbol in symbols:
        frame = frames[symbol].copy()
        frame["date"] = pd.to_datetime(frame["date"])
        # Discard the reserved period BEFORE computing features or labels.
        frame = frame[frame["date"].between(sessions[0], sessions[-1])]
        if frame["date"].duplicated().any() or not frame["date"].isin(sessions).all():
            raise ValueError(f"duplicate or non-session dates: {symbol}")
        frame = frame.set_index("date")
        close = pd.to_numeric(frame["close"], errors="raise")
        volume = pd.to_numeric(frame["volume"], errors="raise")
        if not np.isfinite(close).all() or not np.isfinite(volume).all() or (close <= 0).any() or (volume < 0).any():
            raise ValueError(f"invalid prices/volumes: {symbol}")
        columns[symbol] = close.where(volume > 0).reindex(sessions)
    return pd.DataFrame(columns, index=sessions)


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _diagnose_window(sample: pd.DataFrame, *, start: str, end: str) -> dict[str, Any]:
    part = sample[sample["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    feature_ok = part["factor"].notna()
    label_in_window = part["label_end_date"].notna() & (part["label_end_date"] <= pd.Timestamp(end))
    usable = part[feature_ok & label_in_window]
    scored = usable.dropna(subset=["target_return"])
    ics, rank_ics = _daily_ics(scored)
    valid_rank = rank_ics.dropna()

    # Determine groups from contemporaneous features, never from future label
    # availability. Days with incomplete group outcomes are omitted as a whole.
    groups = _daily_buckets(usable, groups=5)
    all_targets = groups.groupby("date")["target_return"].transform("count") == groups.groupby("date")["factor"].transform("size")
    groups = groups[all_targets]
    daily_returns = groups.groupby(["date", "bucket"])["target_return"].mean().unstack("bucket")
    buckets = {str(k): _finite(daily_returns[k].mean()) if k in daily_returns else None for k in range(1, 6)}
    spread = (daily_returns[5] - daily_returns[1]).mean() if {1, 5} <= set(daily_returns.columns) else np.nan
    return {
        "start": start, "end": end, "signal_sessions": int(part["date"].nunique()),
        "potential_observations": len(part), "missing_feature_observations": int((~feature_ok).sum()),
        "boundary_excluded_observations": int((feature_ok & ~label_in_window).sum()),
        "missing_label_observations": int(usable["target_return"].isna().sum()),
        "scored_observations": len(scored), "ic_days": len(valid_rank),
        "ic_mean": _finite(ics.mean()), "rank_ic_mean": _finite(valid_rank.mean()),
        "rank_ic_std": _finite(valid_rank.std(ddof=1)),
        "rank_ic_positive_fraction": float((valid_rank > 0).mean()) if len(valid_rank) else None,
        "rank_ic_by_quarter": {
            str(quarter): _finite(value)
            for quarter, value in valid_rank.groupby(pd.DatetimeIndex(valid_rank.index).to_period("Q")).mean().items()
        },
        "group_days": len(daily_returns), "group_mean_forward_returns": buckets,
        "top_minus_bottom": _finite(spread),
        "latest_label_end": scored["label_end_date"].max().date().isoformat() if len(scored) else None,
    }


def run_reversal_diagnostics(
    *, plan: dict[str, Any], frames: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex,
) -> dict[str, Any]:
    """Evaluate training and validation only, using fixed 5-session features."""
    validate_reversal_plan(plan)
    if sessions.tz is not None or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("sessions must be unique, sorted, timezone-naive market dates")
    sessions = sessions[(sessions >= pd.Timestamp(plan["data_start"])) & (
        sessions <= pd.Timestamp(plan["periods"]["validation"]["end"])
    )]
    if len(sessions) < 11 or len(sessions) * len(plan["symbols"]) > plan["resource_limits"]["max_daily_rows"]:
        raise ValueError("insufficient sessions or research row budget exceeded")
    close = _aligned_closes(frames, plan["symbols"], sessions)
    observed = close.notna()
    complete_history = observed.rolling(6, min_periods=6).sum().eq(6)
    past_return = (close / close.shift(5) - 1).where(complete_history)
    signal = -past_return.sub(past_return.mean(axis=1), axis=0)
    base = pd.DataFrame({
        "date": np.repeat(sessions.to_numpy(), len(close.columns)),
        "symbol": np.tile(close.columns.to_numpy(), len(sessions)),
        "factor": signal.to_numpy().ravel(),
    })
    results = {}
    for horizon in (5, 1):
        complete_future = observed.rolling(horizon + 1, min_periods=horizon + 1).sum().shift(-horizon).eq(horizon + 1)
        target = (close.shift(-horizon) / close - 1).where(complete_future)
        label_end = pd.Series(sessions, index=sessions).shift(-horizon)
        sample = base.assign(
            target_return=target.to_numpy().ravel(),
            label_end_date=np.repeat(label_end.to_numpy(), len(close.columns)),
        )
        results[str(horizon)] = {
            name: _diagnose_window(sample, **plan["periods"][name])
            for name in ("train", "validation")
        }
    return {
        "study_id": plan["study_id"], "status": "exploratory_unverified_adjustment",
        "reserved_test_evaluated": False, "adjustment_independently_verified": False,
        "evaluated_data_end": sessions[-1].date().isoformat(),
        "session_count": len(sessions), "universe_size": len(close.columns),
        "aligned_cells": int(close.size), "missing_or_zero_volume_cells": int(close.isna().sum().sum()),
        "primary_horizon_sessions": 5, "diagnostics": results,
        "limitations": [
            "Fixed availability universe, not point-in-time index membership; selection/survivorship bias remains.",
            "Frozen qfq cache is not independently verified against corporate actions or raw prices.",
            "Forward close returns are prediction labels, not executable PnL; no costs, fills, or short selling assumed.",
            "Overlapping 5-session labels are dependent; no iid significance or profitability claim is made.",
            "Missing labels can condition diagnostic coverage; future availability must never drive historical orders.",
            "Reserved test metrics are not computed. Prior use of those dates in older experiments is unknown.",
        ],
    }


def reversal_report_to_markdown(report: dict[str, Any]) -> str:
    """Render diagnostics without implying a tradeable return or final holdout result."""
    def number(value: float | None, *, percent: bool = False) -> str:
        return "N/A" if value is None else (f"{value:.3%}" if percent else f"{value:.4f}")

    lines = [
        "# Short-Term Reversal V1: Training / Validation Diagnostics", "",
        "Exploratory prediction diagnostics only. Not a trading backtest or profitability claim.", "",
        f"- Symbols: {report['universe_size']}; sessions: {report['session_count']}",
        f"- Last evaluated date: {report['evaluated_data_end']}",
        "- Primary horizon: 5 sessions; secondary: 1 session (not used for selection).",
        "- Reserved test: NOT evaluated. Adjustment basis: NOT independently verified.", "",
        "| Horizon | Period | Rank IC | IC | Rank IC std | Positive IC days | Top-Bottom label return | IC days | Group days |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for horizon, periods in report["diagnostics"].items():
        for name, stats in periods.items():
            lines.append(
                f"| {horizon} | {name} | {number(stats['rank_ic_mean'])} | {number(stats['ic_mean'])} | "
                f"{number(stats['rank_ic_std'])} | {number(stats['rank_ic_positive_fraction'], percent=True)} | "
                f"{number(stats['top_minus_bottom'], percent=True)} | {stats['ic_days']} | {stats['group_days']} |"
            )
    lines += ["", "## Primary-Horizon Group Returns", "", "| Period | G1 | G2 | G3 | G4 | G5 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, stats in report["diagnostics"]["5"].items():
        lines.append(f"| {name} | " + " | ".join(number(v, percent=True) for v in stats["group_mean_forward_returns"].values()) + " |")
    lines += ["", "## Primary-Horizon Stability", "", "| Period | Quarter | Mean Rank IC |", "| --- | --- | ---: |"]
    for name, stats in report["diagnostics"]["5"].items():
        for quarter, value in stats["rank_ic_by_quarter"].items():
            lines.append(f"| {name} | {quarter} | {number(value)} |")
    lines += ["", "## Coverage", "", "| Horizon | Period | Potential rows | Warm-up / missing features | Boundary excluded | Missing labels | Scored |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for horizon, periods in report["diagnostics"].items():
        for name, stats in periods.items():
            lines.append(f"| {horizon} | {name} | {stats['potential_observations']} | {stats['missing_feature_observations']} | {stats['boundary_excluded_observations']} | {stats['missing_label_observations']} | {stats['scored_observations']} |")
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"
