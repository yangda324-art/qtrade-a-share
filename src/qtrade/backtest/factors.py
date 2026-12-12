"""Factor mining helpers for historical research.

This module is deliberately model-free: it generates simple price/volume factors
from historical bars and evaluates them against future returns with an
purged training / validation split. It does not trade, simulate orders, or touch
runtime state.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from qtrade.core.time import utcnow

if TYPE_CHECKING:
    from qtrade.data.loader import DataLoader


def get_loader() -> DataLoader:
    """Keep offline factor imports free of default-loader IO side effects."""
    from qtrade.data.loader import get_loader as default_loader

    return default_loader()


@dataclass(frozen=True)
class FactorWindowScore:
    n_obs: int
    ic: float
    rank_ic: float
    top_return: float
    bottom_return: float
    spread_return: float
    n_ic_dates: int = 0
    n_spread_dates: int = 0


@dataclass(frozen=True)
class FactorScore:
    name: str
    expression: str
    horizon_days: int
    train: FactorWindowScore
    test: FactorWindowScore
    train_start: date | None
    train_end: date | None
    test_start: date | None
    test_end: date | None

    @property
    def stable_rank_ic_sign(self) -> bool:
        return (
            math.isfinite(self.train.rank_ic)
            and math.isfinite(self.test.rank_ic)
            and self.train.rank_ic * self.test.rank_ic > 0
        )

    def to_row(self) -> dict[str, Any]:
        return {
            "factor": self.name,
            "expression": self.expression,
            "horizon_days": self.horizon_days,
            "train_start": self.train_start.isoformat() if self.train_start else "",
            "train_end": self.train_end.isoformat() if self.train_end else "",
            "test_start": self.test_start.isoformat() if self.test_start else "",
            "test_end": self.test_end.isoformat() if self.test_end else "",
            "train_n": self.train.n_obs,
            "test_n": self.test.n_obs,
            "train_ic": self.train.ic,
            "test_ic": self.test.ic,
            "train_rank_ic": self.train.rank_ic,
            "test_rank_ic": self.test.rank_ic,
            "train_spread_return": self.train.spread_return,
            "test_spread_return": self.test.spread_return,
            "stable_rank_ic_sign": self.stable_rank_ic_sign,
            "train_ic_dates": self.train.n_ic_dates,
            "test_ic_dates": self.test.n_ic_dates,
            "train_spread_dates": self.train.n_spread_dates,
            "test_spread_dates": self.test.n_spread_dates,
        }


@dataclass(frozen=True)
class FactorMiningReport:
    symbols: list[str]
    start: date
    end: date
    horizon_days: int
    train_ratio: float
    rows: list[FactorScore]
    generated_at: datetime = field(default_factory=utcnow)
    sort_by: str = "train_rank_ic_abs"

    @property
    def best_by_train_rank_ic_abs(self) -> FactorScore | None:
        valid = [row for row in self.rows if math.isfinite(row.train.rank_ic)]
        return max(valid, key=lambda row: abs(row.train.rank_ic), default=None)

    @property
    def best_by_test_rank_ic_abs(self) -> FactorScore | None:
        """Exploratory validation statistic, not an independent test selection."""
        valid = [row for row in self.rows if math.isfinite(row.test.rank_ic)]
        return max(valid, key=lambda row: abs(row.test.rank_ic), default=None)


@dataclass(frozen=True)
class FactorLayerBucket:
    bucket: int
    n_obs: int
    avg_forward_return: float


@dataclass(frozen=True)
class FactorLayerWindow:
    n_obs: int
    rank_ic: float
    top_return: float
    bottom_return: float
    spread_return: float
    monotonicity: float
    turnover: float
    buckets: list[FactorLayerBucket]
    n_ic_dates: int = 0
    n_layer_dates: int = 0


@dataclass(frozen=True)
class FactorLayerReport:
    symbols: list[str]
    factor: str
    expression: str
    start: date
    end: date
    horizon_days: int
    train_ratio: float
    groups: int
    train: FactorLayerWindow
    test: FactorLayerWindow
    generated_at: datetime = field(default_factory=utcnow)

    @property
    def stable_spread_sign(self) -> bool:
        return (
            math.isfinite(self.train.spread_return)
            and math.isfinite(self.test.spread_return)
            and self.train.spread_return * self.test.spread_return > 0
        )

    def to_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for window_name, window in (("train", self.train), ("test", self.test)):
            for bucket in window.buckets:
                rows.append(
                    {
                        "factor": self.factor,
                        "expression": self.expression,
                        "window": window_name,
                        "bucket": bucket.bucket,
                        "n_obs": bucket.n_obs,
                        "avg_forward_return": bucket.avg_forward_return,
                        "rank_ic": window.rank_ic,
                        "top_return": window.top_return,
                        "bottom_return": window.bottom_return,
                        "spread_return": window.spread_return,
                        "monotonicity": window.monotonicity,
                        "turnover": window.turnover,
                        "stable_spread_sign": self.stable_spread_sign,
                        "ic_dates": window.n_ic_dates,
                        "layer_dates": window.n_layer_dates,
                        "evaluation_basis": "daily_cross_section_v2",
                        "test_role": "validation",
                    }
                )
        return rows


def run_factor_mining(
    *,
    symbols: list[str],
    start: date,
    end: date,
    windows: list[int] | None = None,
    horizon_days: int = 5,
    train_ratio: float = 0.7,
    include_interactions: bool = False,
    max_interactions: int = 50,
    loader: DataLoader | None = None,
) -> FactorMiningReport:
    if not symbols:
        raise ValueError("至少需要一个标的")
    symbols = list(dict.fromkeys(symbols))
    if len(symbols) < 3:
        raise ValueError("横截面 IC 至少需要 3 个不同标的；单股请使用 factor-backtest")
    if horizon_days <= 0:
        raise ValueError("horizon_days 必须为正数")
    if not 0.1 <= train_ratio <= 0.9:
        raise ValueError("train_ratio 必须在 0.1-0.9 之间")
    windows = sorted(set(windows or [5, 20, 60]))
    if any(window <= 1 for window in windows):
        raise ValueError("window 必须大于 1")

    loader = loader or get_loader()
    factor_data = _load_factor_data(
        symbols=symbols,
        start=start,
        end=end,
        windows=windows,
        horizon_days=horizon_days,
        loader=loader,
    )
    candidates = build_factor_candidates(
        factor_data,
        include_interactions=include_interactions,
        max_interactions=max_interactions,
    )
    rows = [
        evaluate_factor(
            factor_data,
            name=name,
            values=values,
            expression=expression,
            horizon_days=horizon_days,
            train_ratio=train_ratio,
        )
        for name, (expression, values) in candidates.items()
    ]
    rows = [row for row in rows if row.train.n_obs > 0 and row.test.n_obs > 0]
    return FactorMiningReport(
        symbols=list(symbols),
        start=start,
        end=end,
        horizon_days=horizon_days,
        train_ratio=train_ratio,
        rows=sort_factor_scores(rows),
    )


def run_factor_layering(
    *,
    symbols: list[str],
    factor_name: str,
    start: date,
    end: date,
    windows: list[int] | None = None,
    horizon_days: int = 5,
    train_ratio: float = 0.7,
    groups: int = 5,
    include_interactions: bool = False,
    max_interactions: int = 50,
    loader: DataLoader | None = None,
) -> FactorLayerReport:
    if not symbols:
        raise ValueError("至少需要一个标的")
    symbols = list(dict.fromkeys(symbols))
    if len(symbols) < max(3, groups):
        raise ValueError("横截面分层至少需要 3 个不同标的，且标的数不能少于 groups")
    if not factor_name:
        raise ValueError("factor_name 不能为空")
    if horizon_days <= 0:
        raise ValueError("horizon_days 必须为正数")
    if groups < 2:
        raise ValueError("groups 必须至少为 2")
    if not 0.1 <= train_ratio <= 0.9:
        raise ValueError("train_ratio 必须在 0.1-0.9 之间")
    windows = sorted(set(windows or [5, 20, 60]))
    if any(window <= 1 for window in windows):
        raise ValueError("window 必须大于 1")

    loader = loader or get_loader()
    factor_data = _load_factor_data(
        symbols=symbols,
        start=start,
        end=end,
        windows=windows,
        horizon_days=horizon_days,
        loader=loader,
    )
    candidates = build_factor_candidates(
        factor_data,
        include_interactions=include_interactions,
        max_interactions=max_interactions,
    )
    if factor_name not in candidates:
        raise ValueError(f"未知因子：{factor_name}（可用示例：{list(candidates)[:12]}）")
    expression, values = candidates[factor_name]
    sample = _factor_sample(factor_data, values)
    train, test = _split_by_date(
        sample, train_ratio=train_ratio,
        split_date=_validation_start(factor_data, train_ratio=train_ratio),
    )
    return FactorLayerReport(
        symbols=list(symbols),
        factor=factor_name,
        expression=expression,
        start=start,
        end=end,
        horizon_days=horizon_days,
        train_ratio=train_ratio,
        groups=groups,
        train=_layer_window(train, groups=groups),
        test=_layer_window(test, groups=groups),
    )


def build_factor_candidates(
    factor_data: pd.DataFrame,
    *,
    include_interactions: bool = False,
    max_interactions: int = 50,
) -> dict[str, tuple[str, pd.Series]]:
    base_cols = [
        col
        for col in factor_data.columns
        if col not in {"date", "symbol", "target_return", "label_end_date"}
    ]
    candidates: dict[str, tuple[str, pd.Series]] = {}
    for col in base_cols:
        s = factor_data[col].astype(float)
        candidates[col] = (col, s)
        candidates[f"{col}__square"] = (f"{col}^2", s.pow(2))
        candidates[f"{col}__signed_square"] = (f"{col}*abs({col})", s * s.abs())

    if include_interactions:
        for idx, (left, right) in enumerate(combinations(base_cols, 2)):
            if idx >= max_interactions:
                break
            name = f"{left}__x__{right}"
            candidates[name] = (f"{left}*{right}", factor_data[left].astype(float) * factor_data[right].astype(float))
    return candidates


def compute_factor_series(
    df: pd.DataFrame,
    *,
    factor_name: str,
    windows: list[int] | None = None,
    include_interactions: bool = False,
    max_interactions: int = 50,
) -> pd.Series:
    """Compute one factor series from historical bars.

    The returned series is aligned to ``df`` rows and uses only information from
    each row and earlier rows. It is safe for strategy code to call this on
    ``ctx.history``.
    """
    if df.empty:
        return pd.Series(dtype=float)
    windows = sorted(set(windows or [5, 20, 60]))
    if any(window <= 1 for window in windows):
        raise ValueError("window 必须大于 1")
    factor_data = _build_symbol_factor_data(df, windows=windows, horizon_days=1)
    candidates = build_factor_candidates(
        factor_data,
        include_interactions=include_interactions,
        max_interactions=max_interactions,
    )
    if factor_name not in candidates:
        raise ValueError(f"未知因子：{factor_name}（可用示例：{list(candidates)[:12]}）")
    return candidates[factor_name][1]


def compute_latest_factor_value(
    df: pd.DataFrame,
    *,
    factor_name: str,
    windows: list[int] | None = None,
    include_interactions: bool = False,
    max_interactions: int = 50,
) -> float:
    """Compute only the latest value of one factor from chronological bars."""
    if df.empty:
        return float("nan")
    resolved_windows = sorted(set(windows or [5, 20, 60]))
    if any(window <= 1 for window in resolved_windows):
        raise ValueError("window 必须大于 1")

    candidate_names = _factor_candidate_names(
        resolved_windows,
        include_interactions=include_interactions,
        max_interactions=max_interactions,
    )
    if factor_name not in candidate_names:
        raise ValueError(f"未知因子：{factor_name}（可用示例：{candidate_names[:12]}）")

    if "__x__" in factor_name:
        left, right = factor_name.split("__x__", 1)
        components = (left, right)
        transform = "interaction"
    elif factor_name.endswith("__signed_square"):
        components = (factor_name.removesuffix("__signed_square"),)
        transform = "signed_square"
    elif factor_name.endswith("__square"):
        components = (factor_name.removesuffix("__square"),)
        transform = "square"
    else:
        components = (factor_name,)
        transform = "raw"

    required_rows = max(_factor_window(component) for component in components) + 1
    work = df.tail(required_rows).copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"])
        work = work.sort_values("date").reset_index(drop=True)
    values = [_latest_base_factor_value(work, component) for component in components]
    if transform == "interaction":
        return values[0] * values[1]
    if transform == "square":
        return values[0] ** 2
    if transform == "signed_square":
        return values[0] * abs(values[0])
    return values[0]


def _factor_candidate_names(
    windows: list[int],
    *,
    include_interactions: bool,
    max_interactions: int,
) -> list[str]:
    base_names = [
        f"{prefix}_{window}"
        for window in windows
        for prefix in ("ret", "volatility", "ma_gap", "volume_ratio", "range_mean")
    ]
    names = [
        name
        for base_name in base_names
        for name in (base_name, f"{base_name}__square", f"{base_name}__signed_square")
    ]
    if include_interactions:
        for idx, (left, right) in enumerate(combinations(base_names, 2)):
            if idx >= max_interactions:
                break
            names.append(f"{left}__x__{right}")
    return names


def _factor_window(factor_name: str) -> int:
    _, separator, window = factor_name.rpartition("_")
    if not separator:
        raise ValueError(f"无法解析因子窗口：{factor_name}")
    return int(window)


def _latest_base_factor_value(df: pd.DataFrame, factor_name: str) -> float:
    prefix, _, _ = factor_name.rpartition("_")
    window = _factor_window(factor_name)
    close = df["close"].astype(float)
    if prefix == "ret":
        return float(close.pct_change(window).iloc[-1])
    if prefix == "volatility":
        return float(close.pct_change().rolling(window).std().iloc[-1])
    if prefix == "ma_gap":
        return float(close.iloc[-1] / close.rolling(window).mean().iloc[-1] - 1)
    if prefix == "volume_ratio":
        volume = df["volume"].astype(float)
        return float(volume.iloc[-1] / volume.rolling(window).mean().iloc[-1] - 1)
    if prefix == "range_mean":
        daily_range = (df["high"].astype(float) - df["low"].astype(float)) / close
        return float(daily_range.rolling(window).mean().iloc[-1])
    raise ValueError(f"未知基础因子：{factor_name}")


def evaluate_factor(
    factor_data: pd.DataFrame,
    *,
    name: str,
    values: pd.Series,
    expression: str,
    horizon_days: int,
    train_ratio: float,
) -> FactorScore:
    sample = _factor_sample(factor_data, values)
    train, test = _split_by_date(
        sample, train_ratio=train_ratio,
        split_date=_validation_start(factor_data, train_ratio=train_ratio),
    )
    return FactorScore(
        name=name,
        expression=expression,
        horizon_days=horizon_days,
        train=_score_window(train),
        test=_score_window(test),
        train_start=_min_date(train),
        train_end=_max_date(train),
        test_start=_min_date(test),
        test_end=_max_date(test),
    )


def sort_factor_scores(rows: list[FactorScore], *, sort_by: str = "train_rank_ic_abs") -> list[FactorScore]:
    key_func = _FACTOR_SORT_KEYS.get(sort_by)
    if key_func is None:
        raise ValueError(f"未知因子排序指标：{sort_by}（可用：{list(_FACTOR_SORT_KEYS)}）")
    return sorted(
        rows, key=lambda row: key_func(row) if math.isfinite(key_func(row)) else -math.inf,
        reverse=True,
    )


def limit_factor_report(report: FactorMiningReport, *, top: int | None) -> FactorMiningReport:
    if top is None or top <= 0:
        return report
    return replace(report, rows=report.rows[:top])


def sort_factor_report(report: FactorMiningReport, *, sort_by: str = "train_rank_ic_abs") -> FactorMiningReport:
    return replace(report, rows=sort_factor_scores(report.rows, sort_by=sort_by), sort_by=sort_by)


def factor_report_to_markdown(report: FactorMiningReport) -> str:
    lines = [
        "# 因子挖掘报告",
        "",
        f"- 生成时间: {report.generated_at.isoformat()}",
        f"- 标的: {','.join(report.symbols)}",
        f"- 区间: {report.start.isoformat()} → {report.end.isoformat()}",
        f"- 预测目标: 未来 {report.horizon_days} 根日线的收盘到收盘收益（非成交收益）",
        f"- 日期切分: {report.train_ratio:.0%} 训练 / {1 - report.train_ratio:.0%} 验证；跨界训练标签已剔除",
        f"- 排序依据: {report.sort_by}",
        "- 统计口径: daily_cross_section_v2；逐日横截面 IC/Rank IC 和分组收益，再按日期等权平均",
        "- 无效日期跳过；nan 表示不可计算，不是零收益；5 组完整的日期才计入 Top-Bottom",
        "- test 字段为验证集；若据此选因子或调参，必须另留未查看的最终测试区间",
        "- Top-Bottom 未扣成本、未计可交易性，不代表可实现的多空收益；旧版混合统计不可直接比较",
    ]
    best = report.best_by_train_rank_ic_abs
    if best:
        lines.append(f"- 训练集 Rank IC 绝对值最高（当前表内）: {best.name} ({best.train.rank_ic:.4f})")
    if report.sort_by.startswith("test_"):
        lines.append("- 警告: 本报告按验证集排序，仅用于探索，不是独立样本外检验")
    lines.extend(
        [
            "",
            "| 因子 | 表达式 | 训练 Rank IC | 验证 Rank IC | 验证 IC | 验证 Top-Bottom | 同向 | 验证 N | IC天数(训练/验证) | 分组天数(训练/验证) |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |",
        ]
    )
    for row in report.rows:
        lines.append(
            "| "
            f"{row.name} | "
            f"{row.expression} | "
            f"{row.train.rank_ic:.4f} | "
            f"{row.test.rank_ic:.4f} | "
            f"{row.test.ic:.4f} | "
            f"{row.test.spread_return:.4%} | "
            f"{'yes' if row.stable_rank_ic_sign else 'no'} | "
            f"{row.test.n_obs} | "
            f"{row.train.n_ic_dates}/{row.test.n_ic_dates} | "
            f"{row.train.n_spread_dates}/{row.test.n_spread_dates} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_factor_report_markdown(report: FactorMiningReport, path: str | Path) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(factor_report_to_markdown(report), encoding="utf-8")
    return out


def write_factor_report_csv(report: FactorMiningReport, path: str | Path) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {**row.to_row(), "evaluation_basis": "daily_cross_section_v2",
         "sort_by": report.sort_by, "test_role": "validation"}
        for row in report.rows
    ]
    fieldnames = list(rows[0]) if rows else []
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out


def factor_layer_report_to_markdown(report: FactorLayerReport) -> str:
    lines = [
        "# 因子分层验证报告",
        "",
        f"- 生成时间: {report.generated_at.isoformat()}",
        f"- 标的: {','.join(report.symbols)}",
        f"- 因子: {report.factor}",
        f"- 表达式: {report.expression}",
        f"- 区间: {report.start.isoformat()} → {report.end.isoformat()}",
        f"- 预测目标: 未来 {report.horizon_days} 根日线的收盘到收盘收益（非成交收益）",
        f"- 分组数: {report.groups}",
        f"- 日期切分: {report.train_ratio:.0%} 训练 / {1 - report.train_ratio:.0%} 验证；跨界训练标签已剔除",
        "- daily_cross_section_v2: 每日独立分组，收益按日期等权；相同因子值不强行拆组",
        "- 无法完整分组的日期跳过；nan 表示不可计算；test 字段为验证集，并非最终独立测试",
        "- Top-Bottom 未扣成本、未计可交易性；Top 换手为相邻有效日成员集合变化率，非成交换手",
        f"- 验证 Top-Bottom: {report.test.spread_return:.4%}",
        f"- 验证 Top 成员变化率: {report.test.turnover:.2%}",
        f"- 训练/验证价差同向: {'yes' if report.stable_spread_sign else 'no'}",
        "",
        "| 样本 | Rank IC | Top | Bottom | Top-Bottom | 单调性 | 成员变化率 | N | IC天数 | 分组天数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _layer_summary_row("train", report.train),
        _layer_summary_row("validation", report.test),
        "",
        "| 样本 | 分组 | N | 平均未来收益 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for window_name, window in (("train", report.train), ("validation", report.test)):
        for bucket in window.buckets:
            lines.append(
                "| "
                f"{window_name} | "
                f"{bucket.bucket} | "
                f"{bucket.n_obs} | "
                f"{bucket.avg_forward_return:.4%} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_factor_layer_report_markdown(report: FactorLayerReport, path: str | Path) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(factor_layer_report_to_markdown(report), encoding="utf-8")
    return out


def write_factor_layer_report_csv(report: FactorLayerReport, path: str | Path) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = report.to_rows()
    fieldnames = list(rows[0]) if rows else []
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out


def _load_factor_data(
    *,
    symbols: list[str],
    start: date,
    end: date,
    windows: list[int],
    horizon_days: int,
    loader: DataLoader,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for symbol in symbols:
        df = loader.get_daily_bars(symbol, start=start, end=end)
        if df.empty:
            continue
        frames.append(_build_symbol_factor_data(df, windows=windows, horizon_days=horizon_days))
    if not frames:
        raise ValueError("没有可用历史 K 线，无法挖掘因子")
    return pd.concat(frames, ignore_index=True)


def _factor_sample(factor_data: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    if "label_end_date" not in factor_data:
        raise ValueError("缺少 label_end_date，不能安全隔离未来收益标签")
    sample = pd.DataFrame(
        {
            "date": pd.to_datetime(factor_data["date"]).dt.date,
            "symbol": factor_data["symbol"],
            "factor": values,
            "target_return": factor_data["target_return"],
            "label_end_date": pd.to_datetime(factor_data["label_end_date"]).dt.date,
        }
    )
    sample = sample.replace([np.inf, -np.inf], np.nan).dropna()
    if sample.duplicated(["date", "symbol"]).any():
        raise ValueError("同日同标的存在重复样本，无法计算横截面指标")
    if (sample["label_end_date"] <= sample["date"]).any():
        raise ValueError("未来收益标签的结束日期必须晚于信号日期")
    return sample.sort_values(["date", "symbol"])


def _build_symbol_factor_data(df: pd.DataFrame, *, windows: list[int], horizon_days: int) -> pd.DataFrame:
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    close = work["close"].astype(float)
    volume = work["volume"].astype(float)
    one_day_return = close.pct_change()
    out = work[["date", "symbol"]].copy()
    for window in windows:
        out[f"ret_{window}"] = close.pct_change(window)
        out[f"volatility_{window}"] = one_day_return.rolling(window).std()
        out[f"ma_gap_{window}"] = close / close.rolling(window).mean() - 1
        out[f"volume_ratio_{window}"] = volume / volume.rolling(window).mean() - 1
        out[f"range_mean_{window}"] = ((work["high"].astype(float) - work["low"].astype(float)) / close).rolling(window).mean()
    out["target_return"] = close.shift(-horizon_days) / close - 1
    out["label_end_date"] = work["date"].shift(-horizon_days)
    return out


def _validation_start(factor_data: pd.DataFrame, *, train_ratio: float) -> date | None:
    # Fix the boundary before factor-specific warm-up/NaN removal so candidates
    # with different windows are evaluated on the same calendar split.
    eligible = factor_data["target_return"].replace([np.inf, -np.inf], np.nan).notna()
    unique_dates = sorted(pd.to_datetime(factor_data.loc[eligible, "date"]).dt.date.dropna().unique())
    if len(unique_dates) < 2:
        return None
    split_idx = int(len(unique_dates) * train_ratio)
    split_idx = min(max(split_idx, 1), len(unique_dates) - 1)
    return unique_dates[split_idx]


def _split_by_date(
    sample: pd.DataFrame, *, train_ratio: float, split_date: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "label_end_date" not in sample:
        raise ValueError("缺少 label_end_date，不能安全隔离未来收益标签")
    split_date = split_date or _validation_start(sample, train_ratio=train_ratio)
    if split_date is None:
        return sample.iloc[0:0], sample.iloc[0:0]
    train_mask = (sample["date"] < split_date) & (sample["label_end_date"] < split_date)
    return sample[train_mask], sample[sample["date"] >= split_date]


def _daily_corr(factor: pd.Series, target: pd.Series, dates: pd.Series) -> pd.Series:
    centered_factor = factor - factor.groupby(dates).transform("mean")
    centered_target = target - target.groupby(dates).transform("mean")
    numerator = (centered_factor * centered_target).groupby(dates).sum()
    denominator = np.sqrt(
        centered_factor.pow(2).groupby(dates).sum()
        * centered_target.pow(2).groupby(dates).sum()
    )
    result = numerator / denominator.where(denominator > 0)
    valid = (
        (factor.groupby(dates).count() >= 3)
        & (factor.groupby(dates).nunique() >= 2)
        & (target.groupby(dates).nunique() >= 2)
    )
    return result.where(valid).clip(-1, 1)


def _daily_ics(sample: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    factor = sample["factor"].astype(float)
    target = sample["target_return"].astype(float)
    dates = sample["date"]
    return (
        _daily_corr(factor, target, dates),
        _daily_corr(factor.groupby(dates).rank(), target.groupby(dates).rank(), dates),
    )


def _daily_buckets(sample: pd.DataFrame, *, groups: int) -> pd.DataFrame:
    grouped = sample.copy()
    ranks = grouped.groupby("date")["factor"].rank(pct=True, method="average")
    grouped["bucket"] = np.ceil(ranks * groups).clip(1, groups).astype(int)
    # Equal values stay together. Skip days without every bucket rather than
    # inventing an ordering among tied stocks or treating empty groups as zero.
    complete = grouped.groupby("date")["bucket"].transform("nunique") == groups
    return grouped[complete]


def _layer_window(sample: pd.DataFrame, *, groups: int) -> FactorLayerWindow:
    _, rank_ics = _daily_ics(sample)
    grouped = _daily_buckets(sample, groups=groups)
    bucket_rows: list[FactorLayerBucket] = []
    for bucket in range(1, groups + 1):
        part = grouped[grouped["bucket"] == bucket]
        bucket_rows.append(
            FactorLayerBucket(
                bucket=bucket,
                n_obs=len(part),
                avg_forward_return=_safe_mean(part.groupby("date")["target_return"].mean()),
            )
        )
    top = bucket_rows[-1].avg_forward_return
    bottom = bucket_rows[0].avg_forward_return
    bucket_numbers = pd.Series([row.bucket for row in bucket_rows], dtype=float)
    bucket_returns = pd.Series([row.avg_forward_return for row in bucket_rows], dtype=float)
    return FactorLayerWindow(
        n_obs=len(sample),
        rank_ic=_safe_mean(rank_ics),
        top_return=top,
        bottom_return=bottom,
        spread_return=top - bottom,
        monotonicity=_safe_corr(bucket_numbers, bucket_returns),
        turnover=_estimate_top_bucket_turnover(grouped, top_bucket=groups),
        buckets=bucket_rows,
        n_ic_dates=int(rank_ics.notna().sum()),
        n_layer_dates=grouped["date"].nunique(),
    )


def _estimate_top_bucket_turnover(sample: pd.DataFrame, *, top_bucket: int) -> float:
    dates = sorted(sample["date"].dropna().unique())
    if len(dates) < 2:
        return float("nan")
    top_by_date = {
        day: set(sample[(sample["date"] == day) & (sample["bucket"] == top_bucket)]["symbol"].astype(str))
        for day in dates
    }
    turnovers: list[float] = []
    prev = top_by_date[dates[0]]
    for day in dates[1:]:
        curr = top_by_date[day]
        union = prev | curr
        if union:
            turnovers.append(1 - len(prev & curr) / len(union))
        prev = curr
    return _safe_mean(pd.Series(turnovers, dtype=float))


def _score_window(sample: pd.DataFrame) -> FactorWindowScore:
    ics, rank_ics = _daily_ics(sample)
    grouped = _daily_buckets(sample, groups=5)
    daily_returns = grouped.groupby(["date", "bucket"])["target_return"].mean()
    top = _safe_mean(daily_returns[daily_returns.index.get_level_values("bucket") == 5])
    bottom = _safe_mean(daily_returns[daily_returns.index.get_level_values("bucket") == 1])
    return FactorWindowScore(
        n_obs=len(sample),
        ic=_safe_mean(ics),
        rank_ic=_safe_mean(rank_ics),
        top_return=top,
        bottom_return=bottom,
        spread_return=top - bottom,
        n_ic_dates=int(rank_ics.notna().sum()),
        n_spread_dates=grouped["date"].nunique(),
    )


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    if len(left) < 2 or len(right) < 2:
        return float("nan")
    if left.nunique(dropna=True) < 2 or right.nunique(dropna=True) < 2:
        return float("nan")
    value = left.corr(right)
    if value is None or not math.isfinite(value):
        return float("nan")
    return float(value)


def _safe_mean(series: pd.Series) -> float:
    if series.dropna().empty:
        return float("nan")
    value = float(series.mean())
    return value if math.isfinite(value) else float("nan")


def _min_date(sample: pd.DataFrame) -> date | None:
    if sample.empty:
        return None
    return min(sample["date"])


def _max_date(sample: pd.DataFrame) -> date | None:
    if sample.empty:
        return None
    return max(sample["date"])


def _layer_summary_row(name: str, window: FactorLayerWindow) -> str:
    return (
        "| "
        f"{name} | "
        f"{window.rank_ic:.4f} | "
        f"{window.top_return:.4%} | "
        f"{window.bottom_return:.4%} | "
        f"{window.spread_return:.4%} | "
        f"{window.monotonicity:.4f} | "
        f"{window.turnover:.2%} | "
        f"{window.n_obs} | "
        f"{window.n_ic_dates} | "
        f"{window.n_layer_dates} |"
    )


_FACTOR_SORT_KEYS = {
    "test_rank_ic_abs": lambda row: abs(row.test.rank_ic),
    "test_rank_ic": lambda row: row.test.rank_ic,
    "test_ic_abs": lambda row: abs(row.test.ic),
    "test_ic": lambda row: row.test.ic,
    "test_spread_return_abs": lambda row: abs(row.test.spread_return),
    "test_spread_return": lambda row: row.test.spread_return,
    "train_rank_ic_abs": lambda row: abs(row.train.rank_ic),
}
