"""Render the four frozen 2024 accounts. Never calls the replay engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from scripts import explore_fixed_validation as study

STYLE = {
    "equal": ("因子等权（暂估）", "#667682", "--"),
    "ols": ("OLS", "#335dc1", "-."),
    "ridge": ("Ridge", "#c24c1a", "-"),
    "elastic": ("Elastic Net", "#00816c", "-"),
}


def draw(lines: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    font = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font.exists():
        fm.fontManager.addfont(font)
        plt.rcParams["font.family"] = fm.FontProperties(fname=str(font)).get_name()
    ink = "#152e43"
    muted = "#496275"
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": ink,
            "axes.unicode_minus": False,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(12.4, 9.2), sharex=True)
    fig.subplots_adjust(left=0.082, right=0.963, bottom=0.122, top=0.736, hspace=0.29)
    fig.text(0.06, 0.943, "2024 年  |  四个模型的扣费收益与回撤", size=21, weight="bold")
    fig.text(
        0.06,
        0.899,
        "每组初始资金 350 万元，持仓上限 20 只，每 20 个交易日调仓。Ridge 与 Elastic Net 为追加探索，原验收结果不变。",
        color=muted,
    )
    t = pd.to_datetime(lines.index)
    table = summary.set_index("model")
    for j, (m, (name, color, style)) in enumerate(STYLE.items()):
        x = 0.066 + j * 0.238
        fig.add_artist(
            Line2D(
                [x, x + 0.03],
                [0.849, 0.849],
                lw=2.7,
                color=color,
                ls=style,
                transform=fig.transFigure,
            )
        )
        fig.text(x + 0.04, 0.844, name, weight="bold", color=color, size=12.5)
        row = table.loc[m]
        fig.text(x, 0.807, f"收益 {row['return']:+.2%}   回撤 {row.drawdown:.2%}", size=10.8)
        for ax, col in ((upper, "cumulative"), (lower, "drawdown")):
            y = lines[m + "_" + col]
            ax.plot(t, y, color=color, ls=style, lw=1.85)
            i = -1 if ax is upper else y.argmin()
            ax.scatter(
                t[i], y.iloc[i], s=48, color=color, edgecolor="white", lw=1, zorder=6, clip_on=False
            )
    upper.set_title("累计净收益率", loc="left", weight="bold", pad=10, size=13.5)
    lower.set_title("相对历史最高净值的回撤", loc="left", weight="bold", pad=10, size=13.5)
    lower.set_title("圆点标记各组最大回撤", loc="right", color=muted, pad=10, size=10.5)
    for ax in (upper, lower):
        ax.set_axisbelow(True)
        ax.grid(axis="both", color="#e0e7eb", lw=0.7)
        ax.axhline(0, color="#8797a5", lw=0.85, zorder=1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m 月"))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.margins(y=0.075)
    fig.text(
        0.06,
        0.039,
        "按 242 个交易日收盘净值计算，12 月 4 日起清仓。未核实到账日的现金分红计入应收，不可用于买入。等权组有一处前收盘价差异未核实。",
        size=10,
        color=muted,
    )
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=158)
    plt.close(fig)


def main() -> None:
    sys.addaudithook(study.f.stage._no_network)
    lines, summary = study.compare()
    dest = study.OUT
    draw(lines, summary, dest / "comparison.png")
    lines.to_csv(dest / "curves.csv", mode="x")
    summary.to_csv(dest / "comparison.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
