"""Compare annual accounts without fitting or simulating additional orders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_fixed_holdout as replay
from scripts.explore_fixed_validation import START, curves
from scripts.plot_fixed_validation import STYLE
from scripts.score_fixed_holdout import OUT, f

AUDITS = {
    "2025": "ef480832f61ad4587fe387512af27d8d794d443cb17229bca5b6eb376116c461",
    "2026": "59536fee83030cbd290243aa0ca907ab0d11a4234abbaff3167b7726149820fd",
}


def check_metrics(marks: list[dict], sessions: list[str], stats: dict) -> pd.DataFrame:
    table = curves(marks, sessions)
    nav = table.nav.to_numpy()
    daily = nav / np.r_[START, nav[:-1]] - 1
    marks_df = pd.DataFrame(marks)
    actual = (
        marks_df.cash
        + marks_df.receivables
        + marks_df.market_value
        + marks_df.delisted_value
        - marks_df.tax_reserve
    )
    expected = [
        stats["return"],
        stats["drawdown"],
        stats["net"],
        stats["sharpe"],
        stats["exposure"],
    ]
    calculated = [
        table.cumulative.iloc[-1],
        -table.drawdown.min(),
        nav[-1] - START,
        np.sqrt(252) * daily.mean() / daily.std(ddof=1),
        (marks_df.market_value / nav).mean(),
    ]
    if not (
        np.allclose(expected, calculated, rtol=1e-11, atol=1e-10)
        and np.allclose(nav, actual, rtol=0, atol=1e-6)
    ):
        raise ValueError("Historical marks failed independent audit")
    return table


def results() -> tuple:
    tables = {}
    rows = []
    for year, pin in AUDITS.items():
        root = OUT / year / "replay"
        plans = replay.read_plans(year)
        audit = json.loads(f.checked(root / "audit.json", pin).read_text())
        if audit["lock"] != replay.LOCKS[year]:
            raise ValueError("Unknown run")
        for key, stamp in audit["files"].items():
            f.checked(root / key, stamp)
        lines = []
        sessions = []
        for name, plan in plans.items():
            stats = json.loads((root / (name + "_summary.json")).read_text())
            ledger = json.loads((root / (name + "_ledger.json")).read_text())
            marks = ledger["marks"]
            if not sessions:
                sessions = [m["date"] for m in marks]
            if (
                ledger["schedule"] != plan
                or len(sessions) != {"2025": 243, "2026": 178}[year]
                or not all(d.startswith(year + "-") for d in sessions)
                or sessions != sorted(sessions)
                or stats.get("status") != "reconciled"
            ):
                raise ValueError("Noncomparable result")
            table = check_metrics(marks, sessions, stats)
            lines.append(table.add_prefix(name + "_"))
            rows.append(
                dict(
                    year=year,
                    model=name,
                    start=sessions[0],
                    end=sessions[-1],
                    intervals=len(plan) - 1,
                    trough=table.drawdown.idxmin(),
                    **{
                        k: stats[k]
                        for k in (
                            "return",
                            "drawdown",
                            "sharpe",
                            "sortino",
                            "annual_vol",
                            "exposure",
                            "win_rate",
                            "turnover",
                            "cycles",
                            "fills",
                            "total_cost",
                            "net",
                            "dividends",
                            "unpaid",
                            "delisted_cycles",
                        )
                    },
                )
            )
        tables[year] = pd.concat(lines, axis=1)
    return tables, pd.DataFrame(rows)


def draw(tables: dict, dest: Path) -> None:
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
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": "#152e43",
            "axes.unicode_minus": False,
            "xtick.color": "#456175",
            "ytick.color": "#456175",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.1), sharex="col", sharey="row")
    fig.subplots_adjust(left=0.075, right=0.969, top=0.748, bottom=0.132, hspace=0.28, wspace=0.12)
    fig.text(0.052, 0.942, "四模型扣费回测  |  2025 全年与 2026 年内", size=22, weight="bold")
    fig.text(
        0.052,
        0.897,
        "各年独立以 350 万元起步，每 20 个交易日调仓，最多持有 20 只。两年使用同一组冻结参数，累计收益未年化。",
        size=12,
        color="#456175",
    )
    for j, (name, (title, color, style)) in enumerate(STYLE.items()):
        x = 0.06 + j * 0.226
        fig.add_artist(
            Line2D(
                [x, x + 0.036],
                [0.851, 0.851],
                lw=2.7,
                color=color,
                ls=style,
                transform=fig.transFigure,
            )
        )
        fig.text(
            x + 0.046,
            0.845,
            "因子等权" if name == "equal" else title,
            color=color,
            weight="bold",
            size=13,
        )
    for j, (year, table) in enumerate(tables.items()):
        t = pd.to_datetime(table.index)
        top, low = axes[:, j]
        period = (
            "2025 全年  /  243 个交易日"
            if year == "2025"
            else "2026 截至 9 月 24 日  /  178 个交易日"
        )
        top.set_title(period, loc="left", size=14, weight="bold", pad=15)
        for ax, col, label in [
            (top, "cumulative", "累计净收益率"),
            (low, "drawdown", "距净值峰值的回撤"),
        ]:
            for model, (_, color, style) in STYLE.items():
                vals = table[model + "_" + col]
                ax.plot(t, vals, ls=style, color=color, lw=1.85)
                i = -1 if ax is top else vals.argmin()
                ax.scatter(
                    t[i],
                    vals.iloc[i],
                    color=color,
                    s=41,
                    edgecolor="white",
                    lw=1,
                    zorder=5,
                    clip_on=False,
                )
            ax.set_xlim(pd.Timestamp(year + "-01-01"), t[-1])
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=6)
            ax.grid(color="#dfe7eb", lw=0.65)
            ax.axhline(0, color="#788e9c", lw=0.9, zorder=1)
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            if j == 0:
                ax.set_ylabel(label, labelpad=8, fontsize=12)
            ax.tick_params(labelbottom=True)
    axes[0, 0].set_ylim(-0.18, 0.25)
    axes[1, 0].set_ylim(-0.205, 0.012)
    fig.text(
        0.055,
        0.048,
        "上图圆点为期末收益，下图圆点为最大回撤。2025 年 12 月 8 日和 2026 年 9 月 3 日起清仓，尾段空仓计入曲线。",
        color="#456175",
        size=11,
    )
    with dest.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    sys.addaudithook(f.stage._no_network)
    tables, summary = results()
    draw(tables, OUT / "comparison.png")
    summary.to_csv(OUT / "summary.csv", mode="x", index=False)
    for year, data in tables.items():
        data.to_csv(OUT / year / "curves.csv", mode="x")
