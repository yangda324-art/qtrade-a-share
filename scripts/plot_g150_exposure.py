"""Display Phase 23 reconciled daily paths, using shared scales within each row."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from scripts.report_g150_exposure import DEST, checked

AUDIT = "1b6280d96badf7ddae19b5dc326f478a3ec43494e4fa7b5f8a0cccec60b7839d"


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fonts
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    meta = json.loads(checked(DEST / "audit.json", AUDIT).read_text())
    data = pd.read_csv(checked(DEST / "daily.csv", meta["files"]["daily.csv"]), dtype={"year": str})
    for option in ("STHeiti Light.ttc", "Supplemental/Arial Unicode.ttf"):
        file = Path("/System/Library/Fonts") / option
        if file.is_file():
            fonts.fontManager.addfont(file)
            plt.rcParams["font.family"] = fonts.FontProperties(fname=file).get_name()
            break
    dark, grey = "#152c39", "#476070"
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": dark,
            "xtick.color": grey,
            "ytick.color": grey,
            "font.size": 11,
        }
    )
    styles = [
        ("equal", "再平衡等权", "#19539e", "-"),
        ("size", "仅限极小市值", "#b14a09", "--"),
        ("dual", "双限市值与流动性", "#007564", "-"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.9), height_ratios=[1.2, 1.0])
    fig.subplots_adjust(left=0.075, right=0.965, bottom=0.127, top=0.704, wspace=0.21, hspace=0.39)
    fig.text(
        0.04,
        0.93,
        "G150   |   限制极端持仓后，三组最深回撤仍在 27% 左右",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.04,
        0.876,
        "每年独立以 350 万元起算，20 只等权，目标总仓 80%。各图上方依次标注期末净收益和最大回撤幅度。",
        color=grey,
        fontsize=12,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], lw=2.6, label=label, color=c, ls=ls) for _, label, c, ls in styles
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.861),
        frameon=False,
        ncol=3,
        fontsize=12,
    )
    fig.text(0.04, 0.819, "Phase 23    /    历史扣费回放", color=grey, fontsize=12)
    for j, y in enumerate(["2024", "2025", "2026"]):
        year = data[data.year == y]
        for i, name in enumerate(["cumulative", "drawdown"]):
            ax = axes[i, j]
            ts = year.pivot(index="date", columns="model", values=name)
            if ts.isna().any().any():
                raise ValueError("Missing paired days")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=4)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce5e9")
            ax.axhline(0, color="#92a2ac", lw=1.0)
            for k, (arm, _, c, ls) in enumerate(styles):
                s = ts[arm]
                ax.plot(range(len(ts)), s, color=c, ls=ls, lw=1.75)
                label = f"{s.iloc[-1]:+.2%}" if i == 0 else f"{-s.min():.2%}"
                ax.text(
                    [0.14, 0.5, 0.86][k],
                    1.065,
                    label,
                    transform=ax.transAxes,
                    ha="center",
                    color=c,
                    fontsize=12.5,
                    weight="bold",
                )
            if j == 0:
                ax.set_ylabel(
                    "累计净收益" if i == 0 else "回撤", fontsize=12, color=dark, labelpad=4
                )
            if i == 0:
                ax.set_title(
                    y + (" 年" if j < 2 else " 年至 9 月 24 日"),
                    loc="left",
                    pad=33,
                    fontsize=14,
                    weight="bold",
                )
            ticks = [0, len(ts) // 3, 2 * len(ts) // 3, len(ts) - 1]
            ax.set_xticks(ticks, [ts.index[t][5:].replace("-", "/") for t in ticks])
            ax.set_xlim(-1, len(ts))
            ax.set_yticks(
                [-0.3, -0.15, 0, 0.15, 0.30, 0.45, 0.6] if i == 0 else [-0.3, -0.2, -0.1, 0]
            )
            ax.set_ylim(
                (-0.32, max(0.48, data.cumulative.max() + 0.025)) if i == 0 else (-0.31, 0.012)
            )
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    fig.text(
        0.04,
        0.037,
        "极端组指可评分池中总市值、近 20 日平均成交额分别最低的 10%，各限 5 席。横轴为交易日期；2026 年收益不年化。",
        fontsize=11,
        color=grey,
    )
    with (DEST.parent / "curves.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        plot()
