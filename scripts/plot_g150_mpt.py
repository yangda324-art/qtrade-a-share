"""Net outcomes of the nine Phase 21B accounts; no simulation."""

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from scripts.report_g150_mpt import DEST, OUT, checked

AUDIT = "60c9ff8476e65d025a9d1b756f10f1613a704315148b04381beb34e14781e8d2"


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fonts
    from matplotlib.ticker import PercentFormatter

    meta = json.loads(checked(DEST / "audit.json", AUDIT).read_text())
    frame = pd.read_csv(
        checked(DEST / "daily.csv", meta["files"]["daily.csv"]), dtype={"year": str}
    )
    for option in ("STHeiti Light.ttc", "Supplemental/Arial Unicode.ttf"):
        file = Path("/System/Library/Fonts") / option
        if file.is_file():
            fonts.fontManager.addfont(file)
            plt.rcParams["font.family"] = fonts.FontProperties(fname=file).get_name()
            break
    dark, gray = "#16303B", "#4E6471"
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": dark,
            "xtick.color": gray,
            "ytick.color": gray,
            "font.size": 11,
        }
    )
    styles = [
        ("equal", "等权", "#1B5596", "-"),
        ("inverse", "波动率倒数", "#BC5919", "--"),
        ("minimum", "最小方差", "#007864", "-"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), height_ratios=(1.2, 1))
    fig.subplots_adjust(left=0.084, right=0.968, bottom=0.15, top=0.733, hspace=0.38, wspace=0.22)
    fig.text(
        0.045,
        0.924,
        "G150 组合  |  最小方差组回撤更小，2025 年少赚 7.64 个百分点",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.045,
        0.868,
        "各段独立以 350 万元起算，均按目标权重再平衡；上排为扣费后表现，下排为相对前期高点的跌幅。",
        fontsize=12,
        color=gray,
    )
    for j, year in enumerate(("2024", "2025", "2026")):
        x = axs[0, j].get_position().x0
        fig.text(
            x,
            0.805,
            year + (" 年" if year != "2026" else " 年至 9 月 24 日"),
            fontsize=15,
            weight="bold",
        )
        for i, key in enumerate(("cumulative", "drawdown")):
            ax = axs[i, j]
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.grid(axis="y", color="#DDE5EA")
            ax.set_axisbelow(True)
            ax.axhline(0, lw=0.9, color="#8398A6")
            ax.set_yticks([-0.30, -0.15, 0, 0.15, 0.30, 0.45] if not i else [-0.3, -0.2, -0.1, 0])
            ax.set_ylim((-0.315, 0.485) if not i else (-0.32, 0.015))
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            if not j:
                ax.set_ylabel("累计收益" if not i else "回撤", fontsize=13, labelpad=10, color=dark)
            for k, (model, label, color, style) in enumerate(styles):
                d = frame.loc[frame.year.eq(year) & frame.model.eq(model)].reset_index(drop=True)
                v = d[key]
                idx = len(v) - 1 if not i else v.idxmin()
                ax.plot(v, color=color, lw=1.8, ls=style)
                ax.scatter(idx, v.iloc[idx], color=color, s=23, zorder=5)
                ax.text(
                    (0, 0.269, 0.677)[k],
                    1.046,
                    f"{label} {v.iloc[idx]:+.2%}",
                    color=color,
                    fontsize=10,
                    transform=ax.transAxes,
                )
            ax.set_xlim(-2, len(v) + 1)
            ticks = [0, len(v) // 3, 2 * len(v) // 3, len(v) - 1]
            ax.set_xticks(ticks, [d.date.iloc[t][5:].replace("-", "/") for t in ticks])
            if not i:
                ax.tick_params(labelbottom=False)
            else:
                ax.text(
                    0.98,
                    0.058,
                    "谷底 " + d.date.iloc[idx][5:].replace("-", "/"),
                    ha="right",
                    transform=ax.transAxes,
                    color=gray,
                )
    fig.text(
        0.045,
        0.06,
        "2024 年 1 月 31 日至 2 月 7 日：等权下跌 14.39%，最小方差下跌 14.43%。两组在这几天的实际跌幅很接近。",
        color=gray,
        fontsize=12,
    )
    with (OUT / "curves.png").open("xb") as f:
        fig.savefig(f, format="png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        plot()
