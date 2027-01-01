"""Render frozen Phase 22 attribution and the complete first defensive signal window."""

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from scripts.attribute_g150_common import EPISODE, checked
from scripts.report_g150_common import DEST

ATTRIBUTION = "eab55c2f17496712810c649ebb3c94a66abb531003ef1a827fd4c28b6d8ce214"
COMPARISON = "725a92e841385d455c0272fc21878dcd95136a4d899601219abfc3a490e3352c"


def table(root: Path, checksum: str, name: str) -> pd.DataFrame:
    meta = json.loads(checked(root / "audit.json", checksum).read_text())
    return pd.read_csv(checked(root / name, meta["files"][name]))


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fonts
    from matplotlib.ticker import PercentFormatter

    summary = table(EPISODE, ATTRIBUTION, "summary.csv")
    leg = summary.loc[(summary.period == "feb") & (summary.method == "amount")].iloc[0]
    daily = table(DEST, COMPARISON, "daily.csv")
    nav = daily.pivot(index="date", columns="model", values="nav").loc[leg.start : "2024-03-07"]
    changes = nav / nav.iloc[0] - 1
    low = nav.index.get_loc(leg.end)
    for option in ("STHeiti Light.ttc", "Supplemental/Arial Unicode.ttf"):
        file = Path("/System/Library/Fonts") / option
        if file.is_file():
            fonts.fontManager.addfont(file)
            plt.rcParams["font.family"] = fonts.FontProperties(fname=file).get_name()
            break
    dark, gray, blue, green, red = "#142f39", "#49616d", "#21579b", "#007861", "#b13e32"
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": dark,
            "xtick.color": gray,
            "ytick.color": gray,
            "font.size": 11,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 6.2), width_ratios=(0.86, 1.26))
    fig.subplots_adjust(left=0.11, right=0.965, bottom=0.21, top=0.72, wspace=0.25)
    fig.text(
        0.042,
        0.906,
        "G150  |  2 月 7 日少亏 10.51 万元，反弹后优势消失",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.042,
        0.837,
        "2024 年 1 月 31 日收盘至 3 月 7 日收盘   /   相同 20 只目标股，防守组目标总仓由 80% 降为 60%",
        color=gray,
        fontsize=12,
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    a.set_title("等权组合  |  前 5 个交易日损益（万元）", loc="left", fontsize=14, pad=17)
    fields = ["market", "size", "liquidity", "industry", "board", "remaining", "cost"]
    values = leg[fields].astype(float) / 10000
    a.barh(range(len(fields)), values, color=[red if x < 0 else green for x in values], height=0.51)
    a.set_yticks(
        range(len(fields)), ["等权市场", "小市值", "低成交额", "行业", "上市板块", "未解释", "费用"]
    )
    a.invert_yaxis()
    a.set_xlim(-29, 6)
    a.set_xticks([-25, -20, -15, -10, -5, 0, 5])
    a.axvline(0, color=gray, lw=0.9)
    a.grid(axis="x", color="#e1e9ec")
    for i, v in enumerate(values):
        a.text(
            v + (0.5 if v > 0 else -0.5),
            i,
            f"{v:+.2f}",
            va="center",
            ha="right" if v < 0 else "left",
            color=green if v > 0 else red,
        )
    b.set_title("完整调仓期  |  相对 1 月 31 日的扣费后收益", loc="left", fontsize=14, pad=17)
    b.grid(axis="y", color="#dfe7eb")
    b.axhline(0, lw=0.9, color=gray)
    b.axvline(low, lw=0.9, color=gray, ls=":")
    for col, name, c, ls, offset in [
        ("equal", "再平衡等权", blue, "-", -17),
        ("breadth", "广度防守", green, "--", 55),
    ]:
        s = changes[col]
        b.plot(range(len(nav)), s, color=c, lw=2.5, ls=ls, label=f"{name}   期末 {s.iloc[-1]:+.2%}")
        b.scatter(low, s.iloc[low], s=42, color=c, zorder=4)
        b.annotate(
            f"{s.iloc[low]:+.2%}",
            (low, s.iloc[low]),
            xytext=(0 if col == "breadth" else 9, offset),
            ha="center" if col == "breadth" else "left",
            arrowprops={"arrowstyle": "-", "color": c, "shrinkB": 6} if col == "breadth" else None,
            textcoords="offset points",
            color=c,
            weight="bold",
        )
    ix = [0, 5, 9, 13, 16, 20]
    b.set_xticks(ix, [nav.index[i][5:].replace("-", "/") for i in ix])
    b.set_xlim(-0.15, 20.2)
    b.set_ylim(-0.17, 0.071)
    b.yaxis.set_major_formatter(PercentFormatter(1, 0))
    b.legend(loc="lower right", framealpha=1, edgecolor="none", fontsize=11)
    fig.text(
        0.042,
        0.081,
        "左图以当期可评分股票等权为市场，分项合计亏损 42.47 万元。右图横轴按交易日排列，春节休市日未绘制。",
        fontsize=11,
        color=gray,
    )
    with (DEST.parent / "phase22_event.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        plot()
