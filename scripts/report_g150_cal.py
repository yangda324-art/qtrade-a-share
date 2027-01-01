"""Read-only audit of Phase 36 accounts and allocation charts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import study_g150_cal as s

DEV = "5e18bed04ead21e473a43d3853e081494af707581abcc950e9c1116dd06ba698"
VAL = "d39d4e9adf0c0d96f4cf17fd8656806c96f5be8dcd066d74756502a977ddfb39"
INK = "#163549"
GREEN = "#007568"
RED = "#bc4d17"
BLUE = "#3a5a9c"
GRAY = "#587182"


def verify() -> tuple:
    dev = s.read(s.DEV, DEV)
    val = s.read(s.VAL, VAL)
    if dev["development"] is not None or val["development"] != DEV or dev["fit"] != val["fit"]:
        raise ValueError("Inconsistent model freeze")
    phases = []
    for phase, record, frozen in ((s.DEV, dev, None), (s.VAL, val, dev)):
        tables, check = s.compute(phase, frozen)
        if any(record[k] != v for k, v in check.items()):
            raise ValueError("Recomputed decision differs")
        for key, table in tables.items():
            actual = pd.read_csv(
                s.OUT / phase / (key + ".csv"),
                float_precision="round_trip",
                parse_dates=[c for c in table if c in ("date", "start", "quote_date")],
            )
            pd.testing.assert_frame_equal(actual, table, check_exact=True, check_dtype=False)
        ledger = tables["daily"]
        if not ((ledger.quote_date < ledger.start) & (ledger.start < ledger.date)).all():
            raise ValueError("Look-ahead")
        for row in tables["summary"].itertuples():
            ex = ledger[row.method + "_excess"].to_numpy()
            np.testing.assert_allclose(ex.mean() * np.sqrt(252) / ex.std(ddof=1), row.sharpe)
        phases.append(tables)
    return dev["fit"], phases


def frontier(fit: dict) -> pd.DataFrame:
    mu, cov = np.asarray(fit["mu"]), np.asarray(fit["cov"])
    pts = fit["adjusted"]["points"]
    w = np.unique(np.r_[np.linspace(0, 1.5, 1501), [x["g150"] for x in pts.values()]])
    pair = np.column_stack([w, 1 - w])
    vol = np.sqrt((pair @ cov * pair).sum(axis=1))
    mean = pair @ mu
    rf = fit["adjusted"]["rf"]
    slope = (mean - rf) / vol
    active = (w >= s.f.model.LOW) & (w <= s.f.model.HIGH)
    efficient = active & (w >= pts["gmv"]["g150"])
    for name, mask in (("msr", active), ("long_only", w <= 1), ("tangent", w >= 0)):
        np.testing.assert_allclose(slope[mask].max(), pts[name]["sharpe"], rtol=0, atol=1e-12)
    return pd.DataFrame(
        dict(
            g150=w,
            lowvol=1 - w,
            vol=vol,
            mean=mean,
            sharpe=slope,
            allowed=active,
            efficient=efficient,
        )
    )


def save_chart(plt, fig, name: str) -> None:
    with (s.OUT / (name + ".png")).open("xb") as out:
        fig.savefig(out, dpi=142)
    plt.close(fig)


def plot(plt, fit: dict, curve: pd.DataFrame) -> None:
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    fig, ax = plt.subplots(figsize=(11.6, 6.95))
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.185, top=0.815)
    fig.text(0.056, 0.918, "从无风险利率出发，哪条资金配置线最陡？", size=19, weight="bold")
    fig.text(
        0.056,
        0.863,
        "2020 至 2023 年估计   /   G150 与低波动策略   /   标示的百分比为起始资金权重",
        size=11,
        color=GRAY,
    )
    s.prior.decorate(ax)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(0.02))
    ax.set(
        xlim=(-0.003, 0.205), ylim=(0, 0.151), xlabel="年化波动率", ylabel="预期年化收益率（算术）"
    )
    ax.xaxis.labelpad = 9
    rf = fit["adjusted"]["rf"]
    pts = fit["adjusted"]["points"]
    other = curve.where(
        ~curve.efficient | curve.g150.isin([pts["msr"]["g150"], pts["gmv"]["g150"]])
    )
    ax.plot(other.vol, other["mean"], color="#9eabb4", lw=2.8, label="限制以外及非有效段")
    feasible = curve[curve.efficient]
    ax.plot(feasible.vol, feasible["mean"], color=GREEN, lw=3.6, label="约束内有效前沿")
    ax.plot(
        [0, 0.203],
        [rf, rf + pts["tangent"]["sharpe"] * 0.203],
        color=BLUE,
        lw=1.85,
        ls=(0, (5, 3)),
        label="理论资本配置线",
    )
    ax.plot(
        [0, pts["msr"]["vol"]], [rf, pts["msr"]["mean"]], lw=1.9, color=RED, label="受限资本配置线"
    )

    def spot(x, y, caption, tx, ty, color, marker="o"):
        ax.scatter(x, y, s=96, marker=marker, zorder=5, color=color, ec="white", lw=1.25)
        ax.annotate(
            caption,
            xy=(x, y),
            xytext=(tx, ty),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=11,
            color=color,
            linespacing=1.4,
            weight="bold",
            arrowprops=dict(arrowstyle="-", color=color, lw=1.0, shrinkA=4, shrinkB=6),
        )

    spot(0, rf, f"无风险基准  {rf:.3%}", 0.003, 0.049, INK)
    for key, text, x, y, color, marker in (
        ("msr", "受限最优", 0.065, 0.113, RED, "o"),
        ("tangent", "理论切点", 0.078, 0.141, BLUE, "D"),
        ("long_only", "仅限多头", 0.145, 0.082, GRAY, "o"),
        ("equal", "等权", 0.133, 0.061, INK, "o"),
        ("gmv", "最小方差", 0.117, 0.031, GREEN, "o"),
    ):
        text += f"   {pts[key]['g150']:.2%} / {pts[key]['lowvol']:.2%}"
        if key == "tangent":
            text += "（需做空）"
        spot(pts[key]["vol"], pts[key]["mean"], text, x, y, color, marker)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.012),
        frameon=False,
        ncol=4,
        fontsize=10.5,
    )
    save_chart(plt, fig, "frontier")


def plot_history(plt, phases: list) -> None:
    from matplotlib.dates import DateFormatter, YearLocator

    fig = plt.figure(figsize=(11.6, 7.1))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1, 1.03],
        left=0.11,
        right=0.95,
        bottom=0.125,
        top=0.81,
        hspace=0.57,
        wspace=0.30,
    )
    fig.text(0.055, 0.925, "国债利率与扣费后夏普比率", size=19, weight="bold")
    fig.text(
        0.055,
        0.865,
        "上图为 3 个月期中国国债年化报价。下图在相同日期上比较零利率和历史利率，未给账户现金加息。",
        size=10.8,
        color=GRAY,
    )
    ax = fig.add_subplot(grid[0, :])
    s.prior.decorate(ax)
    rates = pd.concat([phase["rates"] for phase in phases])
    edge = pd.Timestamp("2024-01-01")
    ax.plot(rates.quote_date, rates.annual_yield, color=GREEN, lw=1.55)
    ax.axvline(edge, color=INK, ls="--", lw=0.9)
    ax.annotate(
        "权重冻结分界",
        xy=(edge, 0.027),
        xytext=(7, 0),
        textcoords="offset points",
        color=INK,
        fontsize=10,
    )
    ax.set(
        xlim=(rates.quote_date.iloc[0] - pd.Timedelta(days=16), rates.quote_date.iloc[-1]),
        ylim=(0.005, 0.031),
        yticks=[0.01, 0.02, 0.03],
    )
    ax.xaxis.set_major_locator(YearLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    for i, phase in enumerate(phases):
        a = fig.add_subplot(grid[1, i])
        a.spines[:].set_visible(False)
        a.set_title(
            ["开发期  |  2020 至 2023 年", "冻结后复核  |  2024 年至 2026 年 9 月 24 日"][i],
            size=12,
            pad=9,
        )
        a.set(
            xlim=(0, 1.58),
            ylim=(-0.6, 3.6),
            yticks=[3, 2, 1, 0],
            yticklabels=["等权", "逆波动率", "最小方差", "最大夏普 / 效用"],
        )
        a.tick_params(length=0, pad=5, labelsize=10)
        a.set_axisbelow(True)
        a.grid(axis="x", lw=0.7, color="#dae4e8")
        for j, row in enumerate(phase["summary"].iloc[:4].itertuples()):
            y = 3 - j
            a.plot([row.sharpe, row.matched_zero], [y, y], lw=2, color="#98acb7")
            for x, color, offset, ha in [
                (row.sharpe, GREEN, -5, "right"),
                (row.matched_zero, GRAY, 5, "left"),
            ]:
                a.scatter(x, y, color=color, s=36, zorder=3)
                a.annotate(
                    f"{x:.3f}",
                    (x, y),
                    xytext=(offset, 0),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    color=color,
                    size=9.8,
                )
    fig.text(0.37, 0.029, "绿色：历史利率", color=GREEN, weight="bold")
    fig.text(0.54, 0.029, "灰色：同期零利率", color=GRAY)
    save_chart(plt, fig, "history")


def export() -> None:
    fit, phases = verify()
    curve = frontier(fit)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        for font in ("STHeiti Light.ttc", "Supplemental/Arial Unicode.ttf"):
            file = Path("/System/Library/Fonts") / font
            if file.exists():
                font_manager.fontManager.addfont(file)
                plt.rcParams["font.family"] = font_manager.FontProperties(fname=file).get_name()
                break
        plt.rcParams.update(
            {
                "axes.unicode_minus": False,
                "text.color": INK,
                "axes.labelcolor": INK,
                "xtick.color": GRAY,
                "ytick.color": GRAY,
                "font.size": 11,
            }
        )
        plot(plt, fit, curve)
        plot_history(plt, phases)
    curve.to_csv(s.OUT / "frontier.csv", index=False, mode="x")
    for key in ("summary", "rates", "annual"):
        pd.concat(
            [
                phase[key].assign(phase=tag)
                for tag, phase in zip((s.DEV, s.VAL), phases, strict=True)
            ]
        ).to_csv(s.OUT / (key + ".csv"), mode="x", index=False)
