"""Phase 35. Recompute frozen estimates and both funded paths using read-only archives."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import study_g150_frontier as f
from scripts.replay_g150_continuous import checked

DEV = "a28b892197156dc98e287b55716f98e85d382616ad1a5237700152f452346a09"
VAL = "e482fbc60b3f3ea6d54b5ec81533a704bca43ce2e12580b393c1d9d71d685369"
LABELS = {
    "equal": "A  等权",
    "inverse": "B  逆波动率",
    "gmv": "C  最小方差",
    "msr": "D  最大夏普",
    "mvo": "E  均值－方差",
}
COLORS = {"equal": "#17477b", "inverse": "#8a5095", "gmv": "#007c72", "msr": "#be5016"}


def verify() -> tuple:
    checked(f.PLAN, f.PIN)
    dev, lock = f.read("development", DEV)
    val, test = f.read("validation", VAL)
    checked(Path(f.__file__), lock["rules"]["script"])
    checked(Path(f.model.__file__), lock["rules"]["formula"])
    checked(Path(f.prev.__file__), f.PRIOR)
    fit = lock["fit"]
    if (
        lock["development"] is not None
        or test["development"] != DEV
        or test["rules"] != lock["rules"]
        or test["fit"] != fit
    ):
        raise ValueError("Weights not frozen")
    frames, summary, annual = [], [], []
    for phase, report in (("development", dev), ("validation", val)):
        folder = f.OUT / phase
        refs, plans, _, _, old = f.prev.original(phase)
        if phase == "development" and f.estimate(f.development_pair(refs)) != fit:
            raise ValueError("Unreproducible estimation")
        rows, frame = f.analyze(
            folder,
            report["lock"],
            report["accounts"],
            refs,
            plans,
            fit,
            old["totals"]["lowvol_blend"],
        )
        if rows != report["results"]:
            raise ValueError("Incomplete ledger")
        if report["passed"] != (
            dev["decisions"]["msr"]["passed"] and report["decisions"]["msr"]["passed"]
        ):
            raise ValueError("Primary outcome changed")
        daily = pd.read_csv(folder / "daily.csv", index_col="date", float_precision="round_trip")
        pd.testing.assert_frame_equal(daily, frame, check_exact=True)
        frames.append(frame)
        for k, row in rows.items():
            np.testing.assert_allclose(
                np.prod([1 + x["net"] for x in row["years"].values()]),
                1 + row["net"],
                rtol=0,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                -frame[k + "_drawdown"].min(), row["drawdown"], rtol=0, atol=1e-10
            )
            summary.append(
                dict(
                    phase=phase,
                    method=k,
                    **{n: v for n, v in row.items() if not isinstance(v, dict)},
                    **row["costs_by_type"],
                )
            )
            annual.extend(
                dict(phase=phase, method=k, year=y, **detail) for y, detail in row["years"].items()
            )
    return fit, frames, summary, annual


def frontier(fit: dict) -> pd.DataFrame:
    mu, cov = np.asarray(fit["mu"]), np.asarray(fit["cov"])
    w = np.unique(
        np.r_[
            np.linspace(0, 1, 1001),
            list(fit["weights"].values()),
            list(fit["unrestricted"].values()),
        ]
    )
    valid = (w >= f.model.LOW) & (w <= f.model.HIGH)
    minimum = fit["weights"]["gmv"]
    effective = (w - minimum) * (mu[0] - mu[1]) >= 0 if mu[0] != mu[1] else w == minimum
    return pd.DataFrame([f.model.point(x, mu, cov) for x in w]).assign(
        g150=w, lowvol=1 - w, allowed=valid, efficient=valid & effective
    )


def write(fig, name: str) -> None:
    import matplotlib.pyplot as plt

    with (f.OUT / (name + ".png")).open("xb") as fp:
        fig.savefig(fp, dpi=135)
    plt.close(fig)


def decorate(ax) -> None:
    from matplotlib.ticker import PercentFormatter

    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d7e2e9", lw=0.8)
    ax.tick_params(length=0, pad=6)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def plot_frontier(plt, fit: dict, points: pd.DataFrame) -> None:
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(10.8, 5.95))
    fig.subplots_adjust(left=0.095, right=0.96, bottom=0.16, top=0.81)
    fig.text(0.055, 0.917, "G150 与低波动策略  |  双策略有效前沿", size=19, weight="bold")
    fig.text(
        0.055,
        0.86,
        "2020 至 2023 年估计   /   两策略初始资金各占 20% 至 80%   /   点旁比例为 G150 权重",
        size=11,
        color="#486172",
    )
    decorate(ax)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set(
        xlim=(0.098, 0.161),
        ylim=(0.037, 0.116),
        xlabel="年化波动率",
        ylabel="收缩后的预期年收益（算术）",
    )
    outside = points.where(~points.allowed | points.g150.isin([f.model.LOW, f.model.HIGH]))
    ax.plot(outside.vol, outside["mean"], ls="--", lw=1.7, color="#8295a3", label="超出权重限制")
    feasible = points[points.allowed & (points.g150 <= fit["weights"]["gmv"])]
    ax.plot(feasible.vol, feasible["mean"], lw=3, color="#b49241", label="非有效段")
    selected = points[points.efficient]
    ax.plot(selected.vol, selected["mean"], lw=3.2, color="#228a79", label="有效前沿")
    for side, tag, offset in [(0, "全部低波动", (8, 0)), (-1, "全部 G150", (7, 0))]:
        row = points.iloc[side]
        ax.scatter(row.vol, row["mean"], color="#8295a3", s=24)
        ax.annotate(
            tag,
            (row.vol, row["mean"]),
            xytext=offset,
            textcoords="offset points",
            va="center",
            color="#526977",
            fontsize=10,
        )
    labels = {"equal": (-76, 17), "inverse": (16, -13), "gmv": (23, -4), "msr": (-131, 13)}
    for k, (x, y) in labels.items():
        v = fit["theoretical"][k]
        pt = (v["vol"], v["mean"])
        ax.scatter(*pt, s=100, facecolor=COLORS[k], edgecolor="white", lw=1.5, zorder=4)
        tag = LABELS[k] if k != "msr" else "D / E  最大夏普与均值方差"
        ax.annotate(
            f"{tag}  {fit['weights'][k]:.2%}",
            pt,
            xytext=(x, y),
            textcoords="offset points",
            color=COLORS[k],
            size=11,
            weight="bold",
        )
    handles, tags = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], tags[::-1], loc="lower right", frameon=False, fontsize=10.5)
    write(fig, "frontier")


def plot_performance(plt, frames: list) -> None:
    from matplotlib.dates import DateFormatter, MonthLocator, YearLocator

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 7.3), sharex="col", sharey="row", height_ratios=[1.5, 1]
    )
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.105, top=0.76, wspace=0.065, hspace=0.11)
    fig.text(0.05, 0.925, "100 万元起始资金  |  扣费后累计收益与回撤", size=19, weight="bold")
    titles = ("开发期：2020 至 2023 年（样本内）", "冻结后复核：2024 年至 2026 年 9 月 24 日")
    for j, frame in enumerate(frames):
        dates = pd.to_datetime(frame.index)
        axes[0, j].set_title(titles[j], fontsize=12.5, pad=11)
        for i, metric in enumerate(("wealth", "drawdown")):
            ax = axes[i, j]
            decorate(ax)
            ax.axhline(0, lw=0.8, color="#92a6b1")
            for k in ("msr", "gmv", "inverse", "equal"):
                path = frame[k + "_" + metric] - int(i == 0)
                name = LABELS[k] if k != "msr" else "D / E  最大夏普与均值方差"
                (line,) = ax.plot(
                    dates,
                    path,
                    lw=1.55,
                    color=COLORS[k],
                    label=f"{name}  {frame[k + '_g150_weight'].iloc[0]:.2%}",
                )
                if i == 1:
                    pos = path.argmin()
                    ax.scatter(
                        dates[pos],
                        path.iloc[pos],
                        s=24,
                        color=line.get_color(),
                        edgecolor="white",
                        lw=0.45,
                        zorder=4,
                    )
            ax.set_xlim(dates[0] - pd.Timedelta(days=10), dates[-1] + pd.Timedelta(days=8))
            ax.xaxis.set_major_locator(YearLocator() if not j else MonthLocator(bymonth=[1, 7]))
            ax.xaxis.set_major_formatter(DateFormatter("%Y" if not j else "%Y.%m"))
            ax.tick_params(labelsize=10)
    axes[0, 0].set_ylabel("累计收益")
    axes[1, 0].set_ylabel("自前高回撤")
    lines, tags = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        [lines[i] for i in (3, 2, 1, 0)],
        [tags[i] for i in (3, 2, 1, 0)],
        loc="upper center",
        bbox_to_anchor=(0.51, 0.906),
        ncol=4,
        fontsize=11,
        frameon=False,
        columnspacing=1.45,
    )
    fig.text(
        0.085,
        0.026,
        "比例为初始 G150 资金占比，之后自然漂移；两段各自从现金启动。圆点标注各组合最大回撤。",
        size=10.5,
        color="#486172",
    )
    write(fig, "performance")


def export() -> None:
    fit, frames, summary, annual = verify()
    points = frontier(fit)
    for k, v in fit["weights"].items():
        row = points.loc[points.g150 == v].iloc[0]
        if not row.allowed or row.vol != fit["theoretical"][k]["vol"]:
            raise ValueError("Frontier point does not match estimate")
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
                "text.color": "#162f40",
                "axes.labelcolor": "#243e50",
                "xtick.color": "#486172",
                "ytick.color": "#486172",
                "font.size": 11,
            }
        )
        plot_frontier(plt, fit, points)
        plot_performance(plt, frames)
    for name, rows in (
        ("summary", summary),
        ("annual", annual),
        ("folds", fit["folds"]),
        ("frontier", points),
    ):
        pd.DataFrame(rows).to_csv(f.OUT / (name + ".csv"), mode="x", index=False)
