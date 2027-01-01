"""Display Phase 24 reconciled daily paths, using shared scales within each row."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.verify_g150_interaction import AUDIT, DEST, checked


def benchmark_paths(daily: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    """Compound the common pool and its G150 exposure match from each year's opening NAV."""
    base = daily.loc[daily.model == "G150"].sort_values("date")
    keys = ["year", "date"]
    if (
        base.empty
        or base.duplicated(keys).any()
        or daily.groupby(keys).market.nunique(dropna=False).ne(1).any()
        or len(base) != daily.groupby(keys).ngroups
    ):
        raise ValueError("Missing or inconsistent common benchmark")
    targets = annual.loc[annual.model == "G150"].set_index("year")
    paths = []
    for name in ("market", "matched"):
        returns = base[name]
        if not np.isfinite(returns).all() or (returns <= -1).any():
            raise ValueError("Invalid benchmark return")
        nav = (1 + returns).groupby(base.year).cumprod()
        peak = nav.groupby(base.year).cummax().clip(lower=1)
        end = nav.groupby(base.year).last() - 1
        np.testing.assert_allclose(end, targets.loc[end.index, name], rtol=0, atol=1e-10)
        paths.append(base[keys].assign(model=name, cumulative=nav - 1, drawdown=nav / peak - 1))
    return pd.concat(paths, ignore_index=True)


def plot(*, market: bool = False) -> None:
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
    base = ("G150", "原始 G150", "#1a4f86", "-")
    panels = [
        (
            "curves",
            "加入量价交互后，三段净收益均低于原始 G150",
            [
                base,
                ("main", "仅主效应", "#b8550a", "--"),
                ("cross", "主效应 + 交互", "#007464", "-"),
            ],
        ),
        (
            "components",
            "残差缩量缓和了 2024 年的回撤，但后两段没有延续",
            [
                base,
                ("level", "长期低成交额", "#7b51a8", "--"),
                ("shock", "相对缩量", "#b8550a", ":"),
                ("residual", "残差缩量", "#007464", "-"),
            ],
        ),
    ]
    if market:
        annual = pd.read_csv(
            checked(DEST / "annual.csv", meta["files"]["annual.csv"]), dtype={"year": str}
        )
        data = pd.concat([data, benchmark_paths(data, annual)], ignore_index=True)
        pool = ("market", "股票池等权满仓", "#a64716", "--")
        matched = ("matched", "等权 · 与 G150 同仓位", "#007967", "-.")
        common = ("market", "股票池等权满仓", "#373b46", "-.")
        panels = [
            ("market", "原始 G150 与市场基准", [base, pool, matched]),
            *[(name + "_market", title, [*styles, common]) for name, title, styles in panels],
        ]
    for filename, title, styles in panels:
        fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.9), height_ratios=[1.2, 1.0])
        fig.subplots_adjust(
            left=0.075, right=0.965, bottom=0.127, top=0.704, wspace=0.21, hspace=0.39
        )
        fig.text(
            0.04,
            0.93,
            title,
            fontsize=21,
            weight="bold",
        )
        fig.text(
            0.04,
            0.876,
            (
                "策略已扣费，基准未扣费。各段独立起算，上排标注期末累计收益，下排标注最大回撤幅度。"
                if market
                else "每年独立以 350 万元起算，20 只等权，目标总仓 80%。各图上方依次标注期末净收益和最大回撤幅度。"
            ),
            color=grey,
            fontsize=11 if len(styles) > 4 else 12,
        )
        fig.legend(
            handles=[
                Line2D([0], [0], lw=2.6, label=label, color=c, ls=ls) for _, label, c, ls in styles
            ],
            loc="upper right",
            bbox_to_anchor=(0.97, 0.861),
            frameon=False,
            ncol=len(styles),
            fontsize=12,
        )
        fig.text(
            0.04,
            0.819,
            "Phase 24    /    历史回测" if market else "Phase 24    /    历史扣费回放",
            color=grey,
            fontsize=12,
        )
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
                    ax.plot(
                        range(len(ts)),
                        s,
                        color=c,
                        ls=ls,
                        lw=2.1 if market and arm == "G150" else 1.75,
                    )
                    label = f"{s.iloc[-1]:+.2%}" if i == 0 else f"{-s.min():.2%}"
                    ax.text(
                        (k + 0.5) / len(styles),
                        1.065,
                        label,
                        transform=ax.transAxes,
                        ha="center",
                        color=c,
                        fontsize=10.5 if len(styles) > 4 else 12.5,
                        weight="bold",
                    )
                if j == 0:
                    label = "累计收益" if market else "累计净收益"
                    ax.set_ylabel(label if i == 0 else "回撤", fontsize=12, color=dark, labelpad=4)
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
                    (
                        min(-0.34, data.cumulative.min() - 0.02),
                        max(0.48, data.cumulative.max() + 0.025),
                    )
                    if i == 0
                    else (-0.35, 0.012)
                )
                ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        fig.text(
            0.04,
            0.037,
            (
                "基准为同期沪深可评分股票池，每 20 个交易日等权重置，仅在策略计划持有窗口满仓。2026 年收益未年化。"
                if market
                else "横轴为交易日期。各段独立回测，2026 年收益不年化。2024 年至 2026 年为历史时间外复核，并非全新盲测。"
            ),
            fontsize=11,
            color=grey,
        )
        with (DEST.parent / f"{filename}.png").open("xb") as stream:
            fig.savefig(stream, format="png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", action="store_true", help="Create separate market comparisons")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        plot(market=parser.parse_args().market)
