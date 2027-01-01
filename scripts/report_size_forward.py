"""Chinese presentation of the sealed, development-only Phase 15 comparisons."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from scripts.study_size_forward import OUT, PIN, fs, raw, stage

DEST = OUT / "tables"
DISPLAY = {
    "G150": "当日成交额代理",
    "Amount_Mean_20D": "20 日平均成交额",
    "G126": "当日典型价格",
    "G170": "量价与均价变化复合项",
    "SmallTotal": "小总市值",
    "SmallFloat": "小流通市值",
    "ILLIQ_20D": "Amihud 非流动性",
    "Volatility_60D": "60 日波动率",
}


def ranking(table: pd.DataFrame) -> pd.DataFrame:
    fields = dict(
        learned_rank="学习方向排名",
        factor="因子",
        source="来源",
        group="相关组",
        quality="质量达标",
        quality_rate="首折达标日占比",
        coverage_train="首折覆盖率",
        coverage_valid="验证覆盖率",
        raw_ic="原符号Rank IC",
        raw_rank="原符号排名",
        learned_ic="学习方向Rank IC",
        learned_icir="ICIR（非年化）",
        learned_positive_quarters="正季度数",
        learned_hac_se="HAC标准误",
        abs_maxT_p="单列双侧maxT p值",
    )
    for q in range(1, 5):
        fields[f"direction_q{q}"] = f"Q{q}训练方向"
        fields[f"learned_q{q}"] = f"Q{q}验证IC"
    out = table[list(fields)].rename(columns=fields)
    out.insert(2, "关注项释义", table.factor.map(DISPLAY))
    out["质量达标"] = table.quality.map({True: "是", False: "否"})
    for col in ("学习方向排名", "原符号排名"):
        out[col] = out[col].astype("Int64")
    return out


def plot(rounds: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = rounds[rounds.winner]
    if len(selected) != 4 or rounds["round"].max() != 5:
        raise ValueError("Expected the frozen four-feature path")
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Hiragino Sans GB", "Arial Unicode MS"],
            "text.color": "#163340",
            "xtick.color": "#325165",
            "ytick.color": "#546a71",
            "font.size": 10.5,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.9), dpi=146)
    fig.subplots_adjust(left=0.075, bottom=0.30, right=0.975, top=0.70, wspace=0.24)
    fig.text(0.034, 0.916, "小市值因子的排名，为何在第一轮后下降？", weight="bold", fontsize=19)
    fig.text(
        0.035,
        0.847,
        "沪深 A 股   /   2022–2023 开发期   /   2023 年四个季度共 31 个验证日   /   目标为未来 20 日含权毛收益排名",
        color="#486371",
        fontsize=11,
    )
    for axis in (a, b):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=7)
        axis.grid(axis="y", color="#e1e9e7")
        axis.set_axisbelow(True)
    a.set_title("A、B 两组入选路径相同", loc="left", fontsize=14, weight="bold", pad=29)
    b.set_title("B 组候选排名（越靠上越好）", loc="left", fontsize=14, weight="bold", pad=29)
    a.text(0, 1.05, "逐轮组合平均 Rank IC", transform=a.transAxes, color="#557079")
    a.plot(selected["round"], selected.ic, "o-", color="#007768", lw=2.5, ms=7)
    a.set_ylim(0.212, 0.236)
    a.set_yticks([0.215, 0.220, 0.225, 0.230, 0.235])
    a.set_xlim(0.56, 4.49)
    a.set_xticks([1, 2, 3, 4], ["G150", "G126", "G170", "20 日均额"])
    for i, row in enumerate(selected.itertuples()):
        a.text(i + 1, row.ic + 0.0013, f"{row.ic:.5f}", ha="center", color="#006655", weight="bold")
        a.text(
            i + 1,
            -0.23,
            "首轮" if not i else f"{row.delta:+.5f}",
            transform=a.get_xaxis_transform(),
            ha="center",
        )
    a.text(
        0.0,
        -0.40,
        "第 5 轮：没有因子同时达到增量和季度稳定性门槛。",
        transform=a.transAxes,
        color="#486371",
    )
    b.set_xlim(0.69, 5.32)
    b.set_ylim(710, -35)
    b.set_yticks([1, 200, 400, 600])
    b.set_xticks(np.arange(1, 6), ["第 1 轮", "第 2 轮", "第 3 轮", "第 4 轮", "停止轮"])
    for j, (factor, color, marker) in enumerate(
        zip(fs.WATCH[:3], ["#006f9e", "#ab5400", "#008065"], ["o", "s", "^"], strict=True)
    ):
        z = rounds[rounds.factor == factor]
        b.plot(
            z["round"],
            z["rank"],
            marker=marker,
            color=color,
            lw=2,
            ms=6,
            label=DISPLAY[factor].split(" ")[0],
        )
        y = -0.205 - 0.107 * j
        b.text(
            -0.04,
            y,
            DISPLAY[factor].split(" ")[0],
            color=color,
            ha="right",
            transform=b.transAxes,
            fontsize=10,
        )
        for x, r in zip(z["round"], z["rank"], strict=True):
            b.text(
                x,
                y,
                str(r),
                color=color,
                transform=b.get_xaxis_transform(),
                ha="center",
                weight="bold",
            )
    b.legend(
        loc="lower left",
        bbox_to_anchor=(-0.015, 1.003),
        frameon=False,
        ncol=3,
        borderpad=0,
        fontsize=9.5,
    )
    fig.text(
        0.035,
        0.037,
        "首轮按单列 IC 排名，后续按加入已有组合后的 IC 增量排名。没有使用后续年份收益，也没有模拟交易。",
        color="#58707a",
        fontsize=10,
    )
    with (DEST / "selection.png").open("xb") as f:
        fig.savefig(f, format="png")
    plt.close(fig)


def main() -> None:
    sys.addaudithook(stage._no_network)
    lock = json.loads((OUT / "lock.json").read_text())
    if lock["plan"] != PIN or lock["selection"]["A"] != lock["selection"]["B"]:
        raise ValueError("Not the paired result")
    for file, stamp in lock["files"].items():
        if raw.fingerprint(OUT / file) != stamp:
            raise ValueError("Results changed")
    tenders = pd.read_csv(OUT / "B_rounds.csv")
    details = ranking(pd.read_csv(OUT / "ranking.csv"))
    DEST.mkdir(exist_ok=False)
    details.to_csv(
        DEST / "ranking_679.csv", mode="x", encoding="utf-8-sig", index=False, float_format="%.8f"
    )
    focus = tenders.loc[tenders.factor.isin(fs.WATCH) | tenders.winner]
    focus.to_csv(DEST / "focus.csv", mode="x", encoding="utf-8-sig", index=False)
    plot(tenders)


if __name__ == "__main__":
    main()
