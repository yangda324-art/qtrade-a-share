"""Post-validation attribution using only stored forecasts, labels and ledgers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_fixed_validation as replay
from scripts import score_fixed_validation as f

TITLES = {"equal": "因子等权（暂估）", "ols": "OLS"}
COLORS = {"equal": "#12658a", "ols": "#ba4c25"}


def attribution() -> tuple[pd.DataFrame, dict]:
    manifest, clock, _ = f.protocol()
    replay.v.locked(f.OUT, clock)
    meta = json.loads(f.checked(f.OUT / "validation.json", replay.GATE).read_text())
    audit = f.checked(f.OUT / "daily.csv", meta["files"]["daily.csv"])
    daily = pd.read_csv(audit).set_index(["signal", "model"])
    key = "validation_outcomes.parquet"
    outcomes = f.pq.ParquetFile(f.checked(f.PANEL / key, manifest["outputs"][key]))
    ledgers = {
        name: json.loads((f.OUT / "replay" / (name + "_ledger.json")).read_text())
        for name in meta["eligible"]
    }
    rows = []
    for i, d in enumerate(clock.signal):
        frame = outcomes.read_row_group(
            i, columns=["code", "gross_return"], use_threads=False
        ).to_pandas()
        with np.load(f.OUT / (d + ".npz")) as a:
            scores, codes = a["scores"], a["codes"]
        gross = frame.set_index("code").loc[codes, "gross_return"]
        for model, ledger in ledgers.items():
            order = np.lexsort((codes, -scores[:, f.MODELS.index(model)]))[:20]
            live = d in ledger["schedule"]
            if live and ledger["schedule"][d] != codes[order].tolist():
                raise ValueError("Executed a different list")
            data = daily.loc[(d, model)]
            top = gross.iloc[order]
            rows.append(
                dict(
                    model=model,
                    signal=d,
                    scheduled=live,
                    covered=top.notna().sum(),
                    pool=data.benchmark,
                    top20=top.mean(),
                    delta20=top.mean() - data.benchmark,
                    delta5pct=data.top5,
                    delta20pct=data.g1 - data.benchmark,
                )
            )
    return pd.DataFrame(rows), ledgers


def chart(rows: pd.DataFrame, ledgers: dict, dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as dates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fonts
    from matplotlib.ticker import PercentFormatter

    font = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    if font.exists():
        fonts.fontManager.addfont(font)
        plt.rcParams["font.family"] = fonts.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "font.size": 11,
            "text.color": "#162c40",
            "xtick.color": "#3f5668",
            "ytick.color": "#3f5668",
        }
    )
    fig = plt.figure(figsize=(11, 9.6))
    grid = fig.add_gridspec(
        3,
        2,
        left=0.09,
        right=0.965,
        bottom=0.105,
        top=0.875,
        wspace=0.26,
        hspace=0.54,
        height_ratios=[1, 1.22, 1],
    )
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    nav, weight = (fig.add_subplot(grid[i, :]) for i in [1, 2])
    fig.text(0.06, 0.951, "2024 年验证   |   从选股排名到实际账户", fontsize=20, weight="bold")
    fig.text(0.06, 0.912, "前 20 名相对当期候选池的平均 20 日毛收益差（百分点）", fontsize=12)
    for ax, (model, ledger) in zip(axes, ledgers.items(), strict=True):
        color = COLORS[model]
        a = rows[rows.model == model]
        values = [100 * x.delta20.mean() for x in (a, a[a.scheduled])]
        bars = ax.barh([1, 0], values, height=0.44, color=color)
        ax.set_yticks([1, 0], ["全部 44 期", "调仓 11 期"])
        ax.axvline(0, color="#8999a8", lw=0.85)
        ax.set(xlim=(-1.95, 1.05), ylim=(-0.5, 1.5))
        ax.bar_label(bars, fmt="%+.2f", padding=4)
        ax.set_title(TITLES[model], loc="left", fontsize=13, color=color)
        marks = pd.DataFrame(ledger["marks"])
        t = pd.to_datetime(marks.date)
        nav.plot(t, marks.net_assets / 3500000 - 1, color=color, lw=1.9, label=TITLES[model])
        weight.plot(t, marks.market_value / marks.net_assets, color=color, lw=1.7)
    nav.set_title("扣费后累计收益率", loc="left", fontsize=14, pad=10)
    nav.axhline(0, color="#607a88", lw=0.9)
    nav.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    weight.set_title("每日收盘持股市值 / 账户净资产", loc="left", fontsize=14, pad=10)
    for ax in [nav, weight]:
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"))
        ax.xaxis.set_major_locator(dates.MonthLocator())
        ax.xaxis.set_major_formatter(dates.DateFormatter("%m 月"))
        ax.grid(axis="y", color="#dce5ea", lw=0.85)
    for ax in fig.axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
    fig.text(
        0.06,
        0.042,
        "44 期收益有重叠，不能累加。每组起始 350 万元。等权组有一处除权参考价差异未核实，详见报告。",
        fontsize=10,
    )
    with dest.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    sys.addaudithook(f.stage._no_network)
    rows, ledgers = attribution()
    rows.to_csv(f.OUT / "head.csv", index=False, mode="x")
    chart(rows, ledgers, f.OUT / "phase4.png")
