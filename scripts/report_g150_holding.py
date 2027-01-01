"""Verify the paired historical receipts before publishing the Phase 27 figure."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_g150_holding as trial

DEV = "389d7aa6f7309c07004ea3962b0130d508793beaf0d65e3d3dcf2aa531951dfd"
HISTORY = "73df4ad9a09f1cdd0e32a81f0a8c14f255407844fab31885e86c9a18020b29d7"


def verified() -> dict:
    paths = {}
    for phase, digest in (("development", DEV), ("validation", HISTORY)):
        folder = trial.OUT / phase
        check = trial.study.checked
        meta = json.loads(check(folder / "receipt.json", digest).read_text())
        lock = json.loads(check(folder / "lock.json", meta["lock"]).read_text())
        check(trial.OUT / "diagnosis.csv", lock["diagnosis"])
        if (
            lock["dev"] != (DEV if phase == "validation" else None)
            or lock["rules"]["plan"] != trial.PIN
        ):
            raise ValueError("Unpaired study")
        if trial.compare(meta["conditional"], meta["baseline"]) != meta["decision"]:
            raise ValueError("Acceptance mismatch")
        df = pd.read_csv(
            check(folder / "daily.csv", meta["daily"]),
            index_col="date",
            float_precision="round_trip",
        )
        new = [
            tuple(
                json.loads(
                    check(folder / "conditional" / (k + ".json"), meta["account"][k]).read_text()
                )
                for k in ("ledger", "summary")
            )
        ]
        old = trial.BASE.accounts(phase, lock["base"])["2"]
        if (
            new[0][0]["schedule"] != old[0][0]["schedule"]
            or lock["targets"] != old[0][0]["schedule"]
        ):
            raise ValueError("Roster changed")
        for prefix, key, books in (("base", "baseline", old), ("conditional", "conditional", new)):
            actual, years, path = trial.evaluate(books)
            if (
                actual != meta[key]
                or years != meta["years"][key]
                or not df.index.equals(path.index)
            ):
                raise ValueError("Account mismatch")
            np.testing.assert_allclose(df[path.add_prefix(prefix + "_").columns], path, atol=1e-12)
            np.testing.assert_allclose(
                np.prod([1 + y["net"] for y in years]), 1 + actual["net"], rtol=1e-10
            )
        print(phase, meta["decision"], flush=True)
        paths[phase] = df
    return paths


def chart(paths: dict, target: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter

    for name in ["STHeiti Light.ttc", "Supplemental/Arial Unicode.ttf"]:
        f = Path("/System/Library/Fonts") / name
        if f.is_file():
            font_manager.fontManager.addfont(f)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
            break
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": "#102f36",
            "xtick.color": "#4d6165",
            "ytick.color": "#4d6165",
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(12.8, 9.4), height_ratios=[1, 1.25, 1])
    fig.subplots_adjust(left=0.071, right=0.974, top=0.81, bottom=0.09, hspace=0.44, wspace=0.21)
    fig.text(0.055, 0.939, "G150  |  提高持仓比例，是否改善收益与风险？", size=21, weight="bold")
    fig.text(
        0.055,
        0.892,
        "首行按调仓后的交易日取平均，虚线为 80% 目标。下两行按实际日期，含建仓和退出，已扣交易成本。",
        size=12,
    )
    for j, (phase, df) in enumerate(paths.items()):
        top, mid, bot = axes[:, j]
        title = (
            "开发期    2020 至 2023" if phase == "development" else "历史复核    2024 至 2026-09-24"
        )
        top.set_title(title, loc="left", size=14, pad=13)
        top.axhline(0.8, color="#657377", ls="--", lw=1)
        for prefix, color, label in [
            ("base", "#206495", "原两日建仓"),
            ("conditional", "#c15021", "有条件第三天补仓"),
        ]:
            group = df[df.base_session > 0].groupby("base_session")[prefix + "_exposure"].mean()
            top.plot(group.index, group, color=color, label=label, lw=2, marker=".", ms=4)
            mid.plot(df[prefix + "_wealth"].to_numpy() - 1, color=color, lw=1.45)
            bot.plot(df[prefix + "_drawdown"].to_numpy(), color=color, lw=1.4)
        top.set_ylim(0.23, 0.855)
        top.set_xticks([1, 2, 3, 5, 10, 15, 20])
        top.set_xlim(0.85, 20.15)
        for ax, desc in zip((top, mid, bot), ("平均仓位", "累计净收益", "回撤"), strict=True):
            ax.spines[:].set_visible(False)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color="#dfebeb")
            ax.tick_params(length=0, pad=6)
            if not j:
                ax.set_ylabel(desc, size=12)
            if ax is not top:
                ax.axhline(0, color="#9eb2b6", lw=0.8)
                ticks = [df.index.searchsorted(year) for year in sorted(set(df.index.str[:4]))] + [
                    len(df) - 1
                ]
                ax.set_xticks(ticks, [df.index[t][:7] for t in ticks])
                ax.set_xlim(0, len(df) - 1)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=False,
        ncol=2,
        fontsize=12,
    )
    fig.text(
        0.055,
        0.025,
        "正常持仓期为每轮第 3 至 20 个交易日。两段各以 350 万元起步，段内跨年连续；历史复核并非首次盲测。",
        size=11,
    )
    with target.open("xb") as out:
        fig.savefig(out, format="png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    trial.study.r.old.limits()
    with tempfile.TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        chart(verified(), trial.OUT / "comparison.png")
