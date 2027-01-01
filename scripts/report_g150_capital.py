"""Read-only ledger verification and paired G150 capacity figure."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_g150_capital as trial

DEV = "8303596dc2cd128df2fa220a82c5e84e9e44636821d25d0b909a81e0c5848ffc"
TEST = "06c89ba9301023cf0ee4b1252b403df5eeaff28f953930b602da6c3ae52d629e"


def verify() -> list:
    results = []
    for phase, digest in (("development", DEV), ("validation", TEST)):
        root = trial.OUT / phase
        data = json.loads(trial.checked(root / "receipt.json", digest).read_text())
        lock = json.loads(trial.checked(root / "lock.json", data["lock"]).read_text())
        trial.checked(trial.PLAN, lock["rules"]["plan"])
        if (
            lock["development"] != (DEV if phase == "validation" else None)
            or data["assessment"] != trial.assess(data["totals"])
            or lock["rules"]["window"] != 2
        ):
            raise ValueError("Inconsistent receipt")
        tables = {
            k: pd.read_csv(trial.checked(root / (k + ".csv"), v), float_precision="round_trip")
            for k, v in data["files"].items()
        }
        reference = trial.base.accounts(phase, lock["reference"])["2"][0][0]
        dates = [m["date"] for m in reference["marks"]]
        summary = tables["summary"].set_index("principal")
        if summary.index.tolist() != list(trial.CAPITALS):
            raise ValueError("Inconsistent capital set")
        for amount in trial.CAPITALS:
            if amount == trial.REFERENCE:
                ledger = reference
            else:
                files = data["accounts"][str(amount)]
                account = {
                    k: json.loads(trial.checked(root / str(amount) / (k + ".json"), v).read_text())
                    for k, v in files.items()
                }
                if account["start"] != {"window": 2, "lock": data["lock"]}:
                    raise ValueError("Account not sealed")
                ledger = account["ledger"]
            if ledger["schedule"] != lock["targets"] or ledger["weights"] != reference["weights"]:
                raise ValueError("Unpaired targets")
            daily, rots, years = [
                tables[k].loc[tables[k].principal == amount]
                for k in ("daily", "rotations", "years")
            ]
            marks = pd.DataFrame(ledger["marks"])
            if daily.date.tolist() != dates or marks.date.tolist() != dates:
                raise ValueError("Unpaired dates")
            nav = marks.net_assets.to_numpy()
            ret = nav / np.r_[amount, nav[:-1]] - 1
            dd = nav / np.maximum.accumulate(np.r_[amount, nav])[1:] - 1
            exposure = marks.market_value.to_numpy() / nav
            expected = np.column_stack([ret, dd, exposure, nav / amount])
            np.testing.assert_allclose(
                daily[["net_return", "drawdown", "exposure", "wealth"]], expected, atol=1e-10
            )
            buys = sum(
                float(e["notional"])
                for e in ledger["journal"]
                if e["kind"] == "fill" and e["side"] == "buy"
            )
            budget = sum(
                float(a["budget"])
                for a in ledger["attempts"]
                if a["side"] == "buy" and not a.get("topup")
            )
            np.testing.assert_allclose(
                [nav[-1] / amount, buys, budget],
                [
                    np.prod(1 + years.net),
                    rots.d1_amount.sum() + rots.d2_amount.sum(),
                    rots.requested.sum(),
                ],
                rtol=1e-10,
            )
            x = summary.loc[amount]
            np.testing.assert_allclose(
                [x.net, x.cagr, x.drawdown, x.sharpe, x.exposure, x.later, x.buy_ratio, x.profit],
                [
                    nav[-1] / amount - 1,
                    (nav[-1] / amount) ** (252 / len(nav)) - 1,
                    -min(dd),
                    ret.mean() / ret.std(ddof=1) * np.sqrt(252),
                    exposure.mean(),
                    exposure[daily.session.to_numpy() >= 3].mean(),
                    buys / budget,
                    nav[-1] - amount,
                ],
                rtol=1e-9,
            )
            for k in ("buy_ratio", "volume_gap", "later", "sharpe", "cagr"):
                np.testing.assert_allclose(x[k], data["totals"][str(amount)][k], rtol=1e-10)
        print(phase, len(tables["daily"]), len(tables["rotations"]), data["assessment"])
        results.append((tables["daily"], summary))
    return results


def chart(results: list, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter

    for name in ("STHeiti Light.ttc", "Supplemental/Arial Unicode.ttf"):
        path = Path("/System/Library/Fonts") / name
        if path.is_file():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": "#173239",
            "xtick.color": "#466266",
            "ytick.color": "#466266",
            "axes.labelcolor": "#173239",
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.5), height_ratios=[1.35, 1, 0.83])
    fig.subplots_adjust(left=0.078, right=0.972, top=0.816, bottom=0.102, wspace=0.205, hspace=0.36)
    fig.text(0.05, 0.94, "G150  |  本金规模、收益风险与成交能力", weight="bold", size=21)
    fig.text(
        0.05,
        0.89,
        "每段独立起步，段内连续复利。两日建仓，20 只等权，80% 目标仓位。收益已扣交易成本。",
        size=12,
    )
    colors = ("#75529e", "#007c68", "#2065b3", "#d3551e")
    for j, (daily, summary) in enumerate(results):
        top, mid, bar = axes[:, j]
        top.set_title(
            ("开发期    2020 至 2023", "历史复核    2024 至 2026-09-24")[j],
            loc="left",
            size=14,
            pad=12,
        )
        for i, (amount, color) in enumerate(zip(trial.CAPITALS, colors, strict=True)):
            f = daily[daily.principal == amount]
            width = 1.8 if i == 3 else 1.35
            top.plot(f.wealth.to_numpy() - 1, label=f"{amount // 10000} 万", color=color, lw=width)
            mid.plot(f.drawdown.to_numpy(), color=color, lw=width)
            heights = summary.loc[amount, ["buy_ratio", "later"]].to_numpy(float)
            centers = np.array([0, 1]) + (i - 1.5) * 0.21
            bar.bar(centers, heights, color=color, width=0.18)
            for x, y in zip(centers, heights, strict=True):
                bar.text(x, y + 0.026, f"{y:.1%}", size=9.5, ha="center")
        bar.set_ylim(0, 1.12)
        bar.set_xticks([0, 1], ["两日买入预算兑现率", "第 3–20 日平均仓位"], size=11)
        dates = f.date.tolist()
        idx = [0]
        idx += [i for i in range(1, len(dates)) if dates[i][:4] != dates[i - 1][:4]] + [
            len(dates) - 1
        ]
        for ax, label in ((top, "累计净收益"), (mid, "回撤"), (bar, "成交与仓位")):
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color="#dfe8ea")
            if not j:
                ax.set_ylabel(label, size=12)
            if ax is not bar:
                ax.set_xlim(0, len(dates) - 1)
                ax.set_xticks(idx, [dates[t][:7] for t in idx])
                ax.axhline(0, lw=0.8, color="#9bb3b8")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.986, 0.98),
        frameon=False,
        ncol=4,
        fontsize=11,
        columnspacing=1.2,
    )
    fig.text(
        0.055,
        0.032,
        "兑现率按买入成交额除以首日应买预算计算，次日补买不重复计入预算。历史复核不是首次盲测。",
        size=11,
    )
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    trial.study.r.old.limits()
    with tempfile.TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        chart(verify(), trial.OUT / "comparison.png")
