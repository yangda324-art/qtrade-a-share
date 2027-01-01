"""Verify Phase 34 outputs without rerunning the trading simulation."""

from __future__ import annotations

import json
import os
import tempfile
from decimal import Decimal as D
from pathlib import Path

import pandas as pd

from scripts import study_g150_reset as s
from scripts.replay_g150_continuous import checked

DEV = "a46646c78af87bc6459afacb479ef11a534c9c6d6ab8149c8cb8b565dbc9002a"
VAL = "f132607d4263d2a547d6f465dc66a02d270dd0e4fe1629939d85ad591b8e4e3e"


def verify() -> tuple:
    checked(s.PLAN, s.PIN)
    checked(s.PLAN.with_name("paired.patch"), s.PATCH)
    dev, lock = s.read("development", DEV)
    val, second = s.read("validation", VAL)
    checked(Path(s.__file__), lock["rules"]["script"])
    checked(Path(s.previous.__file__), s.PREVIOUS_SHA)
    if (
        lock["rules"] != second["rules"]
        or second["development"] != DEV
        or val["chosen"] != dev["chosen"]
        or second["modes"] != list(dict.fromkeys(("drift", dev["chosen"])))
    ):
        raise ValueError("Invalid validation freeze")
    frames, results, moves = [], [], []
    for phase, meta in (("development", dev), ("validation", val)):
        root = s.OUT / phase
        old, plans, _, _, _ = s.previous.original(phase)
        dates = sorted(plans["g150"])
        paths = []
        for key, row in meta["results"].items():
            obj = json.loads((root / (key + ".json")).read_text())
            books, flows = obj["books"], obj["moves"]
            if obj["lock"] != meta["lock"]:
                raise ValueError("Unverified account")
            recomputed, frame = s.measure(books, flows)
            if (
                recomputed != row
                or s.judge(row, meta["results"]["drift"]) != meta["decisions"][key]
            ):
                raise ValueError("Unreconciled result")
            if (
                abs(
                    frame.net_return.add(1).groupby(frame.index.str[:4]).prod().prod()
                    - 1
                    - row["net"]
                )
                > 1e-10
            ):
                raise ValueError("Compounding mismatch")
            # Check every eligible close independently of the triggering function.
            days = list(frame.index)
            expected = []
            for j in range(days.index(dates[0]) + 1, days.index(dates[-1])):
                x, y = (b["marks"][j] for b, _ in books)
                a, b = (D(str(r["net_assets"])) for r in (x, y))
                if key == "drift":
                    continue
                if key == "band":
                    if 10 * abs(a - b) <= 2 * (a + b):
                        continue
                elif (j - days.index(dates[0])) % int(key[1:]):
                    continue
                req, flow = s.transfer(x, y)
                expected.append((days[j], days[j + 1], req, flow))
            if expected != [
                (m["signal"], m["date"], D(m["requested"]), D(m["flow"])) for m in flows
            ]:
                raise ValueError("Missed reset or early execution")
            for (book, stats), leg, sign in zip(books, s.LEGS, (1, -1), strict=True):
                cash = 0
                for e in book["journal"]:
                    if e["kind"] == "internal":
                        cash += D(e["amount"])
                if cash != sum(sign * t[-1] for t in expected):
                    raise ValueError("Cash imbalance")
                if D(str(book["marks"][-1]["net_assets"])) - 500000 - cash != D(str(stats["net"])):
                    raise ValueError("Internal flow recorded as investment profit")
                if not flows and book != old[leg, 50][0]:
                    raise ValueError("Baseline mismatch")
            results.append(
                dict(
                    phase=phase,
                    mode=key,
                    **{k: v for k, v in row.items() if not isinstance(v, dict)},
                    **row["costs_by_type"],
                    g150_profit=books[0][1]["net"],
                    lowvol_profit=books[1][1]["net"],
                    extra_cost=round(row["costs"] - meta["results"]["drift"]["costs"], 2),
                )
            )
            moves.extend(dict(phase=phase, mode=key, **m) for m in flows)
            paths.append(frame.add_prefix(key + "_"))
        full = pd.concat(paths, axis=1)
        pd.testing.assert_frame_equal(
            full,
            pd.read_csv(root / "daily.csv", index_col="date", float_precision="round_trip"),
            check_exact=True,
        )
        frames.append(full)
        if meta["passed"] != (
            dev["decisions"][dev["chosen"]]["passed"]
            and meta["decisions"][meta["chosen"]]["passed"]
        ):
            raise ValueError("Invalid acceptance decision")
    return frames, results, moves


def chart(frames: list, moves: list) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    for name in ("STHeiti Light.ttc", "Supplemental/Arial Unicode.ttf"):
        file = Path("/System/Library/Fonts") / name
        if file.is_file():
            font_manager.fontManager.addfont(file)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=file).get_name()
            break
    ink = "#183845"
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": "#476071",
            "ytick.color": "#476071",
            "font.size": 11,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2), height_ratios=(1.22, 1))
    fig.subplots_adjust(left=0.078, right=0.97, bottom=0.12, top=0.80, hspace=0.14, wspace=0.15)
    fig.text(0.04, 0.924, "五五分之后，要不要再平衡？", size=21, weight="bold")
    fig.text(
        0.04,
        0.862,
        "两段各从 100 万元起步。左列比较五种方案，右列仅复核不再平衡与 60% 阈值，两者逐日相同。",
        size=12,
    )
    styles = {
        "drift": ("不再平衡", "#194a85", 1.9),
        "d20": ("20 日", "#728895", 1.1),
        "d60": ("60 日", "#84629c", 1.1),
        "d120": ("120 日", "#198378", 1.1),
        "band": ("60% 阈值", "#c25413", 1.9),
    }
    for j, f in enumerate(frames):
        top, low = axes[:, j]
        top.set_title(
            ("开发期    2020–2023", "历史复核    2024–2026.09.24")[j],
            loc="left",
            fontsize=14,
            pad=12,
        )
        x = range(len(f))
        for ax in (top, low):
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", lw=0.7, color="#e1e7ec")
            ax.set_axisbelow(True)
            ax.set_xlim(0, len(f) - 1)
            ax.tick_params(length=0, pad=6)
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        top.tick_params(labelbottom=False)
        top.axhline(0, color="#9aadb4", lw=1)
        low.axhspan(0.4, 0.6, color="#eaf4f2", alpha=0.6)
        for h in [0.4, 0.6]:
            low.axhline(h, color="#8da6af", lw=1, ls="--")
        low.set_ylim(0.37, 0.665)
        low.set_yticks([0.40, 0.45, 0.50, 0.55, 0.60, 0.65])
        low.set_xticks(
            [round(i * (len(f) - 1) / 4) for i in range(5)],
            [f.index[round(i * (len(f) - 1) / 4)][:7] for i in range(5)],
        )
        for k, (name, color, width) in styles.items():
            if k + "_wealth" not in f:
                continue
            ls = (0, (4, 4)) if k == "band" else "-"
            top.plot(x, f[k + "_wealth"] - 1, label=name, color=color, lw=width, ls=ls)
            if k in ("drift", "band"):
                low.plot(x, f[k + "_g150_weight"], lw=width, color=color, ls=ls)
        if j == 0:
            top.set_ylabel("累计净收益")
            low.set_ylabel("G150 资金占比")
            (event,) = [m for m in moves if m["mode"] == "band" and m["phase"] == "development"]
            idx = f.index.get_loc(event["signal"])
            w = event["g150_before"]
            label = event["signal"] + f"    {w:.2%}"
            pos = (0.16, 0.86)
        else:
            idx = f.index.get_loc(f.drift_g150_weight.idxmin())
            w = f.drift_g150_weight.iloc[idx]
            label = f.index[idx] + f"    {w:.2%}，未低于 40%"
            pos = (0.24, 0.11)
        low.scatter(idx, w, color=ink, zorder=4, s=26)
        low.annotate(
            label,
            xy=(idx, w),
            xytext=pos,
            textcoords="axes fraction",
            arrowprops={"arrowstyle": "-", "color": ink},
            size=10.5,
        )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=5,
        frameon=False,
        fontsize=11,
        columnspacing=1.2,
        loc="upper right",
        bbox_to_anchor=(0.982, 0.972),
    )
    fig.text(
        0.04,
        0.037,
        "下图只比较原版和阈值组。G150 占比低于 40% 或高于 60%，才会在下一交易日尝试划款。图中收益已扣除模拟交易费用。",
        size=11,
    )
    with (s.OUT / "comparison.png").open("xb") as fp:
        fig.savefig(fp, format="png", dpi=120)
    plt.close(fig)


def export() -> None:
    frames, summary, moves = verify()
    with tempfile.TemporaryDirectory() as directory:
        os.environ["MPLCONFIGDIR"] = directory
        chart(frames, moves)
    for name, data in (("summary", summary), ("transfers", moves)):
        pd.DataFrame(data).to_csv(s.OUT / (name + ".csv"), mode="x", index=False)
    print([len(f) for f in frames], len(summary), len(moves))
