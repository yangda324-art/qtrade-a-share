"""Read-only accounting checks and single-write outputs for the allocation study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import study_g150_allocation as a
from scripts.replay_g150_continuous import checked, fingerprint, save


def rebuild(phase: str, lock: dict, files: dict) -> tuple:
    root = a.OUT / phase
    books, plans, _, _, meta = a.original(phase)
    if lock["phase"] != phase or lock["rules"]["plan"] != a.PIN:
        raise ValueError("Wrong study")
    weights = tuple(lock["weights"])
    expected = {
        f"{kind}_{amount // 10000}"
        for w in weights
        if w != 50
        for kind, amount in zip(("g150", "lowvol"), a.balances(w), strict=True)
    }
    if set(files) != expected:
        raise ValueError("Unpaired allocation")
    a.load_accounts(root, fingerprint(root / "lock.json"), files, plans, books)
    rows, daily = a.analyze(books, weights)
    for key, name in (("100", "g150"), ("50", "lowvol_blend")):
        for metric, value in meta["totals"][name].items():
            if rows[key][metric] != value:
                raise ValueError("Reference changed")
    raw = pd.read_csv(root / "daily.csv", index_col="date", float_precision="round_trip")
    pd.testing.assert_frame_equal(raw, daily, check_exact=True)
    for w, values in rows.items():
        np.testing.assert_allclose(
            np.prod([1 + r for r in values["annual"].values()]),
            1 + values["net"],
            rtol=0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            -daily[f"w{w}_drawdown"].min(), values["drawdown"], rtol=0, atol=1e-10
        )
    return rows, {str(w): a.assess(rows, str(w)) for w in weights}, daily


def recover() -> None:
    """Only for the recorded interrupted JSON write; no strategy calls."""
    root = a.OUT / "development"
    partial = "3eef7a8d8c5064cd25fa4ecdc437a66d32a7b6e59f6a501b18bbd7c315a2075f"
    before = "01f22974d83315efbd714867ce1a63cc3af6c0003a5c18febaffa9ba874fca60"
    after = "b545788a47c3c90eab766e5d4cb3fd74269ad2c7dc057e365f0c8fbe3adcbd41"
    checked(Path(a.__file__), after)
    checked(a.PLAN, a.PIN)
    prefix = checked(root / "receipt.json", partial).read_text()
    if not prefix.endswith('"growth": '):
        raise ValueError("Not the incomplete boolean")
    data = json.loads(prefix.split(', "decisions": {')[0] + "}")
    lock = json.loads(checked(root / "lock.json", data["lock"]).read_text())
    checked(root / "daily.csv", data["daily"])
    if lock["rules"]["script"] != before or lock["weights"] != list(a.GRID):
        raise ValueError("Not the registered runner")
    rows, gates, _ = rebuild("development", lock, data["accounts"])
    if rows != data["results"]:
        raise ValueError("Original metrics changed")
    chosen = a.select(rows)
    data.update(
        decisions=gates,
        chosen=chosen,
        passed=gates[str(chosen)]["passed"],
        before_fix=before,
        after_fix=after,
        partial=partial,
    )
    if not json.dumps(data, allow_nan=False).startswith(prefix):
        raise ValueError("Incomplete output not reproduced")
    digest = save(root / "receipt_verified.json", data)
    print(chosen, digest)
    for w, row in rows.items():
        print(w, *[round(row[k], 6) for k in ("cagr", "drawdown", "sharpe")], gates.get(w))


DEV = "934dfcc8cc781c69ae1478bbe42b6f5802609269dd9e96a359ce5513e8a0ddef"
VALID = "471917d24409fe152f64f1fd5828160ed130e921bccd2eec058e397a0e542b75"


def verify() -> tuple:
    checked(a.PLAN, a.PIN)
    folder = a.OUT / "validation"
    val = json.loads(checked(folder / "receipt.json", VALID).read_text())
    lock = json.loads(checked(folder / "lock.json", val["lock"]).read_text())
    checked(Path(a.__file__), lock["rules"]["script"])
    dev = a.freeze_read(DEV, lock["rules"])
    pick = dev["chosen"]
    if lock["development"] != DEV or lock["weights"] != sorted({50, pick}) or val["chosen"] != pick:
        raise ValueError("Unregistered validation")
    for phase, meta in (("development", dev), ("validation", val)):
        root = a.OUT / phase
        seal = json.loads(checked(root / "lock.json", meta["lock"]).read_text())
        checked(root / "daily.csv", meta["daily"])
        rows, gates, frame = rebuild(phase, seal, meta["accounts"])
        if (
            rows != meta["results"]
            or gates != meta["decisions"]
            or gates[str(pick)]["passed"] != meta["passed"]
        ):
            raise ValueError("Decision not reproduced")
    return dev, val, frame


def plot(dev: dict, daily: pd.DataFrame, dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter

    for font in ("STHeiti Light.ttc", "Supplemental/Arial Unicode.ttf"):
        file = Path("/System/Library/Fonts") / font
        if file.is_file():
            font_manager.fontManager.addfont(file)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=file).get_name()
            break
    ink = "#18303d"
    gray = "#667d8c"
    colors = {100: "#395b91", 50: "#00816c", dev["chosen"]: "#bd531b"}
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
    fig = plt.figure(figsize=(14, 7.4))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.076,
        right=0.967,
        top=0.78,
        bottom=0.17,
        width_ratios=[1, 1.22],
        height_ratios=[1.24, 1],
        wspace=0.25,
        hspace=0.28,
    )
    left = fig.add_subplot(grid[:, 0])
    up, down = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    fig.text(0.037, 0.92, "G150 与低波动的资金分配", fontsize=22, weight="bold")
    fig.text(
        0.037,
        0.86,
        "比例为初始本金分配（G150 : 低波动），后续权重随净值变化。每段独立以 100 万元起步，收益已扣交易成本。",
        fontsize=12,
    )
    for ax in (left, up, down):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", lw=0.8, color="#e1e7ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_title("开发期    2020–2023", loc="left", pad=12, fontsize=14)
    left.set_xlim(0.117, 0.226)
    left.set_ylim(0.013, 0.16)
    left.set_xticks(np.arange(0.12, 0.23, 0.02))
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_xlabel("最大回撤幅度", labelpad=8)
    left.set_ylabel("复合年化收益", labelpad=6)
    limit = dev["decisions"]["50"]["limit"]
    left.axvspan(limit, 0.226, color="#fbf4ed", zorder=-3)
    left.axvline(limit, ls="--", color="#a68875", lw=1.1)
    left.text(limit + 0.002, 0.02, f"回撤上限 {limit:.2%}", fontsize=10, color="#93502a")
    for key, row in dev["results"].items():
        w = int(key)
        x, y = row["drawdown"], row["cagr"]
        color = colors.get(w, gray)
        left.scatter(x, y, s=80 if w in colors else 40, color=color, zorder=4)
        left.annotate(
            "原 G150" if w == 100 else f"{w}:{100 - w}",
            (x, y),
            xytext=(0, 10) if w == 100 else (-9, 3) if w >= 50 else (9, -3),
            ha="center" if w == 100 else "right" if w >= 50 else "left",
            textcoords="offset points",
            color=color,
            fontsize=11,
        )
    up.set_title("历史复核    2024–2026.09.24", loc="left", pad=12, fontsize=14)
    up.set_ylabel("累计净收益")
    down.set_ylabel("自高点回撤")
    t = np.arange(len(daily))
    for w, c in colors.items():
        label = "原 G150" if w == 100 else f"{w}:{100 - w}"
        width = 1.5 if w == 100 else 2
        up.plot(t, daily[f"w{w}_wealth"] - 1, color=c, lw=width, label=label)
        dd = daily[f"w{w}_drawdown"].to_numpy()
        down.plot(t, dd, lw=width, color=c)
        down.scatter(dd.argmin(), dd.min(), s=25, color=c, zorder=4)
    for ax in (up, down):
        ax.axhline(0, lw=1, color="#98a8ae")
        ax.set_xlim(0, len(t) - 1)
        ticks = np.linspace(0, len(t) - 1, 5, dtype=int)
        ax.set_xticks(ticks, [daily.index[j][:7] for j in ticks])
    up.tick_params(labelbottom=False)
    up.set_yticks(np.arange(-0.2, 1, 0.2))
    fig.legend(
        *up.get_legend_handles_labels(),
        frameon=False,
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.973, 0.973),
        fontsize=12,
    )
    fig.text(
        0.037,
        0.038,
        "左图越靠左上，历史收益与回撤的组合越有利。右图圆点标注最大回撤，复核期未再选比例，2026 年非全年。",
        size=11,
    )
    with dest.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=120)
    plt.close(fig)


def export() -> None:
    import os
    import tempfile

    dev, val, daily = verify()
    items = [
        dict(
            phase=phase, g150_pct=w, **{k: v for k, v in r.items() if k != "annual"}, **r["annual"]
        )
        for phase, meta in (("development", dev), ("validation", val))
        for w, r in meta["results"].items()
    ]
    with tempfile.TemporaryDirectory() as directory:
        os.environ["MPLCONFIGDIR"] = directory
        plot(dev, daily, a.OUT / "comparison.png")
    pd.DataFrame(items).to_csv(a.OUT / "summary.csv", mode="x", index=False)
    print(len(items), dev["chosen"], val["decisions"][str(dev["chosen"])])
