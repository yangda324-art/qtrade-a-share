"""Verify historical Phase 32 cash and fill ledgers without running any new strategy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import study_g150_blend as trial
from scripts.replay_g150_continuous import checked, fingerprint, save


def recompute(phase: str) -> tuple:
    folder = trial.OUT / phase
    lock = json.loads((folder / "lock.json").read_text())
    refs, schedule, pin = trial.source.references(phase == "validation")
    if pin != lock["reference"]:
        raise ValueError("Invalid control")
    accounts = {}
    hashes = {}
    for name, plan in lock["plans"].items():
        files = {k: folder / name / (k + ".json") for k in ("start", "ledger", "summary")}
        start, book, stats = [json.loads(x.read_text()) for x in files.values()]
        if (
            start != {"window": 2, "lock": fingerprint(folder / "lock.json")}
            or book["schedule"] != plan
            or plan.keys() != schedule.keys()
        ):
            raise ValueError("Invalid historical account")
        hashes[name] = {k: fingerprint(p) for k, p in files.items()}
        accounts[name] = (book, stats)
    result, frame = trial.analyze(refs, accounts)
    old = pd.read_csv(folder / "daily.csv", index_col="date", float_precision="round_trip")
    pd.testing.assert_frame_equal(old, frame)
    for name in accounts:
        base = frame["half_net_assets"]
        summed = base + frame[name + "_net_assets"]
        np.testing.assert_allclose(summed, frame[name + "_blend_net_assets"], rtol=0, atol=1e-7)
    return result, frame, hashes


def seal() -> None:
    folder = trial.OUT / "development"
    audit = json.loads((folder / "final_audit.json").read_text())
    checked(Path(__file__).with_name("resume_g150_blend.py"), audit["script"])
    for key, sha in audit["previous"].items():
        checked(folder / key, sha)
    result, _, files = recompute("development")
    incomplete = (folder / "receipt.json").read_text()
    if not incomplete.endswith('"positive_years": ') or not json.dumps(result).startswith(
        incomplete
    ):
        raise ValueError("Partial receipt not reproduced")
    name = trial.pick(result["screen"])
    result.update(
        lock=fingerprint(folder / "lock.json"),
        chosen=name,
        passed=result["pairs"][name]["decision"]["passed"],
        accounts=files,
        inputs={k: fingerprint(folder / (k + "_inputs.json")) for k in files},
        daily=fingerprint(folder / "daily.csv"),
        partial=fingerprint(folder / "receipt.json"),
        supplement=fingerprint(folder / "final_audit.json"),
        reporting_fix=fingerprint(Path(trial.__file__)),
    )
    print(name, result["screen"])
    print(save(folder / "receipt_verified.json", result))


RECEIPTS = {
    "development": "caeacdd2853d8ecb37dc0a9ef7a7a8669c371cdbf68803b5a35a389c77dbca41",
    "validation": "f0d1a3f0207911817544a3674ce0dda8fa8112e10fc80b2459d8f61c5033ab28",
}


def verify() -> tuple:
    frames, summary, annual = [], [], []
    rules = None
    for phase, digest in RECEIPTS.items():
        meta, lock = trial.read(phase, digest)
        result, frame, files = recompute(phase)
        if files != meta["accounts"] or any(result[k] != meta[k] for k in result):
            raise ValueError("Paired account results changed")
        if phase == "development":
            rules = lock["rules"]
            rules["scripts"][Path(trial.__file__).name] = meta["reporting_fix"]
            audit = json.loads((trial.OUT / phase / "final_audit.json").read_text())
            for k, pin in audit["previous"].items():
                checked(trial.OUT / phase / k, pin)
            checked(Path(__file__).with_name("resume_g150_blend.py"), audit["script"])
            selected = trial.pick(meta["screen"])
            dev_pass = meta["pairs"][selected]["decision"]["passed"]
        elif (
            rules != lock["rules"]
            or lock["development"] != RECEIPTS["development"]
            or list(files) != [selected]
            or meta["passed"] != (dev_pass and meta["pairs"][selected]["decision"]["passed"])
        ):
            raise ValueError("Holdout mismatch")
        for k, v in meta["totals"].items():
            summary.append(dict(phase=phase, model=k, **v))
            years = meta["years"][k]
            np.testing.assert_allclose(
                np.prod([1 + y["net"] for y in years.values()]), 1 + v["net"], rtol=0, atol=1e-10
            )
            annual.extend(dict(phase=phase, model=k, year=y, **row) for y, row in years.items())
        frames.append(frame)
    for script, sha in rules["scripts"].items():
        checked(Path(__file__).with_name(script), sha)
    return frames, summary, annual


def chart(frames: list, output: Path) -> None:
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
    ink = "#173541"
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": "#455c69",
            "ytick.color": "#455c69",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.3), height_ratios=[1.36, 1])
    fig.subplots_adjust(left=0.076, right=0.971, top=0.80, bottom=0.125, hspace=0.24, wspace=0.17)
    fig.text(0.04, 0.925, "G150 与低波动组合", size=22, weight="bold")
    fig.text(
        0.04,
        0.867,
        "每段独立起步，段内跨年连续。组合将 100 万元平分，两边独立运作，权重随净值变化。结果已扣交易成本。",
        size=12,
    )
    for j, f in enumerate(frames):
        top, bottom = axes[:, j]
        top.set_title(
            ("开发期    2020–2023", "历史复核    2024–2026.09.24")[j], size=14, loc="left", pad=11
        )
        x = np.arange(len(f))
        for key, label, color, ls, w in [
            ("g150", "原 G150", "#244b89", "-", 1.6),
            ("cash", "G150 + 现金", "#778690", "--", 1.3),
            ("lowvol", "单独低波动", "#c77020", "-", 1.4),
            ("lowvol_blend", "G150 + 低波动", "#00796d", "-", 2),
        ]:
            top.plot(x, f[key + "_wealth"] - 1, color=color, ls=ls, lw=w, label=label)
            dd = f[key + "_drawdown"].to_numpy()
            bottom.plot(x, dd, color=color, ls=ls, lw=w)
            if key in ("g150", "lowvol_blend"):
                idx = int(dd.argmin())
                bottom.scatter(idx, dd[idx], s=25, color=color, zorder=5)
        top.set_ylim(-0.35, 0.94)
        bottom.set_ylim(-0.325, 0.015)
        for ax in (top, bottom):
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", lw=0.75, color="#dde5ea")
            ax.set_axisbelow(True)
            ax.axhline(0, lw=0.9, color="#91a3ab")
            ax.set_xlim(0, len(f) - 1)
            ticks = np.linspace(0, len(f) - 1, 5, dtype=int)
            ax.set_xticks(ticks, [f.index[t][:7] for t in ticks])
            ax.tick_params(length=0, pad=6)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if not j:
            top.set_ylabel("累计净收益")
            bottom.set_ylabel("自高点回撤")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.983, 0.972),
        ncol=4,
        fontsize=11.5,
        columnspacing=1.6,
    )
    fig.text(
        0.04,
        0.035,
        "圆点表示原 G150 与组合各自的最大回撤。低波动单独账户本金 50 万元。复核期为以往观察过的历史，2026 年非全年。",
        size=11,
    )
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    import os
    import tempfile

    from scripts import prepare_early_inputs as early

    early.offline()
    frames, summary, annual = verify()
    with tempfile.TemporaryDirectory() as cache:
        os.environ["MPLCONFIGDIR"] = cache
        chart(frames, trial.OUT / "comparison.png")
    pd.DataFrame(summary).to_csv(trial.OUT / "summary.csv", mode="x", index=False)
    pd.DataFrame(annual).to_csv(trial.OUT / "annual.csv", mode="x", index=False)
    print(len(summary), len(annual))
