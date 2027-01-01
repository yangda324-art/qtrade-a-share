"""Read sealed historical accounts, not the raw feed. Only create a fresh comparison."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_g150_continuous as study
from scripts.replay_g150_continuous import OUT, START, checked, compare, daily_path, metrics
from scripts.replay_g150_interaction import base, prev

DEV = "497554b39ff01567dc6009110e84498d44d4abcf08bc45c1ad4dc640e53060cf"
TEST = "650db8f8949bc96c2b262cb93ebf6417ffef7e5f092acec0e9b3f4922041de7b"
DEST = OUT / "comparison"


def accounts(phase: str, digest: str) -> dict:
    root = OUT / phase
    meta = json.loads(checked(root / "receipt.json", digest).read_text())
    lock = json.loads(checked(root / "lock.json", meta["lock"]).read_text())
    if (
        lock["plan"] != study.PIN
        or lock["runner"] != study.fingerprint(Path(study.__file__))
        or lock["development"] != (DEV if phase == "validation" else None)
    ):
        raise ValueError("Unexpected lock")
    result = {}
    for name, hashes in meta["accounts"].items():
        start, book, stats = [
            json.loads(checked(root / name / (k + ".json"), hashes[k]).read_text())
            for k in ("start", "ledger", "summary")
        ]
        if (
            start != dict(window=int(name), lock=meta["lock"])
            or book["schedule"] != lock["targets"]
            or book["weights"] != study.equal_weights(book["schedule"])
        ):
            raise ValueError("Wrong schedule")
        frame = daily_path(book)
        if metrics(frame) != meta["results"][name]:
            raise ValueError("Performance mismatch")
        result[name] = [(book, stats)]
    return result


def original() -> list:
    audit = json.loads(checked(base.BOOKS / "audit.json", prev.AUDIT).read_text())
    source = base.inputs()
    return [prev.account(audit, source, y, "equal") for y in ("2024", "2025", "2026")]


def summarize(books: list) -> tuple:
    # Annual reset ledgers can be linked by daily percentage changes only.
    path = pd.concat([daily_path(b) for b, _ in books])
    if not path.index.is_unique or not path.index.is_monotonic_increasing:
        raise ValueError("Repeated trading session")
    total = metrics(path)
    path["wealth"] = (path.net_return + 1).cumprod()
    path["drawdown"] = path.wealth / path.wealth.cummax().clip(lower=1) - 1
    path["session"] = 0
    for book, stats in books:
        schedule = list(book["schedule"])
        for d, end in zip(schedule[:-1], schedule[1:], strict=True):
            dates = path.loc[d:end].index[1:]
            if len(dates) != 20:
                raise ValueError("Broken twenty-session rotation")
            path.loc[dates, "session"] = np.arange(1, 21)
        marks = pd.DataFrame(book["marks"]).set_index("date")
        wealth = (path.net_return.loc[marks.index] + 1).cumprod()
        np.testing.assert_allclose(wealth * START, marks.net_assets, rtol=1e-10)
        np.testing.assert_allclose(
            marks.net_assets,
            marks.market_value
            + marks.cash
            + marks.receivables
            - marks.tax_reserve
            + marks.delisted_value,
            atol=1e-6,
        )
        np.testing.assert_allclose(wealth.iloc[-1], 1 + stats["return"], atol=1e-10)
    total.pop("annual")
    cycles = sum(s["cycles"] for _, s in books)
    total.update(
        rotations=int(path.session.eq(1).sum()),
        worst_day=path.drawdown.idxmin(),
        active=path.exposure[path.session > 0].mean(),
        first=path.exposure[path.session == 1].mean(),
        second=path.exposure[path.session == 2].mean(),
        later=path.exposure[path.session >= 3].mean(),
        fills=sum(s["fills"] for _, s in books),
        cycles=cycles,
        win_rate=sum(s["win_rate"] * s["cycles"] for _, s in books) / cycles,
        costs=sum(s["total_cost"] for _, s in books),
        turnover=sum(s["turnover"] for _, s in books),
        receivable=sum(s["unpaid"] for _, s in books),
    )
    yearly = []
    for year, frame in path.groupby(path.index.str[:4]):
        annual = metrics(frame)
        annual.pop("annual")
        annual.pop("cagr")
        yearly.append(dict(year=year, **annual, final_exposure=frame.exposure.iloc[-1]))
    return total, yearly, path


def report() -> None:
    study.r.old.limits()
    checked(study.PLAN, study.PIN)
    checked(study.PATCH, study.PATCH_SHA)
    dev = accounts("development", DEV)
    decision = study.select({n: metrics(daily_path(b[0][0])) for n, b in dev.items()})
    validation = accounts("validation", TEST)
    if list(map(int, validation)) != decision["validation"]:
        raise ValueError("Unapproved comparison")
    validation = {"reset": original(), **validation}
    totals, years, curves = [], [], []
    for phase, group in [("development", dev), ("validation", validation)]:
        dates = None
        for name, books in group.items():
            total, annual, path = summarize(books)
            if dates is not None and not dates.equals(path.index):
                raise ValueError("Sessions not paired")
            dates = path.index
            totals.append(dict(phase=phase, arm=name, **total))
            years.extend(dict(phase=phase, arm=name, **a) for a in annual)
            curves.append(path.reset_index().assign(phase=phase, arm=name))
    frame = pd.concat(curves, ignore_index=True)
    val = {arm: g.set_index("date") for arm, g in frame[frame.phase == "validation"].groupby("arm")}
    comparisons = {
        "continuity": compare(metrics(val["2"]), metrics(val["reset"])),
        "entry": compare(metrics(val[str(decision["validation"][1])]), metrics(val["2"])),
    }
    changed = val["2"].index[val["2"].net_return != val["reset"].net_return][0]
    if (
        changed
        != val["2"].index[val["2"].index.get_loc(max(validation["reset"][0][0]["schedule"])) + 1]
    ):
        raise ValueError("Unexpected difference before original first liquidation")
    if DEST.exists():
        raise FileExistsError("Comparison exists")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        out = Path(tmp)
        for filename, data in [
            ("summary", pd.DataFrame(totals)),
            ("years", pd.DataFrame(years)),
            ("daily", frame),
        ]:
            data.to_csv(out / (filename + ".csv"), index=False)
        chart(val, out / "curves.png")
        sha = study.save(
            out / "audit.json",
            dict(
                dev=DEV,
                test=TEST,
                baseline=prev.AUDIT,
                selection=decision,
                comparison=comparisons,
                first_difference=changed,
                files={p.name: study.fingerprint(p) for p in out.glob("*")},
            ),
        )
        out.rename(DEST)
    print(changed, comparisons, sha)


def chart(series: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter

    for name in ("STHeiti Light.ttc", "Supplemental/Arial Unicode.ttf"):
        font = Path("/System/Library/Fonts") / name
        if font.is_file():
            font_manager.fontManager.addfont(font)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
            break
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": "#193347",
            "axes.labelcolor": "#193347",
            "xtick.color": "#455e6d",
            "ytick.color": "#455e6d",
            "font.size": 11,
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.6), sharex=True, height_ratios=[2, 1, 1])
    fig.subplots_adjust(left=0.105, right=0.963, top=0.80, bottom=0.13, hspace=0.20)
    fig.text(0.055, 0.93, "G150  |  跨年持有与分批建仓", size=21, weight="bold")
    fig.text(
        0.055,
        0.882,
        "2024 年 1 月 2 日至 2026 年 9 月 24 日   /   扣费后累计收益、回撤及股票仓位",
        size=12,
    )
    idx = series["2"].index
    for arm, label, color, ls in [
        ("reset", "逐年清仓 · 2 天", "#646a7c", "--"),
        ("3", "连续持有 · 3 天（探索）", "#bd580b", "-"),
        ("2", "连续持有 · 2 天", "#007669", "-"),
    ]:
        s = series[arm]
        for ax, y in zip(
            axes,
            [s.wealth - 1, s.drawdown, s.exposure.rolling(20, min_periods=1).mean()],
            strict=True,
        ):
            ax.plot(
                np.arange(len(s)),
                y,
                label=f"{label}    {s.wealth.iloc[-1] - 1:+.2%}",
                color=color,
                ls=ls,
                lw=1.85 if arm == "2" else 1.45,
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.866),
        ncol=3,
        frameon=False,
    )
    for ax, label in zip(axes, ["累计收益", "回撤", "20 日平均仓位"], strict=True):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4e9")
        ax.axhline(0, color="#859dac", lw=0.7)
        ax.set_xlim(0, len(idx) - 1)
        ax.set_ylabel(label, fontsize=12)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.tick_params(length=0, pad=5)
        for year in ("2025", "2026"):
            ax.axvline(idx.searchsorted(year), lw=1, ls=":", color="#79939f")
    ticks = [
        idx.searchsorted(k) for k in ("2024", "2024-07", "2025", "2025-07", "2026", "2026-07")
    ] + [len(idx) - 1]
    axes[-1].set_xticks(ticks, [idx[k][:7] if k != ticks[-1] else idx[k] for k in ticks])
    fig.text(
        0.055,
        0.037,
        "原方案按各年日收益复利衔接。连续方案仅在末段清仓；虚线标出跨年边界。仓位曲线为向后 20 日均值，期初按已有天数。",
        size=10.5,
    )
    fig.savefig(out, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        report()
