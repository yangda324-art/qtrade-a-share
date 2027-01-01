"""Reconcile historical ledgers and measure paired changes without further fitting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import explore_fixed_validation as ex
from scripts import report_fixed_holdout as ref
from scripts.replay_rolling_models import MODELS, REPLAY, STUDY
from scripts.rolling_panel import OUT, PANEL, PIN, PLAN, YEARS, f, h, roll

REPORT = OUT / "report"
KEYS = [
    "status",
    "return",
    "drawdown",
    "sharpe",
    "sortino",
    "annual_vol",
    "turnover",
    "win_rate",
    "exposure",
    "cycles",
    "fills",
    "total_cost",
    "net",
    "unpaid",
    "dividends",
    "delisted_cycles",
]


def hac(values: np.ndarray, indices: np.ndarray) -> float:
    """Newey-West SE for the paired mean, preserving calendar gaps."""
    grid = np.zeros(int(indices.max() + 1))
    grid[indices] = values - values.mean()
    v = grid @ grid
    for lag in range(1, 5):
        v += 2 * (1 - lag / 5) * (grid[:-lag] @ grid[lag:])
    return float(np.sqrt(max(0.0, v)) / len(values))


def accounts(audit: dict) -> tuple:
    old, old_stats = ex.compare()
    curves, more = ref.results()
    curves["2024"] = old
    original = pd.concat([old_stats.assign(year="2024"), more.assign(status="reconciled")])
    original["arm"] = "original"
    rows, alerts = [], []
    for year in YEARS:
        root = REPLAY / year
        trail = json.loads((root / "audit.json").read_text())
        for file, stamp in trail["files"].items():
            f.checked(root / file, stamp)
        lock = json.loads((root / "lock.json").read_text())
        if lock["plan"] != PIN or lock["forecasts"] != audit["files"][year + ".csv"]:
            raise ValueError("Unmatched prediction archive")
        baseline = curves[year].add_prefix("original_")
        series = [baseline]
        for name, plan in lock["schedules"].items():
            arm, model = name.split("_")
            result = json.loads((root / (name + "_summary.json")).read_text())
            rows.append(dict(year=year, arm=arm, model=model, **{k: result.get(k) for k in KEYS}))
            if result["status"] == "invalid":
                alerts.append(dict(year=year, name=name, reason=result["invalid"]))
                continue
            ledger = json.loads((root / (name + "_ledger.json")).read_text())
            if ledger["schedule"] != plan:
                raise ValueError("Plan execution mismatch")
            line = ref.check_metrics(ledger["marks"], baseline.index.tolist(), result)
            if name == "fixed_equal" and not np.allclose(
                line.nav, baseline.original_equal_nav, rtol=0, atol=0.001
            ):
                raise ValueError("Equal model changed")
            series.append(line.add_prefix(name + "_"))
            for issue in result["alerts"]:
                alerts.append(dict(year=year, name=name, reason=result["status"], **issue))
        curves[year] = pd.concat(series, axis=1)
    keys = ["year", "arm", "model", *KEYS]
    return (
        pd.concat([pd.DataFrame(rows), original[keys]], ignore_index=True),
        curves,
        pd.DataFrame(alerts),
    )


def stability() -> tuple:
    fixed = set(pd.read_csv(roll.FIXED).factor)
    screens = []
    for p in sorted(STUDY.glob("*_screen.csv")):
        info = pd.read_csv(p)
        selected = roll.admitted(info)
        screens.append(selected.rename(p.stem[:6]))
    history = pd.concat(screens, axis=1).T
    if history.shape[0] != 11 or set(history.iloc[0].dropna().index) != fixed:
        raise ValueError("Unexpected anchor")
    counts = history.notna().sum().rename("appearances")
    freq = counts.to_frame().assign(fixed=counts.index.isin(fixed), signs=history.nunique())
    prior = None
    selections = []
    for q, row in history.iterrows():
        live = set(row.dropna().index)
        overlap = len(live & fixed)
        selections.append(
            dict(
                period=q,
                n=len(live),
                overlap=overlap,
                fixed_jaccard=overlap / len(live | fixed),
                adjacent_jaccard=len(live & prior) / len(live | prior) if prior else np.nan,
                entrants=len(live - prior) if prior else np.nan,
                dropped=len(prior - live) if prior else np.nan,
            )
        )
        prior = live
    w = pd.concat([pd.read_csv(p) for p in sorted(STUDY.glob("*_weights.csv"))])
    fits = []
    for (arm, model), block in w.groupby(["arm", "model"]):
        a = block.pivot(index="period", columns="factor", values="weight").fillna(0)
        z = a.div(np.linalg.norm(a, axis=1), axis=0)
        active = a.abs() > 1e-10
        for i, q in enumerate(a.index):
            selected = set(active.columns[active.iloc[i]])
            last = set(active.columns[active.iloc[i - 1]])
            fits.append(
                dict(
                    arm=arm,
                    model=model,
                    period=q,
                    active=len(selected),
                    cosine=z.iloc[i] @ z.iloc[i - 1] if i else np.nan,
                    active_jaccard=len(selected & last) / len(selected | last) if i else np.nan,
                )
            )
    return (
        pd.DataFrame(selections),
        freq.sort_values("appearances", ascending=False).rename_axis("factor").reset_index(),
        pd.DataFrame(fits),
    )


def compare(daily: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    decisions = []
    for model in MODELS:
        block = daily[daily.model == model]
        a, b = [
            block[block.arm == key].set_index("signal").sort_index() for key in ("fixed", "rolling")
        ]
        if not a.index.equals(b.index) or not a["exit"].equals(b["exit"]) or not a.n.equals(b.n):
            raise ValueError("Unpaired observations")
        delta = b[["ic", "partial_ic", "top20"]] - a[["ic", "partial_ic", "top20"]]
        se = hac(delta.ic.to_numpy(), a.tick.to_numpy())
        improved = int((delta.ic.groupby(a.year).mean() > 0).sum())
        sub = accounts[accounts.model == model]
        x, y = [sub[sub.arm == key].set_index("year").sort_index() for key in ("fixed", "rolling")]
        usable = (x.status == "reconciled") & (y.status == "reconciled")
        wins = (y["return"] > x["return"]) & (y.drawdown <= x.drawdown)
        prediction = bool(
            delta.ic.mean() >= 0.005
            and improved >= 2
            and delta.partial_ic.mean() >= 0
            and delta.top20.mean() >= 0
        )
        outcomes = int((wins & usable).sum())
        decisions.append(
            dict(
                model=model,
                ic_delta=delta.ic.mean(),
                hac_se=se,
                better_ic_years=improved,
                partial_delta=delta.partial_ic.mean(),
                top20_delta=delta.top20.mean(),
                predictive_pass=prediction,
                credible_pairs=int(usable.sum()),
                apparent_wins=int(wins.sum()),
                valid_wins=outcomes,
                passed=prediction and outcomes >= 2,
            )
        )
    return pd.DataFrame(decisions)


def original_scores(audit: dict) -> pd.DataFrame:
    """Score the archived weights, including five-session dates without a trade."""
    coef = f.protocol()[2]
    columns = roll.base.inputs()[2].factor
    ids = pd.Index(columns).get_indexer(coef.columns)
    if (ids < 0).any():
        raise ValueError("Changed inventory")
    rows = []
    for day, meta in audit["inputs"].items():
        with np.load(f.checked(PANEL / (day + ".npz"), meta["digest"]), allow_pickle=False) as a:
            codes, ranks, gross = a["codes"], a["ranks"][:, ids], a["gross"]
            control = f.dev.stats.controls(
                pd.DataFrame(a["size"], columns=["total", "float"]).assign(code=codes)
            )
        b = f.dev.Section(codes, ranks, control, gross)
        scores = f.dev.fm.matrix(ranks) @ coef.to_numpy().T
        for model, score in zip(coef.index, scores.T, strict=True):
            pick = np.lexsort((codes, -score))[:20]
            labels = gross[pick]
            d, _ = f.dev.score_model(b, score)
            rows.append(
                dict(
                    signal=day,
                    period=str(pd.Period(day, freq="Q")),
                    year=day[:4],
                    model=model,
                    arm="original",
                    observed=int(np.isfinite(labels).sum()),
                    top20=np.nanmean(labels) - d["benchmark"],
                    positive=d["ic"] > 0,
                    **d,
                )
            )
    return pd.DataFrame(rows)


def summarize() -> dict:
    f.checked(PLAN, PIN)
    audit = json.loads((STUDY / "audit.json").read_text())
    if audit["plan"] != PIN:
        raise ValueError("Protocol drift")
    for file, stamp in audit["files"].items():
        f.checked(STUDY / file, stamp)
    results, curves, issues = accounts(audit)
    screens, frequency, fit = stability()
    pieces = []
    for year in YEARS:
        df = pd.read_csv(STUDY / (year + ".csv"))
        cal = curves[year].index
        pos = cal.get_indexer(df.signal)
        if (
            (pos < 0).any()
            or not np.array_equal(cal[pos + 21], df.exit)
            or ((pos + YEARS[year]) % 5).any()
        ):
            raise ValueError("Misaligned horizon")
        df["tick"] = (pos + YEARS[year]) // 5
        df["year"] = year
        df["positive"] = df.ic > 0
        pieces.append(df)
    daily = pd.concat(pieces)
    decision = compare(daily, results)
    daily = pd.concat([daily, original_scores(audit)], ignore_index=True)
    signals = set()
    for year in YEARS:
        lock = json.loads((REPLAY / year / "lock.json").read_text())
        signals.update(day for day, picks in lock["schedules"]["fixed_equal"].items() if picks)
    nonoverlap = daily[daily.signal.isin(signals)]
    trading = (
        nonoverlap.groupby(["arm", "model"])[["ic", "partial_ic", "top20"]]
        .agg("mean")
        .reset_index()
    )
    if len(signals) != 30 or len(nonoverlap) != 420:
        raise ValueError("Unexpected funding calendar")
    summaries = []
    for group in ["year", "period", None]:
        keys = ["arm", "model"] + ([group] if group else [])
        table = daily.groupby(keys)
        avg = table[
            [
                "ic",
                "partial_ic",
                "positive",
                "top20",
                "top1",
                "top5",
                "spread",
                "g1",
                "g2",
                "g3",
                "g4",
                "g5",
            ]
        ].mean()
        avg["ic_std"] = table.ic.std()
        avg["days"] = table.ic.size()
        avg["missing_top"] = avg.days * 20 - table["observed"].sum()
        avg = avg.reset_index()
        avg["window"] = avg.pop(group) if group else "all"
        summaries.append(avg)
    return dict(
        forecasts=pd.concat(summaries),
        comparison=decision,
        accounts=results,
        issues=issues,
        selection=screens,
        frequency=frequency,
        stability=fit,
        trade_dates=trading,
        curves=pd.concat(curves.values()).sort_index().rename_axis("date").reset_index(),
    )


def plot(data: dict, field: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    colors = ["#687586", "#2265AC", "#BB4F1C"]
    labels = [
        "Original frozen 136",
        "Fixed 136 / quarterly refit",
        "Rolling selection / quarterly refit",
    ]
    fig, axes = plt.subplots(5, 3, figsize=(14, 10), sharey="col")
    curves = data["curves"].set_index("date")
    results = data["accounts"].set_index(["year", "arm", "model"])
    for j, year in enumerate(YEARS):
        frame = curves[curves.index.str.startswith(year)]
        ticks = [
            0,
            *[
                i
                for i, d in enumerate(frame.index)
                if d[5:7] in ("04", "07", "10") and frame.index[i - 1][5:7] != d[5:7]
            ],
            len(frame) - 1,
        ]
        for i, model in enumerate(MODELS):
            ax = axes[i, j]
            ax.axhline(0, color="#8D98A0", lw=0.6)
            for arm, color in zip(("original", "fixed", "rolling"), colors, strict=True):
                key = f"{arm}_{model}_{field}"
                if key not in frame:
                    continue
                flag = results.loc[(year, arm, model), "status"] != "reconciled"
                ax.plot(
                    frame[key].to_numpy(),
                    color=color,
                    lw=1.35 if arm != "original" else 1.1,
                    linestyle="--" if flag else "-",
                )
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.grid(axis="y", alpha=0.2)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, colors="#374859")
            ax.set_xticks(ticks, [frame.index[k][5:] for k in ticks] if i == 4 else [])
            ax.margins(x=0, y=0.09)
            if i == 0:
                ax.set_title(
                    year if year != "2026" else "2026 through Sep 24", fontweight="bold", pad=10
                )
            if j == 0:
                ax.set_ylabel(
                    ["Equal", "OLS", "Ridge", "Lasso", "Elastic Net"][i],
                    fontweight="bold",
                    labelpad=9,
                )
    title = "Net cumulative return" if field == "cumulative" else "Drawdown from peak"
    fig.suptitle(
        "Phase 5   |   " + title, fontsize=17, fontweight="bold", x=0.084, ha="left", y=0.99
    )
    fig.legend(
        [Line2D([], [], lw=2, color=c) for c in colors],
        labels,
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.078, 0.961),
        frameon=False,
    )
    fig.text(
        0.084,
        0.018,
        "Each year resets to CNY 3.5m. Dashed: unresolved price reference. No original Lasso. Scales vary by year. Historical replay only.",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.085, right=0.98, top=0.873, bottom=0.07, wspace=0.2, hspace=0.2)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main() -> None:
    sys.addaudithook(f.stage._no_network)
    data = summarize()
    REPORT.mkdir(exist_ok=False)
    for name, frame in data.items():
        frame.to_csv(REPORT / (name + ".csv"), index=False, mode="x")
    for field in ("cumulative", "drawdown"):
        plot(data, field, REPORT / (field + ".png"))
    h.save(
        REPORT / "manifest.json",
        dict(plan=PIN, files={p.name: f.raw.fingerprint(p) for p in REPORT.iterdir()}),
    )
    print(data["comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
