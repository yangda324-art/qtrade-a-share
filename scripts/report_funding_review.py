"""Phase 8 diagnostics. Read locked ledgers only; no calls to the order engine."""

from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest import elastic_market_benchmark as bm
from qtrade.backtest import funding_review as review
from scripts import replay_funding_review as run
from scripts import screen_elastic_market as linked
from scripts.replay_funding_review import COUNTS, OUT, PIN, baseline, bt, f, rh
from scripts.study_ashare_vol import p, t

AUDIT = "31cbff3b87de93ad07b6dd5a03873d20a584859b947f90b0f0b8c6c9f45b5679"
DEST = OUT / "analysis"


def paired(audit: dict, year: str, model: str) -> dict:
    before, stats, hashes = baseline(year, model)
    root = OUT / year / model
    stamp = audit["receipts"][f"{year}/{model}/receipt.json"]
    receipt = json.loads(f.checked(root / "receipt.json", stamp).read_text())

    def read(k: str) -> dict:
        return json.loads(f.checked(root / (k + ".json"), receipt[k]).read_text())

    lock = read("start")
    book, result = read("ledger"), read("summary")
    if (
        lock["plan"] != PIN
        or lock["year"] != year
        or lock["model"] != model
        or lock["inputs"]["old"] != hashes
        or result["status"] != "reconciled"
        or book["schedule"] != before["schedule"]
        or book["schedule"] != lock["inputs"]["schedule"]
        or book["caps"] != {k: "0.8" for k, v in book["schedule"].items() if v}
    ):
        raise ValueError("Unmatched ledger pair")
    return {"old": (before, stats), "new": (book, result)}


def continued() -> dict:
    """Use the existing, prefix-verified issuer link for benchmark marks only."""
    f.checked(f.raw.ARCHIVE, f.raw.PIN)
    codes, days, raw = linked.prices()
    i = codes.index("sz.300114")
    j = days.index("2025-02-17")
    if raw[i, j, 4] != raw[i, j - 1, 3]:
        raise ValueError("Discontinuous code transition")
    return {d: raw[i, k].copy() for k, d in enumerate(days) if d >= "2025-02-17"}


def segment(state: np.ndarray, ret: np.ndarray, cells: np.ndarray, lookup: dict) -> tuple:
    if not np.isfinite(ret).all() or np.any(ret <= -1):
        raise ValueError("Invalid peer return")
    den = np.bincount(cells, weights=state, minlength=15)
    num = np.bincount(cells, weights=state * ret, minlength=15)
    return (
        float(num.sum() / den.sum()),
        np.divide(num, den, out=np.zeros(15), where=den > 0),
        lookup,
    )


def references(
    panel: f.stage.Panel,
    plan: dict,
    inputs: dict,
    link: dict,
    last_fill: str,
    *,
    panel_root: Path = p.PANEL,
) -> tuple:
    """Do not use forward label availability to choose peers."""
    refs = {}
    counts = Counter()
    extra = max(0, panel.dates.index(last_fill) - panel.dates.index(max(plan)) - 1)
    counts["runoff_sessions"] = extra
    for d, names in plan.items():
        if not names:
            continue
        j = panel.dates.index(d)
        # The final peer basket also marks any unsold residual through actual exit.
        length = 22 + (extra if panel.dates[j + 20] == max(plan) else 0)
        dates = panel.dates[j : j + length]
        path = f.checked(panel_root / (d + ".npz"), inputs[d]["digest"])
        with np.load(path, allow_pickle=False) as archive:
            codes = archive["codes"].tolist()
        ids = np.searchsorted(panel.codes, codes)
        if inputs[d]["exit"] != dates[21] or not np.array_equal(np.array(panel.codes)[ids], codes):
            raise ValueError("Mismatched peer universe")
        bars = panel.bars[ids, j : j + length]
        if "sz.300114" in codes and d < "2025-02-17" <= dates[-1]:
            k = codes.index("sz.300114")
            for i, date in enumerate(dates):
                if date in link:
                    bars[k, i] = link[date]
                    counts["linked"] += 1
        cells = bm.groups(codes, d, panel.equity, bars[:, 0, 3])
        lookup = dict(zip(codes, cells, strict=True))
        state = np.ones(len(codes))
        endings = {
            k: panel.endings[c]
            for k, c in enumerate(codes)
            if panel.endings.get(c, "9999") <= dates[-1]
        }
        frozen = set()
        counts["roster"] += len(codes)
        for i in range(1, length):
            date = dates[i]
            for k, end in endings.items():
                if date >= end:
                    if i == 1 or (date == end and bars[k, i - 1, 7] != 1):
                        raise ValueError("Cannot establish last traded close")
                    prior = bars[k, i - 1, 3]
                    price = prior * (0.8 if k not in frozen else 1.0)
                    bars[k, i, [0, 3, 4, 7]] = [price, price, prior, 0.0]
                    frozen.add(k)
            opened = bars[:, i, 0]
            counts["halted"] += int((bars[:, i, 7] == 0).sum())
            if (
                not np.isin(bars[:, i, 7], [0, 1]).all()
                or not np.isfinite(opened).all()
                or (opened <= 0).any()
            ):
                raise ValueError("Missing benchmark price on " + date)
            if i > 1:
                cap, cash, reset = bm.relatives(
                    bars[:, i - 1, 3],
                    opened,
                    bars[:, i, 4],
                    panel.multiplier[ids, j + i],
                    panel.cash[ids, j + i],
                )
                counts["reference_proxy"] += int(reset.sum())
                counts["flagged_itemized"] += int((panel.anomalies[ids, j + i] & ~reset).sum())
                if frozen:
                    # Frozen delisting marks never re-enter the equity allocation.
                    for k in frozen:
                        cap[k] = 0.8 if date == endings[k] else 1.0
                        cash[k] = 0.0
                refs[date, "night"] = segment(state, cap + cash - 1, cells, lookup)
                state *= cap
            if i < length - 1:
                multiple = bars[:, i, 3] / opened
                refs[date, "day"] = segment(state, multiple - 1, cells, lookup)
                state *= multiple
        counts["delisted"] += len(frozen)
    if len(refs) != (len(plan) - 1) * 40 + 2 * extra:
        raise ValueError("Overlapping benchmark windows")
    return refs, dict(counts)


def account(panel: f.stage.Panel, year: str, book: dict, stats: dict, peers: dict) -> tuple:
    days = [d for d in panel.dates if d.startswith(year)]
    if len(days) != COUNTS[year]:
        raise ValueError("Partial account")
    table = run.metrics.check_metrics(book["marks"], days, stats)
    idx = panel.dates.index(days[0])
    names = {e["code"] for e in book["journal"] if e["kind"] == "fill"}
    prices = {
        c: dict(
            zip(
                days,
                panel.bars[panel.codes.index(c), idx : idx + len(days)][:, [0, 3]],
                strict=True,
            )
        )
        for c in names
    }
    legs, payoff = review.account_legs(book, stats, prices)
    exit_day = days[days.index(max(book["schedule"])) + 1]
    ref, missing = review.benchmarks(legs, peers, exit_day)
    table["exposure"] = [r["market_value"] / r["net_assets"] for r in book["marks"]]
    np.testing.assert_allclose(
        np.r_[0, table.exposure.to_numpy()[:-1]], ref.overnight, rtol=0, atol=1e-10
    )
    table = table.join(ref)
    if table.isna().any().any():
        raise ValueError("Benchmark mismatch")
    fields = [
        "return",
        "drawdown",
        "sharpe",
        "annual_vol",
        "sortino",
        "exposure",
        "peak",
        "cycles",
        "fills",
        "total_cost",
        "turnover",
        "net",
        "win_rate",
        "reserve",
        "unpaid",
        "delisted_cycles",
    ]
    result = {k: stats[k] for k in fields}
    result.update(review.utilization(table.exposure, book["schedule"]))
    for key in ("market", "matched", "style"):
        result[key] = bm.performance(table[key].to_numpy())["total"]
    result.update(
        payoff=payoff,
        unmatched=missing,
        excess=result["return"] - result["matched"],
        independent=result["return"] - result["style"],
        style_contribution=result["style"] - result["matched"],
        topups=stats["audit"]["topups"],
    )
    return table, result


def year_results(panel: f.stage.Panel, year: str, audit: dict, inputs: dict, link: dict) -> tuple:
    plans = run.rosters(year)
    pairs = {m: paired(audit, year, m) for m in bt.MODELS}
    last_fill = max(
        e["date"]
        for pair in pairs.values()
        for book, _ in pair.values()
        for e in book["journal"]
        if e["kind"] == "fill"
    )
    peers, counts = references(panel, plans["ols"], inputs, link, last_fill)
    tables = []
    rows = []
    for model in bt.MODELS:
        for version, (log, stats) in pairs[model].items():
            if log["schedule"] != plans[model] or sorted(plans[model]) != sorted(plans["ols"]):
                raise ValueError("Schedule mismatch")
            curve, row = account(panel, year, log, stats, peers)
            tag = dict(year=year, model=model, version=version)
            tables.append(curve.assign(**tag))
            rows.append(tag | row)
    return tables, rows, counts


def study(dest: Path) -> None:
    start = time.monotonic()
    audit = json.loads(f.checked(OUT / "audit.json", AUDIT).read_text())
    lock = json.loads(f.checked(OUT / "lock.json", audit["lock"]).read_text())
    f.checked(Path(run.__file__), lock["sources"]["replay_funding_review.py"])
    if lock["plan"] != PIN or audit["plan"] != PIN or len(audit["receipts"]) != 9:
        raise ValueError("Unsealed launch")
    inputs = json.loads(f.checked(p.OUT / "study" / "audit.json", t.HISTORY).read_text())["inputs"]
    link = continued()
    tabs, rows, counts = [], [], {}
    panel = p.h.sources()[0]
    for y in COUNTS:
        if y == "2026":
            del panel
            panel = p.y.inputs()[0]
        tables, results, counts[y] = year_results(panel, y, audit, inputs, link)
        tabs.extend(tables)
        rows.extend(results)
        print(y, counts[y], f.stage.usage(start), flush=True)
    df = pd.DataFrame(rows)
    decisions = {m: review.verdict(df[(df.model == m) & (df.version == "new")]) for m in bt.MODELS}
    df.to_csv(dest / "comparison.csv", index=False, mode="x")
    pd.concat(tabs).to_csv(dest / "daily.csv", index_label="date", mode="x")
    rh.save(
        dest / "audit.json",
        dict(
            plan=PIN,
            replay=AUDIT,
            decisions=decisions,
            counts=counts,
            files={file.name: f.raw.fingerprint(file) for file in dest.glob("*.csv")},
            sources={
                file.name: f.raw.fingerprint(file)
                for file in (Path(__file__), Path(review.__file__), Path(bm.__file__))
            },
            usage=f.stage.usage(start),
        ),
    )
    print({m: v["decision"] for m, v in decisions.items()})


if __name__ == "__main__":
    run.limits()
    if DEST.exists():
        raise FileExistsError(DEST)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        study(Path(tmp))
        Path(tmp).rename(DEST)
