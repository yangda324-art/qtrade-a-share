"""Read-only Phase 21 attribution. Paired exposure diagnostics never generate orders."""

from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import diagnose_liquidity_trough as diag
from scripts import replay_g150_mpt as run
from scripts.study_g150_mpt import BOOKS, OUT, PIN, RISK, checked, fingerprint, r, risk, save, usage

AUDIT = "18cf4375c45dc91dffd529108a9a54a069773ca0c808b1a3b55462cdc5021a93"
DEST = OUT / "comparison"


def decision(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    if set(a.index) != {"2024", "2025", "2026"} or not b.index.equals(a.index) or len(a) != 3:
        raise ValueError("Incomplete comparison")
    values = {}
    for label, x in (("base", a), ("trial", b)):
        values[label] = dict(
            full=float(x.loc[["2024", "2025"], "return"].mean()),
            worst=float(x.drawdown.max()),
            sharpe=float(x.sharpe.mean()),
            exposure=float(x.exposure.mean()),
        )
    old, new = values["base"], values["trial"]
    checks = dict(
        drawdown=old["worst"] - new["worst"] >= 0.03,
        retention=old["full"] > 0 and new["full"] >= 0.9 * old["full"],
        sharpe=new["sharpe"] - old["sharpe"] >= 0.1,
        improved=int((b.drawdown < a.drawdown).sum()) >= 2,
        usage=new["exposure"] >= old["exposure"] - 0.03,
        volatility=int((b.annual_vol < a.annual_vol).sum()) >= 2,
    )
    return dict(metrics=values, checks=checks, passed=all(checks.values()))


def account(audit: dict, data: dict, y: str, arm: str) -> tuple:
    folder = BOOKS / y / arm
    pair = y + "/" + arm
    receipt = json.loads(checked(folder / "receipt.json", audit["receipts"][pair]).read_text())
    start, book, stats = [
        json.loads(checked(folder / (k + ".json"), receipt[k]).read_text())
        for k in ("start", "ledger", "summary")
    ]
    if (
        start["lock"] != audit["lock"]
        or start["arm"] != arm
        or start["year"] != y
        or book["schedule"] != data["plans"][y]
        or book["weights"] != data["weights"][y][arm]
        or stats["status"] != "reconciled"
        or stats["alerts"]
        or stats["delisted_cycles"]
    ):
        raise ValueError("Unreconciled or unsupported diagnostic: " + pair)
    return book, stats


def diagnostic(panel, book: dict, stats: dict, curve: pd.DataFrame, arrays) -> tuple:
    days = list(curve.index)
    k = panel.dates.index(days[0])
    codes = {e["code"] for e in book["journal"] if e["kind"] == "fill"}
    prices = {
        c: dict(
            zip(days, panel.bars[panel.codes.index(c), k : k + len(days)][:, [0, 3]], strict=True)
        )
        for c in codes
    }
    legs, _ = r.funding.review.account_legs(book, stats, prices)
    fees = Counter()
    for e in book["journal"]:
        if e["kind"] == "fill":
            fees[e["date"]] += float(e["fee"])
    weights, returns = [], []
    for i, d in enumerate(days):
        _, _, night, before = legs[2 * i]
        _, _, day, opening = legs[2 * i + 1]
        weights.extend([sum(night.values()) / before, sum(day.values()) / opening])
        returns.extend([(opening + fees[d]) / before - 1, curve.loc[d, "nav"] / opening - 1])
    np.testing.assert_allclose(
        weights, curve[["overnight", "intraday"]].to_numpy().ravel(), atol=1e-9
    )
    # After the second opening, use positions actually obtained and only prior history.
    holds = []
    for d, names in book["schedule"].items():
        if not names:
            continue
        pos = legs[(days.index(d) + 2) * 2 + 1][2]
        v = np.array([pos.get(c, 0.0) for c in names])
        common = arrays[d + "_returns"]
        common = common[np.isfinite(common).all(axis=1)]
        corr = np.corrcoef(common.T)
        pairs = np.outer(v, v)
        np.fill_diagonal(pairs, 0)
        if not pairs.sum() or not np.isfinite(corr).all():
            raise ValueError("Insufficient paired holdings")
        holds.append(
            dict(
                signal=d,
                correlation=float((pairs * corr).sum() / pairs.sum()),
                coverage=float(v.sum() / sum(pos.values())),
                held=len(pos),
            )
        )
    return np.array(weights), np.array(returns), holds


def matched(segments: dict) -> dict:
    # Scale down, never lever up. Before trading costs, with dividend reserves retained.
    common = np.minimum.reduce([w for w, _ in segments.values()])
    result = {}
    for arm, (w, ret) in segments.items():
        scaled = ret * np.divide(common, w, out=np.zeros_like(w), where=w > 0)
        wealth = np.r_[1.0, np.cumprod((1 + scaled).reshape(-1, 2).prod(axis=1))]
        result[arm] = dict(
            common_exposure=float(common.mean()),
            common_gross=float(wealth[-1] - 1),
            common_dd=float(1 - (wealth / np.maximum.accumulate(wealth)).min()),
        )
    return result


def report() -> None:
    r.old.limits()
    start = time.monotonic()
    if DEST.exists():
        raise FileExistsError(DEST)
    data = run.inputs()
    audit = json.loads(checked(BOOKS / "audit.json", AUDIT).read_text())
    lock = json.loads(checked(BOOKS / "lock.json", audit["lock"]).read_text())
    if lock["risk"] != run.ESTIMATES or lock["plan"] != PIN or len(audit["receipts"]) != 9:
        raise ValueError("Invalid launch")
    for f in (
        Path(run.__file__),
        run.PATCH,
        run.PLAN.parents[2] / "src/qtrade/backtest/g150_rebalance.py",
    ):
        checked(f, lock["sources"]["extra"][f.name])
    dates, stamps = r.study.frozen()
    inputs = {
        w.signal: dict(digest=stamps[w.signal]["sha"], exit=w.exit) for w in dates.itertuples()
    }
    prev = json.loads(checked(diag.prior.FINAL / "audit.json", diag.AUDIT).read_text())
    old = pd.read_csv(
        checked(diag.prior.FINAL / "annual.csv", prev["files"]["annual.csv"]), dtype={"year": str}
    )
    old = old.loc[old.model.eq("G150")].set_index("year")
    rows, curves, positions, counts = [], [], [], {}
    link = r.funding.continued()
    for y, plan in data["plans"].items():
        panel = r.annual(y)[0]
        books = {arm: account(audit, data, y, arm) for arm in risk.ARMS}
        last = max(
            e["date"] for b, _ in books.values() for e in b["journal"] if e["kind"] == "fill"
        )
        peers, counts[y] = r.funding.references(
            panel, plan, inputs, link, last, panel_root=r.OUT / "scores"
        )
        segments, group = {}, {}
        for arm, (book, stats) in books.items():
            curve, row = r.funding.account(panel, y, book, stats, peers)
            with np.load(RISK / "windows.npz", allow_pickle=False) as arrays:
                w, ret, hs = diagnostic(panel, book, stats, curve, arrays)
            segments[arm] = (w, ret)
            positions.extend(dict(year=y, model=arm, **h) for h in hs)
            group[arm] = dict(
                year=y,
                model=arm,
                version="new",
                **row,
                worst_day=curve.drawdown.idxmin(),
                period_return_over_dd=row["return"] / row["drawdown"],
                calmar=((1 + row["return"]) ** (252 / len(curve)) - 1) / row["drawdown"]
                if y != "2026"
                else None,
                corr=np.mean([h["correlation"] for h in hs]),
                trims=sum(bool(t.get("trim") and t["quantity"]) for t in book["attempts"]),
                vs_original=row["return"] - old.loc[y, "return"],
            )
            curves.append(curve.rename_axis("date").reset_index().assign(year=y, model=arm))
        for arm, values in matched(segments).items():
            rows.append(group[arm] | values)
        del panel, peers, books
        print(y, usage(start), flush=True)
    table = pd.DataFrame(rows)
    daily = pd.concat(curves, ignore_index=True)
    sections = {k: v.set_index("year") for k, v in table.groupby("model")}
    verdict = {k: decision(sections["equal"], sections[k]) for k in risk.ARMS[1:]}
    absolute = {k: r.funding.review.verdict(v) for k, v in table.groupby("model")}
    c, b = [verdict[k]["metrics"]["trial"] for k in ("minimum", "inverse")]
    extra = verdict["minimum"]["passed"] and c["worst"] < b["worst"] and c["sharpe"] > b["sharpe"]
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        for name, frame in (
            ("annual", table),
            ("daily", daily),
            ("positions", pd.DataFrame(positions)),
        ):
            frame.to_csv(root / (name + ".csv"), index=False)
        print(
            save(
                root / "audit.json",
                dict(
                    accounts=AUDIT,
                    benchmark=counts,
                    relative=verdict,
                    absolute=absolute,
                    incremental=extra,
                    usage=usage(start),
                    original=diag.AUDIT,
                    files={p.name: fingerprint(p) for p in root.glob("*.csv")},
                ),
            )
        )
        root.rename(DEST)


if __name__ == "__main__":
    report()
