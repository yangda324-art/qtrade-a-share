"""Read the frozen Phase 24 accounts. Omitted cells never become zero returns."""

from __future__ import annotations

import gc
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_g150_interaction as run
from scripts.replay_g150_interaction import BOOKS, PIN, PREDICTION, ev, prev, r
from scripts.report_g150_common import BASELINE
from scripts.study_g150_interaction import OUT, checked, fingerprint, model, save, usage

FIRST = "14b7d083af58a97adcd4c82ba3853255cd62050979a019e8179867e7cdabb47e"
SECOND = "cedb9c8e6a33d346eea26081fc3b166f1fc4d0c3a42fa1173ff986fda99b0d2d"
DEST = OUT / "comparison"


def load_batch(name: str, digest: str, keys: set[str], sources: dict, plans: dict) -> dict:
    data = json.loads(checked(BOOKS / (name + ".json"), digest).read_text())
    lock = data["lock"]
    if (
        set(data["receipts"]) != keys
        or lock["engine"] != sources
        or lock["targets"] != ev.LOCK
        or lock["baseline"] != prev.AUDIT
        or lock["plan"] != PIN
        or lock["prediction"] != PREDICTION
        or (name == "second" and lock.get("notice") != run.NOTICE)
    ):
        raise ValueError("Unsealed replay")
    accounts = {}
    for key, h in data["receipts"].items():
        folder = BOOKS / key
        year, a = key.split("/")
        plan = plans[year][a]
        receipt = json.loads(checked(folder / "receipt.json", h).read_text())
        start, book, stats = [
            json.loads(checked(folder / (k + ".json"), receipt[k]).read_text())
            for k in ("start", "ledger", "summary")
        ]
        if (
            start["lock"] != lock
            or start["key"] != key
            or stats["status"] != "reconciled"
            or stats["alerts"]
            or book["schedule"] != plan
            or book["weights"] != run.equal_weights(plan)
            or book["caps"] != dict.fromkeys(book["weights"], "0.8")
        ):
            raise ValueError("Different ledger " + key)
        accounts[key] = (book, stats)
    return accounts


def verdict(results: pd.DataFrame, stable: bool) -> dict:
    comparison = {}
    for a, part in results.groupby("model"):
        full = part[part.year != "2026"]
        if len(full) != 2:
            raise ValueError("Incomplete full years")
        comparison[a] = dict(
            complete=(len(part) == 3),
            mean_net=full["return"].mean(),
            mean_style=full.independent.mean(),
            full_sharpe=full.sharpe.mean(),
            full_worst=full.drawdown.max(),
            full_usage=full.exposure.mean(),
        )
        if len(part) == 3:
            comparison[a].update(
                sharpe=part.sharpe.mean(), worst=part.drawdown.max(), usage=part.exposure.mean()
            )
    checks = {"stable": stable}
    for other in ("main", "G150"):
        c, o = comparison["cross"], comparison[other]
        if not (c["complete"] and o["complete"]):
            checks[other] = None
            continue
        returns = results.pivot(index="year", columns="model", values="return")
        checks[other] = dict(
            retention=bool(c["mean_net"] >= 0.90 * o["mean_net"]),
            drawdown=bool(c["worst"] <= o["worst"]),
            sharpe=bool(c["sharpe"] > o["sharpe"]),
            years=bool((returns.cross > returns[other]).sum() >= 2),
            exposure=bool(abs(c["usage"] - o["usage"]) <= 0.03),
        )
    passed = stable and all(
        checks[a] is not None and all(checks[a].values()) for a in ("main", "G150")
    )
    return dict(summary=comparison, checks=checks, replace=passed)


def report(second: str | None = SECOND) -> None:
    r.old.limits()
    start = time.monotonic()
    dest = DEST if second else OUT / "partial"
    if dest.exists():
        raise FileExistsError(dest)
    plans, original, receipt, sources = run.inputs()
    accounts = load_batch("first", FIRST, run.READY, sources, plans)
    if second:
        if second != SECOND:
            raise ValueError("Unknown batch")
        checked(run.PLAN.with_name("notice.csv"), run.NOTICE)
        accounts.update(load_batch("second", second, run.WAITING, sources, plans))
    pred = json.loads(checked(ev.PRED / "audit.json", PREDICTION).read_text())
    old = json.loads(checked(prev.DEST / "audit.json", BASELINE).read_text())
    ref = pd.read_csv(
        checked(prev.DEST / "daily.csv", old["files"]["daily.csv"]), float_precision="round_trip"
    )
    ref = ref[ref.model.eq("equal")].set_index("date")
    dates, stamps = r.study.frozen()
    inputs = {
        w.signal: dict(digest=stamps[w.signal]["sha"], exit=w.exit) for w in dates.itertuples()
    }
    link = r.funding.continued()
    rows, curves = [], []
    for year, arms in plans.items():
        group = {"G150": prev.account(receipt, original, year, "equal")}
        for a in model.ARMS[1:]:
            if year + "/" + a in accounts:
                group[a] = accounts[year + "/" + a]
        last = max(
            e["date"] for b, _ in group.values() for e in b["journal"] if e["kind"] == "fill"
        )
        panel = r.annual(year)[0]
        peers, _ = r.funding.references(
            panel, arms["G150"], inputs, link, last, panel_root=r.OUT / "scores"
        )
        for a, (book, stats) in group.items():
            curve, row = r.funding.account(panel, year, book, stats, peers)
            if a == "G150":
                np.testing.assert_array_equal(curve.nav, ref.loc[curve.index, "nav"])
            rows.append(dict(year=year, model=a, **row, worst_day=curve.drawdown.idxmin()))
            curves.append(curve.rename_axis("date").reset_index().assign(year=year, model=a))
        del panel, peers
        gc.collect()
        print(year, usage(start), flush=True)
    annual = pd.DataFrame(rows)
    decision = verdict(annual, pred["comparisons"]["main"]["stable"])
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        annual.to_csv(root / "annual.csv", index=False)
        pd.concat(curves, ignore_index=True).to_csv(root / "daily.csv", index=False)
        digest = save(
            root / "audit.json",
            dict(
                baseline=BASELINE,
                prediction=PREDICTION,
                first=FIRST,
                second=second,
                decision=decision,
                usage=usage(start),
                code=fingerprint(Path(__file__)),
                files={p.name: fingerprint(p) for p in root.glob("*.csv")},
            ),
        )
        root.rename(dest)
    print(digest)
