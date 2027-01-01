"""Phase 22 paired read-only accounts, benchmark attribution and exposure sensitivity."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_g150_breadth as run
from scripts.attribute_g150_common import OUT, PIN, base, checked, fingerprint, prev, r, save, usage

AUDIT = "f7f63b0a35ccac03d8af701986da309c2d3d418ca6abd4f01f6703eea9d930a9"
BASELINE = "60c9ff8476e65d025a9d1b756f10f1613a704315148b04381beb34e14781e8d2"
DEST = OUT / "comparison"


def trial(y: str, plan: dict, weights: dict, proof: dict) -> tuple:
    folder = run.BOOKS / y
    receipt = json.loads(checked(folder / "receipt.json", proof["receipts"][y]).read_text())
    first, book, stats = [
        json.loads(checked(folder / (k + ".json"), receipt[k]).read_text())
        for k in ("start", "ledger", "summary")
    ]
    if (
        first["lock"] != proof["lock"]
        or first["year"] != y
        or first["arm"] != run.ARM
        or book["schedule"] != plan
        or book["weights"] != weights["weights"]
        or book["caps"] != {k: str(v) for k, v in weights["caps"].items()}
        or stats["status"] != "reconciled"
        or stats["alerts"]
        or stats["delisted_cycles"]
    ):
        raise ValueError("Account check failed")
    return book, stats


def budget_effect(basis: np.ndarray, ret: np.ndarray, trial_weight: np.ndarray) -> dict:
    """Use identical base stocks. Clip at original exposure; no levering or extra fills."""
    common = np.minimum(basis, trial_weight)
    scale = common.sum() / basis.sum()
    result = dict(average_common=common.mean(), constant_multiplier=scale)
    ratios = np.divide(common, basis, out=np.zeros_like(basis), where=basis > 0)
    for label, mult in (("original", 1.0), ("fixed", scale), ("varying", ratios)):
        legs = (1 + ret * mult).reshape(-1, 2)
        path = np.r_[1, np.cumprod(legs.prod(axis=1))]
        result[label + "_gross"] = path[-1] - 1
        result[label + "_dd"] = 1 - (path / np.maximum.accumulate(path)).min()
    return result


def report() -> None:
    r.old.limits()
    start = time.monotonic()
    if DEST.exists():
        raise FileExistsError(DEST)
    data, signals, _ = run.inputs()
    proof = json.loads(checked(run.BOOKS / "audit.json", AUDIT).read_text())
    lock = json.loads(checked(run.BOOKS / "lock.json", proof["lock"]).read_text())
    if lock["baseline"] != prev.AUDIT or lock["plan"] != PIN or lock["signals"] != run.TARGET:
        raise ValueError("Unsealed comparison")
    for p in (Path(run.__file__), run.PATCH):
        checked(p, lock["engine"][p.name])
    prior = json.loads(checked(base.BOOKS / "audit.json", prev.AUDIT).read_text())
    orig = json.loads(checked(prev.DEST / "audit.json", BASELINE).read_text())
    old = pd.read_csv(
        checked(prev.DEST / "daily.csv", orig["files"]["daily.csv"]), float_precision="round_trip"
    )
    dates, stamps = r.study.frozen()
    source = {
        w.signal: dict(digest=stamps[w.signal]["sha"], exit=w.exit) for w in dates.itertuples()
    }
    link = r.funding.continued()
    counts, rows, curves, sensitivity, windows = {}, [], [], [], []
    for y, plan in data["plans"].items():
        panel = r.annual(y)[0]
        pair = {
            "equal": prev.account(prior, data, y, "equal"),
            run.ARM: trial(y, plan, signals[y], proof),
        }
        last = max(e["date"] for b, _ in pair.values() for e in b["journal"] if e["kind"] == "fill")
        peers, counts[y] = r.funding.references(
            panel, plan, source, link, last, panel_root=r.OUT / "scores"
        )
        segments = {}
        for arm, (book, stats) in pair.items():
            curve, row = r.funding.account(panel, y, book, stats, peers)
            if arm == "equal":
                ref = old.loc[old.model.eq(arm) & old.year.eq(int(y))].set_index("date")
                np.testing.assert_array_equal(ref.index, curve.index)
                np.testing.assert_array_equal(ref.nav, curve.nav)
            with np.load(base.RISK / "windows.npz", allow_pickle=False) as z:
                w, ret, _ = prev.diagnostic(panel, book, stats, curve, z)
            segments[arm] = (w, ret)
            rows.append(
                dict(year=y, model=arm, version="new", **row, worst_day=curve.drawdown.idxmin())
            )
            curves.append(curve.rename_axis("date").reset_index().assign(year=y, model=arm))
            for d, end in zip(sorted(plan)[:-1], sorted(plan)[1:], strict=True):
                if signals[y]["caps"][d] == 0.6:
                    windows.append(
                        dict(
                            year=y,
                            model=arm,
                            signal=d,
                            end=end,
                            net=curve.nav[end] / curve.nav[d] - 1,
                            exposure=curve.exposure.loc[d:end].iloc[1:].mean(),
                        )
                    )
        sensitivity.append(dict(year=y, **budget_effect(*segments["equal"], segments[run.ARM][0])))
        del panel, peers, pair
        print(y, usage(start), flush=True)
    table = pd.DataFrame(rows)
    history = pd.concat(curves, ignore_index=True)
    decisions = {k: r.funding.review.verdict(v) for k, v in table.groupby("model")}
    relative = prev.decision(
        *(table.loc[table.model.eq(k)].set_index("year") for k in ("equal", run.ARM))
    )
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        for name, data in [
            ("annual", table),
            ("daily", history),
            ("signals", pd.DataFrame(windows)),
            ("exposure", pd.DataFrame(sensitivity)),
        ]:
            data.to_csv(root / (name + ".csv"), index=False)
        print(relative)
        print(
            save(
                root / "audit.json",
                dict(
                    baseline=BASELINE,
                    accounts=AUDIT,
                    relative=relative,
                    absolute=decisions,
                    counts=counts,
                    usage=usage(start),
                    files={p.name: fingerprint(p) for p in root.glob("*.csv")},
                ),
            )
        )
        root.rename(DEST)


if __name__ == "__main__":
    report()
