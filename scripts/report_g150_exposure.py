"""Read-only Phase 23 review. Never creates or modifies trading accounts."""

from __future__ import annotations

import gc
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import replay_g150_exposure as run
from scripts.report_g150_common import BASELINE
from scripts.seal_g150_exposure import (
    OUT,
    PIN,
    SEALED,
    checked,
    fingerprint,
    prev,
    r,
    rule,
    save,
    usage,
)

DEST = OUT / "comparison"
RECEIPTS = {
    "2024/size": "62d0c7fc04bbbfdb081a1d7acdb72e5e4b8ca6bc8732588293bc75247f8885ff",
    "2024/dual": "9f315d62e805da927b0e2bfaf3485d4141eca2725a2afd79f710820664162624",
    "2025/size": "08b3437e6e06dca39c32fc259be816cd7d186594f0d256429933bf70cb378f6f",
    "2025/dual": "8f09aff9c9b8333f29f9ccfbf429dce83c0bbaaea9da473c28f8c44ebefcea23",
    "2026/size": "ff607af33fe27eb0fbf7851740e311de9586994d8d3573187847860b2f5664dd",
    "2026/dual": "bb916cd9deb334d959bf16f896d429e6c6ffc2206dd1424267de5fe0a65b51e7",
}


def trial(y: str, arm: str, plan: dict, sources: dict) -> tuple:
    folder = run.BOOKS / y / arm
    receipt = json.loads(checked(folder / "receipt.json", RECEIPTS[y + "/" + arm]).read_text())
    start, book, stats = [
        json.loads(checked(folder / (k + ".json"), receipt[k]).read_text())
        for k in ("start", "ledger", "summary")
    ]
    lock = start["lock"]
    if (
        start["year"] != y
        or start["arm"] != arm
        or lock["plan"] != PIN
        or lock["baseline"] != prev.AUDIT
        or lock["targets"] != run.TARGET
        or lock["engine"] != sources
        or lock["notices"] != run.evidence.NOTICES
        or book["schedule"] != plan
        or book["weights"] != run.equal_weights(plan)
        or book["caps"] != dict.fromkeys(book["weights"], "0.8")
        or stats["status"] != "reconciled"
        or stats["alerts"]
    ):
        raise ValueError("Unmatched account")
    checked(Path(run.__file__), lock["runner"])
    checked(Path(run.evidence.__file__), lock["evidence"])
    return book, stats


def holding_shares(pos: dict, flags: pd.DataFrame, names: list[str]) -> dict:
    # Count residual positions in the denominator even if absent from the new roster.
    value = pd.Series(pos, dtype=float)
    if value.sum() <= 0 or (value < 0).any():
        raise ValueError("Invalid exposure")
    v = value / value.sum()
    aligned = flags.reindex(v.index)
    active = aligned.dropna()
    met = v.loc[active.index]
    tiny = active.tiny.astype(bool)
    thin = active.thin.astype(bool)
    return dict(
        tiny=float(met[tiny].sum()),
        thin=float(met[thin].sum()),
        both=float(met[tiny & thin].sum()),
        held=len(pos),
        residual=float(v[~v.index.isin(names)].sum()),
        missing=float(v[~v.index.isin(active.index)].sum()),
    )


def inspect_positions(panel, book: dict, stats: dict, curve: pd.DataFrame, flags: dict) -> tuple:
    days = list(curve.index)
    j = panel.dates.index(days[0])
    index = {c: i for i, c in enumerate(panel.codes)}
    fees = Counter()
    prices = {}
    for e in book["journal"]:
        if e["kind"] == "fill":
            c = e["code"]
            fees[e["date"]] += float(e["fee"])
            if c not in prices:
                values = panel.bars[index[c], j : j + len(days)][:, [0, 3]]
                prices[c] = dict(zip(days, values, strict=True))
    legs, _ = r.funding.review.account_legs(book, stats, prices)
    weights, changes, holdings = [], [], []
    for i, d in enumerate(days):
        _, _, night, before = legs[2 * i]
        _, _, day, opening = legs[2 * i + 1]
        weights.extend([sum(night.values()) / before, sum(day.values()) / opening])
        changes.extend([(opening + fees[d]) / before - 1, curve.at[d, "nav"] / opening - 1])
    np.testing.assert_allclose(
        weights, curve[["overnight", "intraday"]].to_numpy().ravel(), rtol=0, atol=1e-9
    )
    for d, names in book["schedule"].items():
        if names:
            day, leg, pos, assets = legs[2 * (days.index(d) + 2) + 1]
            if leg != "day":
                raise ValueError("Not the second post-open portfolio")
            holdings.append(
                dict(
                    signal=d,
                    observed=day,
                    exposure=sum(pos.values()) / assets,
                    **holding_shares(pos, flags[d], names),
                )
            )
    return (np.array(weights), np.array(changes)), holdings


def evaluate(table: pd.DataFrame, held: pd.DataFrame) -> tuple:
    arms = {a: t.set_index("year") for a, t in table.groupby("model")}
    base = arms["equal"]
    exposure = held.groupby("model")[["tiny", "thin", "missing"]].mean()
    result = {}
    for a in rule.ARMS[1:]:
        cell = prev.decision(base, arms[a])
        checks = cell["checks"]
        checks["similar"] = bool(abs(base.exposure.mean() - arms[a].exposure.mean()) <= 0.03)
        for k in ["tiny", "thin"] if a == "dual" else ["tiny"]:
            # Conservative: allow even the entire unclassified remainder to be extreme.
            checks[k] = bool(
                exposure.loc[a, k] + exposure.loc[a, "missing"] < exposure.loc["equal", k]
            )
        cell["passed"] = all(checks.values())
        result[a] = cell
    choice = "equal"
    if result["size"]["passed"]:
        choice = "size"
    if result["dual"]["passed"] and (
        choice == "equal"
        or (
            arms["dual"].drawdown.max() < arms["size"].drawdown.max()
            and arms["dual"].sharpe.mean() > arms["size"].sharpe.mean()
        )
    ):
        choice = "dual"
    return result, choice


def report() -> None:
    r.old.limits()
    start = time.monotonic()
    if DEST.exists():
        raise FileExistsError(DEST)
    plans, old, audit, sources = run.inputs()
    flags = dict(list(pd.read_csv(SEALED / "flags.csv.gz").set_index("code").groupby("signal")))
    baseline = json.loads(checked(prev.DEST / "audit.json", BASELINE).read_text())
    ref = pd.read_csv(
        checked(prev.DEST / "daily.csv", baseline["files"]["daily.csv"]),
        float_precision="round_trip",
    )
    ref = ref[ref.model.eq("equal")].set_index("date")
    dates, stamps = r.study.frozen()
    inputs = {
        w.signal: dict(digest=stamps[w.signal]["sha"], exit=w.exit) for w in dates.itertuples()
    }
    link = r.funding.continued()
    rows, held, curves = [], [], []
    for y, arms in plans.items():
        panel = r.annual(y)[0]
        accounts = {"equal": prev.account(audit, old, y, "equal")}
        for a in rule.ARMS[1:]:
            accounts[a] = trial(y, a, arms[a], sources)
        last = max(
            e["date"] for b, _ in accounts.values() for e in b["journal"] if e["kind"] == "fill"
        )
        peers, _ = r.funding.references(
            panel, arms["equal"], inputs, link, last, panel_root=r.OUT / "scores"
        )
        segments, annual = {}, {}
        for a, (book, stats) in accounts.items():
            curve, row = r.funding.account(panel, y, book, stats, peers)
            if a == "equal":
                np.testing.assert_array_equal(curve.nav, ref.loc[curve.index, "nav"])
            segments[a], observations = inspect_positions(panel, book, stats, curve, flags)
            held.extend(dict(year=y, model=a, **v) for v in observations)
            annual[a] = dict(
                year=y, model=a, version="new", **row, worst_day=curve.drawdown.idxmin()
            )
            curves.append(curve.rename_axis("date").reset_index().assign(year=y, model=a))
        for a, v in prev.matched(segments).items():
            rows.append(annual[a] | v)
        del panel, peers, accounts
        gc.collect()
        print(y, usage(start), flush=True)
    frame = pd.DataFrame(rows)
    observed = pd.DataFrame(held)
    if len(observed) != 90 or observed.duplicated(["signal", "model"]).any():
        raise ValueError("Incomplete observations")
    relative, choice = evaluate(frame, observed)
    absolute = {a: r.funding.review.verdict(t) for a, t in frame.groupby("model")}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root = Path(tmp)
        for name, table in [
            ("annual", frame),
            ("daily", pd.concat(curves, ignore_index=True)),
            ("positions", observed),
        ]:
            table.to_csv(root / (name + ".csv"), index=False)
        digest = save(
            root / "audit.json",
            dict(
                plan=PIN,
                baseline=BASELINE,
                targets=run.TARGET,
                accounts=RECEIPTS,
                relative=relative,
                choice=choice,
                absolute=absolute,
                usage=usage(start),
                script=fingerprint(Path(__file__)),
                files={p.name: fingerprint(p) for p in root.glob("*.csv")},
            ),
        )
        root.rename(DEST)
    print(choice, digest)


if __name__ == "__main__":
    report()
