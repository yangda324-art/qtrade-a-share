"""Offline Phase 9. Separate model training, sealed scores, then paired evaluation."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest import neutral_target as assess
from qtrade.strategies import research_neutral_target as nt
from scripts import report_funding_review as prior
from scripts.study_ashare_vol import f, p, predictions, rh, t

NAME = "ashare_neutral_target_v1"
PLAN = f.raw.ROOT / "research" / NAME / "PLAN.md"
PIN = "7bc03270fd2909879a6d8cd1f35b06ae2999a182edaadb2f4b9062768956d0a4"
OUT = p.OUT.parent / NAME
MODELS = list(nt.PENALTIES)
fm = f.dev.fm


def training(out: Path, original: pd.DataFrame) -> tuple:
    fixed, clock, _, parts, _ = f.dev.load()
    if (
        not fixed.index.equals(original.columns)
        or len(parts) != 93
        or clock.signal.min() < "2022"
        or not (clock.exit < "2024").all()
        or not (clock.exit > clock.signal).all()
    ):
        raise ValueError("Invalid development inputs")
    gram = np.zeros((137, 137))
    rows = []
    for d, end, part in zip(clock.signal, clock.exit, parts, strict=True):
        z = nt.design(part.codes, part.control[:, -2:])
        g = nt.moments(fm.matrix(part.ranks), z, part.gross)
        gram += g / len(parts)
        rows.append(
            dict(
                signal=d,
                exit=end,
                n=len(part.codes),
                observed=np.isfinite(part.gross).sum(),
                variance=g[-1, -1],
            )
        )
    weights, errors = nt.fit(gram)
    table = pd.DataFrame(weights, index=fixed.index).T
    table.to_csv(out / "weights.csv", index_label="model", mode="x", float_format="%.17g")
    pd.DataFrame(rows).to_csv(out / "train_dates.csv", index=False, mode="x")
    fit = dict(
        plan=PIN,
        features=f.dev.roll.REFERENCE,
        first=min(clock.signal),
        last_exit=max(clock.exit),
        dates=len(clock),
        n=sum(len(b.codes) for b in parts),
        labels=sum(int(np.isfinite(b.gross).sum()) for b in parts),
        kkt=errors,
        active={k: int((abs(w) > 1e-12).sum()) for k, w in weights.items()},
        weights=f.raw.fingerprint(out / "weights.csv"),
    )
    rh.save(out / "fit.json", fit)
    return table, fit


def calendar() -> tuple:
    history = json.loads(f.checked(p.OUT / "study" / "audit.json", t.HISTORY).read_text())
    dates = predictions()[["signal", "entry", "exit", "cohort", "scheduled"]]
    if sorted(history["inputs"]) != dates.signal.tolist() or history["plan"] != p.PIN:
        raise ValueError("Unverified input dates")
    prior_audit = json.loads(f.checked(prior.OUT / "audit.json", prior.AUDIT).read_text())
    schedules = {}
    for year in p.YEARS:
        scheduled = set(dates.loc[dates.signal.str.startswith(year) & dates.scheduled, "signal"])
        schedules[year] = {}
        for key in MODELS:
            folder = prior.OUT / year / key
            digest = prior_audit["receipts"][f"{year}/{key}/receipt.json"]
            record = json.loads(f.checked(folder / "receipt.json", digest).read_text())
            start = json.loads(f.checked(folder / "start.json", record["start"]).read_text())
            plan = start["inputs"]["schedule"]
            if start["plan"] != prior.PIN or {d for d, v in plan.items() if v} != scheduled:
                raise ValueError("Mismatched Phase 8 schedule")
            schedules[year][key] = plan
    return dates, history["inputs"], schedules


def seal(
    out: Path, old: pd.DataFrame, new: pd.DataFrame, dates: pd.DataFrame, inputs: dict, plans: dict
) -> str:
    catalog = f.dev.roll.base.inputs()[2].factor.tolist()
    ix = [catalog.index(c) for c in old.columns]
    both = np.column_stack((old.to_numpy().T, new.to_numpy().T))
    stamps = {}
    folder = out / "predictions"
    folder.mkdir()
    for d in dates.signal:
        info = inputs[d]
        with np.load(
            f.checked(p.PANEL / (d + ".npz"), info["digest"]), allow_pickle=False
        ) as archive:
            codes = archive["codes"]
            ranks = archive["ranks"][:, ix]
            size = archive["size"]
        if len(codes) != info["count"] or not ranks.any(axis=1).all():
            raise ValueError("Changed scoring universe: " + d)
        scores = fm.matrix(ranks) @ both
        cells = nt.design(codes, size)[:, :15].argmax(axis=1)
        heads = [codes[nt.membership(codes, col)].tolist() for col in scores.T]
        for i, m in enumerate(MODELS):
            if d in plans[d[:4]][m] and plans[d[:4]][m][d] and heads[i] != plans[d[:4]][m][d]:
                raise ValueError("Original top 20 not reproduced: " + m + d)
        path = folder / (d + ".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream, codes=codes, scores=scores, cells=cells, size=size)
        stamps[d] = dict(source=info["digest"], file=f.raw.fingerprint(path), heads=heads)
    return rh.save(
        out / "lock.json",
        dict(
            plan=PIN,
            fit=f.raw.fingerprint(out / "fit.json"),
            columns=[v + "_" + m for v in ("old", "new") for m in MODELS],
            signals=stamps,
        ),
    )


def evaluate(out: Path, digest: str, dates: pd.DataFrame) -> tuple:
    locked = json.loads(f.checked(out / "lock.json", digest).read_text())
    rows = []
    for row in dates.itertuples(index=False):
        d = row.signal
        info = locked["signals"][d]
        path = f.checked(out / "predictions" / (d + ".npz"), info["file"])
        with np.load(path, allow_pickle=False) as frozen:
            codes, scores = frozen["codes"], frozen["scores"]
            z = nt.design(codes, frozen["size"])
            if not np.array_equal(z[:, :15].argmax(axis=1), frozen["cells"]):
                raise ValueError("Board or size group changed")
        heads = [nt.membership(codes, col) for col in scores.T]
        if [codes[h].tolist() for h in heads] != info["heads"]:
            raise ValueError("Membership drift")
        with np.load(
            f.checked(p.PANEL / (d + ".npz"), info["source"]), allow_pickle=False
        ) as labels:
            if not np.array_equal(codes, labels["codes"]):
                raise ValueError("Label mismatch")
            gross = labels["gross"]
        e, _ = nt.targets(z, gross)
        for i, m in enumerate(MODELS):
            overlap = len(set(heads[i]) & set(heads[i + len(MODELS)]))
            for v, k in (("old", i), ("new", i + len(MODELS))):
                if not len(heads[k]):
                    continue
                result = assess.measure(scores[:, k], heads[k], z, gross, e)
                rows.append(
                    dict(
                        **row._asdict(),
                        model=m,
                        version=v,
                        n=len(codes),
                        labels=int(np.isfinite(e).sum()),
                        overlap=overlap,
                        **result,
                    )
                )
    daily = pd.DataFrame(rows)
    tables = []
    findings = {}
    for m in MODELS:
        subset = daily[daily.model == m]
        if len(subset) != 2 * len(dates):
            findings[m] = dict(passed=False, reason="constant score")
            continue
        summary, findings[m] = assess.assess(subset)
        tables.append(summary.assign(model=m))
    daily.to_csv(out / "daily.csv", index=False, mode="x")
    pd.concat(tables, ignore_index=True).to_csv(out / "summary.csv", mode="x", index=False)
    return findings, allow_replay(findings)


def allow_replay(findings: dict) -> bool:
    return findings["ridge"]["passed"] is True


def study(out: Path) -> None:
    start = time.monotonic()
    f.checked(PLAN, PIN)
    old = f.protocol()[2].loc[MODELS]
    new, fit = training(out, old)
    print("Locked coefficients:", fit["active"], fit["last_exit"], f.stage.usage(start), flush=True)
    dates, inputs, plans = calendar()
    if fit["last_exit"] >= dates.signal.min():
        raise ValueError("Lookahead boundary")
    lock = seal(out, old, new, dates, inputs, plans)
    print("Sealed all scores and memberships", lock, f.stage.usage(start), flush=True)
    results, passed = evaluate(out, lock, dates)
    rh.save(
        out / "audit.json",
        dict(
            plan=PIN,
            lock=lock,
            results=results,
            primary="ridge",
            passed=passed,
            phase5=t.HISTORY,
            phase8=prior.AUDIT,
            usage=f.stage.usage(start),
            files={s.name: f.raw.fingerprint(s) for s in out.glob("*.csv")},
            sources={
                s.name: f.raw.fingerprint(s)
                for s in (Path(__file__), Path(nt.__file__), Path(assess.__file__))
            },
        ),
    )
    print("Ridge:", results["ridge"], f.stage.usage(start))


if __name__ == "__main__":
    prior.run.limits()
    if OUT.exists():
        raise FileExistsError(OUT)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        study(Path(tmp))
        Path(tmp).rename(OUT)
