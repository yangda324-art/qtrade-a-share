"""Phase 18. Keep the Phase 17 failure and seal extended rosters before relabeling."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.data import research_differential_rights as rights
from scripts import study_single_transfer as old
from scripts.study_single_transfer import checked, fingerprint, membership, metrics, p, save

NAME = "ashare_verified_transfer_v1"
PLAN = old.PLAN.parent.parent / NAME / "PLAN.md"
PIN = "99aff04ec079224c6c25bbff4a764cfbc3e5e284c03156f214777d651ddb92d0"
EVIDENCE = "e813c36c425a8ecb8a17f2c07c218c2774bfb7b0f017f44f4e98bce5fdbf5099"
PREVIOUS = "a35edf505c9a12d315ed209a29d0b7d1802767288fa02a949801c954983acaef"
COVER = "a6216bbd217c88f57dd68eb1bd9b2cca55a3648b31063eb0ecb429480f003b8b"
OUT = old.OUT.parent / NAME
FACTORS = ["G150", "ILLIQ_20D"]


def protocol() -> list[dict]:
    checked(PLAN, PIN)
    checked(old.PLAN, "e10b9de5cdecc88f105c2416d7b641ae1df7104a4add8b9ce6a3ace8389163e0")
    checked(
        Path(metrics.__file__), "8e210d54c8a31009a0e20ae777b1743ba1d6c5fbd7258c2d7104f3998eaea1a4"
    )
    checked(Path(old.__file__), "45669ee434c56ecd046b9497a8c7c1a8052e54ad2c99db5b6c5cdd6ed16e2aa8")
    audit = json.loads(checked(old.OUT / "prediction/audit.json", PREVIOUS).read_text())
    report = json.loads(checked(old.OUT / "coverage/receipt.json", COVER).read_text())
    checked(old.OUT / "sealed/lock.json", audit["lock"])
    missing = pd.read_csv(checked(old.OUT / "coverage/missing.csv", report["missing"]))
    target = missing.loc[
        missing.failed & missing.factor.isin(FACTORS) & missing.reason.eq("action")
    ]
    with checked(PLAN.with_name("notices.csv"), EVIDENCE).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if (
        len(rows) != 17
        or set(target.code) != {r["code"] for r in rows}
        or report["study"] != PREVIOUS
        or any(audit["results"][k]["passed"] for k in FACTORS)
    ):
        raise ValueError("Wrong repair boundary")
    return rows


def panel_view() -> tuple:
    notices = protocol()
    panel, events, _, _ = p.h.sources()
    fixed, proof = rights.verified(panel, events, notices)
    return fixed, proof


def rank_inputs(panel, ids: np.ndarray, j: int) -> np.ndarray:
    # Same last-bar typical value and 20 rights-linked returns as build_development_ranks.
    bars = panel.bars[ids, j - 20 : j + 1]
    last = bars[:, -1]
    g = (last[:, 1] + last[:, 2] + last[:, 3]) / 3 * last[:, 5]
    change = (
        bars[:, 1:, 3] * panel.multiplier[ids, j - 19 : j + 1] + panel.cash[ids, j - 19 : j + 1]
    ) / bars[:, :-1, 3] - 1
    illiq = (np.abs(change) / bars[:, 1:, 6]).T.copy().mean(axis=0) * 1e8
    return np.column_stack([g, illiq])


def ranks(values: np.ndarray) -> np.ndarray:
    if not np.isfinite(values).all():
        raise ValueError("Missing value in new forecast")
    return (2 * pd.DataFrame(values).rank()).to_numpy(np.uint16)


def restored(
    panel, day: str, codes: np.ndarray, previous: np.ndarray, weights: np.ndarray
) -> tuple:
    j = panel.dates.index(day)
    frame, _ = p.f.stage.features(panel, j)
    ids = np.searchsorted(panel.codes, frame.code)
    b = panel.bars[ids, j - 239 : j + 1]
    avg = b[:, :, 6] / b[:, :, 5]
    valid = ~((avg < b[:, :, 2] - 0.011) | (avg > b[:, :, 1] + 0.011)).any(axis=1)
    ids = ids[valid]
    new = np.array(panel.codes)[ids]
    size = frame.loc[valid, ["total", "float"]].to_numpy()
    pos = np.searchsorted(new, codes)
    if not np.array_equal(new[pos], codes):
        raise ValueError("Dropped previous members")
    raw = rank_inputs(panel, ids, j)
    np.testing.assert_array_equal(ranks(raw[pos]), previous)
    score = old.score_day(size, ranks(raw), weights)[:, 2:]
    return new, score


def seal(out: Path, start: float) -> None:
    dates, sources, cols, weights = old.inputs()
    _, archive = old.locked()
    panel, proof = panel_view()
    pd.DataFrame(proof).to_csv(out / "verified.csv", mode="x", index=False)
    stamps = {}
    changes = []
    active = {x["code"] for x in proof}
    for w in dates.itertuples(index=False):
        d = w.signal
        orig = archive[d]
        with np.load(
            checked(old.OUT / "sealed" / (d + ".npz"), orig["sha"]), allow_pickle=False
        ) as f:
            codes, score = f["codes"], f["scores"][:, 2:]
        oldcodes = codes
        if d < "2026":
            with np.load(
                checked(p.PANEL / (d + ".npz"), sources[d]["digest"]), allow_pickle=False
            ) as z:
                ranks0 = z["ranks"][:, cols]
                np.testing.assert_allclose(
                    old.score_day(z["size"], ranks0, weights)[:, 2:], score, atol=1e-12, rtol=0
                )
            codes, score = restored(panel, d, codes, ranks0, weights)
        added = set(codes) - set(oldcodes)
        if not added <= active or any(
            not any(
                r["code"] == c
                and r["ex"] <= d
                and panel.dates.index(d) - panel.dates.index(r["ex"]) < 240
                for r in proof
            )
            for c in added
        ):
            raise ValueError("Unexplained eligibility change " + d)
        heads = {
            k: codes[membership(codes, x)].tolist() for k, x in zip(FACTORS, score.T, strict=True)
        }
        for k in FACTORS:
            if len(heads[k]) != 20:
                raise ValueError("No portfolio")
            changes.append(
                dict(
                    signal=d,
                    scheduled=w.scheduled,
                    factor=k,
                    n=len(codes),
                    additions=len(added),
                    new_top20=len(set(heads[k]) - set(orig["heads"][k])),
                )
            )
        path = out / (d + ".npz")
        with path.open("xb") as f:
            np.savez(f, codes=codes, scores=score)
        stamps[d] = dict(sha=fingerprint(path), heads=heads, source=orig["source"])
        old.prior.guard(start)
    pd.DataFrame(changes).to_csv(out / "changes.csv", mode="x", index=False)
    save(
        out / "lock.json",
        dict(
            plan=PIN,
            prior=PREVIOUS,
            evidence=EVIDENCE,
            signals=stamps,
            checked=fingerprint(out / "verified.csv"),
            changes=fingerprint(out / "changes.csv"),
            coef=weights[2:].tolist(),
            usage=old.prior.guard(start),
            rights=fingerprint(Path(rights.__file__)),
            script=fingerprint(Path(__file__)),
        ),
    )


def frozen() -> tuple:
    protocol()
    root = OUT / "scores"
    lock = json.loads((root / "lock.json").read_text())
    if (
        lock["plan"] != PIN
        or lock["rights"] != fingerprint(Path(rights.__file__))
        or lock["script"] != fingerprint(Path(__file__))
        or lock["evidence"] != EVIDENCE
    ):
        raise ValueError("Changed code or evidence")
    checked(root / "verified.csv", lock["checked"])
    checked(root / "changes.csv", lock["changes"])
    dates, _ = old.locked()
    if sorted(lock["signals"]) != dates.signal.tolist():
        raise ValueError("Incomplete signal grid")
    return dates, lock["signals"]


def evaluate(out: Path, start: float) -> None:
    dates, stamps = frozen()
    panel, _ = panel_view()
    rows = []
    for w in dates.itertuples(index=False):
        d = w.signal
        stamp = stamps[d]
        with np.load(checked(OUT / "scores" / (d + ".npz"), stamp["sha"]), allow_pickle=False) as f:
            codes, score = f["codes"], f["scores"]
        with np.load(checked(p.PANEL / (d + ".npz"), stamp["source"]), allow_pickle=False) as f:
            archived, old_y = f["codes"], f["gross"]
        pos = np.searchsorted(codes, archived)
        np.testing.assert_array_equal(codes[pos], archived)
        if d < "2026":
            j = panel.dates.index(d)
            if (panel.dates[j + 1], panel.dates[j + 21]) != (w.entry, w.exit):
                raise ValueError("Wrong horizon")
            y = p.outcomes(panel, j, np.searchsorted(panel.codes, codes))
        else:
            np.testing.assert_array_equal(codes, archived)
            y = old_y
        known = np.isfinite(old_y)
        np.testing.assert_allclose(y[pos][known], old_y[known], rtol=0, atol=1e-12)
        for k, x in zip(FACTORS, score.T, strict=True):
            head = membership(codes, x)
            if codes[head].tolist() != stamp["heads"][k]:
                raise ValueError("Changed selection")
            rows.append(
                dict(
                    **w._asdict(),
                    factor=k,
                    recovered=int(np.isfinite(y[pos][~known]).sum()),
                    **metrics.measure(x, head, y),
                )
            )
        old.prior.guard(start)
    daily = pd.DataFrame(rows)
    daily.to_csv(out / "daily.csv", mode="x", index=False)
    results = {}
    tables = []
    for k in FACTORS:
        summary, results[k] = metrics.summarize(daily[daily.factor == k])
        print(k, results[k], flush=True)
        tables.append(summary.assign(factor=k))
    pd.concat(tables, ignore_index=True).to_csv(out / "summary.csv", mode="x", index=False)
    save(
        out / "audit.json",
        dict(
            plan=PIN,
            lock=fingerprint(OUT / "scores" / "lock.json"),
            results=results,
            files={path.name: fingerprint(path) for path in out.glob("*.csv")},
            usage=old.prior.guard(start),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"scores": seal, "prediction": evaluate}
    parser.add_argument("stage", choices=stages)
    stage = parser.parse_args().stage
    old.prior.inputs.offline()
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    dest = OUT / stage
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        out = Path(folder) / stage
        out.mkdir()
        stages[stage](out, start)
        out.rename(dest)
    print(stage, old.prior.guard(start))


if __name__ == "__main__":
    main()
