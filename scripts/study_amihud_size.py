"""Reproduce the fixed size attribution offline; never trade or change the old study."""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

from scripts.collect_amihud_size import (
    ASOF,
    HASHES,
    PIN,
    batches,
    check_pilot,
    equity_snapshot,
    history,
    inputs,
    prior,
    read_batch,
    snapshot,
)
from scripts.study_amihud_sources import ROOT, SOURCES, _write_new, limits, saved, usage


def reconcile(root: Path, hashes: dict, dates: list[str]) -> tuple[dict, dict, dict]:
    table, digests, direct = {}, {}, {}
    for i, codes in enumerate(batches(hashes)):
        for equity in (False, True):
            folder = (root / "shares" if equity else root) / f"batch_{i:02}"
            raw = read_batch(folder, codes, dates, equity)
            part = (equity_snapshot if equity else snapshot)(codes, dates, hashes, raw)
            if not i:
                check_pilot(part, equity)
            (table if equity else direct).update(part)
            digests[str(folder.relative_to(root))] = sha256(raw).hexdigest()
    return table, direct, digests


def coverage(table: dict, direct: dict, panels: dict) -> tuple[list[dict], dict]:
    labels = {d: set(item["labels"]) for panel in panels.values() for d, item in panel.items()}
    rows = []
    audit = {"all": Counter(), "eligible": Counter()}
    for c, series in table.items():
        for d, entry in series.items():
            use = c in labels[d]
            q = direct[c][d]
            if use and entry["status"] != "ok":
                raise ValueError(f"Missing eligible disclosure {c} {d}")
            if q["status"] == "unverified" or entry["status"] not in (
                "ok",
                "no_local_bar",
                "inactive",
            ):
                raise ValueError(f"Unverified row {c} {d}")
            row = {
                "code": c,
                "date": d,
                "eligible": use,
                **entry,
                "direct_status": q["status"],
                "direct_total": q.get("total"),
                "direct_float": q.get("float"),
            }
            comparable = q["status"] == "ok"
            flags = [entry["status"], "direct_" + q["status"]]
            if comparable:
                for k in ("shares", "listed"):
                    row["gap_" + k] = abs(float(q[k]) / entry[k] - 1)
                gap = max(row["gap_shares"], row["gap_listed"])
                for lower, name in [
                    (1e-7, "differ"),
                    (0.01, "over_1pct"),
                    (0.05, "over_5pct"),
                    (0.1, "over_10pct"),
                ]:
                    if gap > lower:
                        flags.append(name)
            audit["all"].update(flags)
            if use:
                audit["eligible"].update(flags)
            rows.append(row)
    return rows, audit


def run(root: Path, out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.amihud_size import study

    hashes, dates = inputs()
    table, direct, digests = reconcile(root, hashes, dates)
    panels = {stage: saved(stage)[1] for stage in SOURCES}
    rows, audit = coverage(table, direct, panels)
    if len(rows) != 7200 or audit["eligible"]["ok"] != 6345:
        raise ValueError("Coverage mismatch")
    daily = {c: history(c, h) for c, h in hashes.items()}
    results = {s: study(panel, daily, table, prior(s)) for s, panel in panels.items()}
    passed = all(
        results["train"]["summary"]["net_both"][k]["mean"] > 0
        and results["validation"]["summary"]["net_both"][k]["mean"] > 0
        and results["validation"]["summary"]["net_both"][k]["ci95"][0] > 0
        for k in ("ic", "lift")
    )
    out.mkdir(parents=True, exist_ok=False)
    with (out / "size.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)
    for name, report in results.items():
        _write_new(out / f"{name}.json", report)
    paths = [
        "scripts/collect_amihud_size.py",
        "scripts/study_amihud_size.py",
        "scripts/study_amihud_sources.py",
        "src/qtrade/data/research_amihud_size.py",
        "src/qtrade/data/research_swing_prefix.py",
        "src/qtrade/backtest/amihud_size.py",
        "src/qtrade/backtest/amihud_attribution.py",
        "src/qtrade/backtest/swing_study.py",
    ]
    record = {
        "plan": PIN,
        "asof": ASOF,
        "prior": HASHES,
        "sources": SOURCES,
        "raw_sha256": digests,
        "code_sha256": {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in paths},
        "coverage": audit,
        "strong_evidence": passed,
        "usage": usage(started),
    }
    _write_new(out / "audit.json", record)
    print(audit, passed, record["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
