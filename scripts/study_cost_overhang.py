"""Frozen A-share cost-basis experiment: existing share archives only."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.study_batch_swing import (
    ROOT,
    _write_new,
    accounts,
    archive,
    checked,
    fingerprint,
    limits,
    load_panel,
    usage,
)

PLAN = "bfb58fdbc1ec40b14a5e2c8b695d4e157535757aec42eb1db5e5d0bf3181528b"
PREVIOUS = "9186ce1e921538760efae9c0ef0f78e19af20218226c65ee07c1b07c7f6741f6"
FORMATION = "5a7eafab6377ef175d714f7d910afb8051d5b8444b701fa09ae084a02c133c5e"
BASE = ROOT / "data/research/ashare_price_delay_v1"


def shares() -> tuple[dict, dict]:
    from qtrade.data.research_size_review import LAST_SIGNAL, OLD_END
    from scripts.collect_size_transfer import (
        OUT,
        PILOT,
        batches,
        equity_rows,
        get,
        requirements,
        scope,
    )
    from scripts.study_size_transfer import originals

    _, equity, _ = originals()
    codes, _, _, _ = scope()
    needs = requirements()
    extra = equity_rows(get(OUT / "equity", "pilot"), PILOT)
    for key, batch in batches([c for c in needs if needs[c] and c not in PILOT], 3):
        extra.update(equity_rows(get(OUT / "equity", key), batch))
    records = equity["dev"] | equity["review"] | extra
    cutoffs = {c: LAST_SIGNAL if c in equity["review"] else OLD_END for c in equity["dev"]}
    cutoffs.update({c: LAST_SIGNAL for c in codes})
    if len(cutoffs) != 200 or len(records) != 198:
        raise ValueError("Historical share archive changed")
    return records, cutoffs


def gated_accounts(out: Path, stats: dict, schedules: dict, universe: dict, inputs: tuple) -> dict:
    if not stats["passed"]:
        return dict(replayed=False, keep=False, reason="prediction_gate")
    import numpy as np

    from qtrade.backtest.low_vol_robustness import matched_path
    from qtrade.backtest.swing_study import verify
    from scripts.study_low_vol_robustness import ledger_at

    _, tape, events, endings, calendar = inputs
    actions = verify(events, calendar)
    plans = {y: {"cgo": schedules[y]} for y in ("2023", "2024")}
    results = accounts(out, plans, tape, events, endings, calendar)
    for year in plans:
        a = results[year]["cgo"]
        a["passed"] = False
        if "invalid" in a:
            continue
        ledger = ledger_at(out, year + "_cgo", a, schedules[year])
        path = matched_path(ledger, universe, tape, actions, endings)
        net = float(np.prod([1 + p["strategy"] for p in path]) - 1)
        if [p["date"] for p in path] != [d for d in calendar if d[:4] == year] or not np.isclose(
            net, a["return"], rtol=0, atol=1e-10
        ):
            raise ValueError("Unreconciled CGO portfolio")
        nav = np.cumprod([1.0, *(1 + p["benchmark"] for p in path)])
        bench = float(nav[-1] - 1)
        dd = float(np.max(1 - nav / np.maximum.accumulate(nav)))
        a.update(
            matched_gross=bench,
            matched_drawdown=dd,
            excess=net - bench,
            passed=net > max(0.0, bench) and a["drawdown"] <= dd,
        )
    return dict(
        replayed=True, accounts=results, keep=all(results[y]["cgo"]["passed"] for y in plans)
    )


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.cost_overhang import assess, readiness, select
    from qtrade.data.research_cost_basis import daily_panel
    from scripts.study_size_diversification import PINS

    checked(ROOT / "research/ashare_cost_overhang_v1/PLAN.md", PLAN)
    old = json.loads(checked(BASE / "protocol.json", PREVIOUS))
    if (
        old["cutoff"] != "2024-12-31"
        or old["historical_only"] is not True
        or old["panel"] != PINS["snapshots.json.gz"]
        or fingerprint(list(old["code"])) != old["code"]
    ):
        raise ValueError("Source protocol drift")
    if out.exists():
        raise FileExistsError(out)
    code = fingerprint(
        [
            "scripts/study_cost_overhang.py",
            "src/qtrade/data/research_cost_basis.py",
            "src/qtrade/strategies/research_cost_overhang.py",
            "src/qtrade/backtest/cost_overhang.py",
            "src/qtrade/data/research_amihud_size.py",
            "scripts/collect_size_transfer.py",
            "scripts/study_size_transfer.py",
            "scripts/collect_size_review.py",
        ]
    )
    events_by_code, cutoffs = shares()
    inputs = load_panel()
    caps, tape, events, _, calendar = inputs
    panel, coverage = daily_panel(tape, calendar, caps, events_by_code, cutoffs)
    out.mkdir(parents=True, exist_ok=False)
    _write_new(
        out / "protocol.json",
        dict(
            historical_only=True,
            blind=False,
            cutoff=old["cutoff"],
            plan=PLAN,
            previous=PREVIOUS,
            labels=old["labels"],
            formation=FORMATION,
            panel=old["panel"],
            shares_sha256=sha256(json.dumps(events_by_code, sort_keys=True).encode()).hexdigest(),
            code=old["code"] | code,
        ),
    )
    _write_new(out / "coverage.json", coverage)
    sections, audit = readiness(caps, tape, events, calendar, panel)
    del panel
    audit["costs_sha256"] = archive(
        out / "costs.json.gz",
        {
            k: {d: f.to_dict(orient="split") for d, f in section.items()}
            for k, section in sections.items()
        },
    )
    _write_new(out / "audit.json", audit)
    print("Cost quality", audit["passed"], audit["stages"], usage(started), flush=True)
    result = dict(replayed=False, keep=False, reason="cost_gate")
    if audit["passed"]:
        prior = json.loads(gzip.decompress(checked(BASE / "formation.json.gz", FORMATION)))
        samples, schedules, universe, overlap = select(sections, prior, calendar, audit)
        del prior
        locked = archive(
            out / "selection.json.gz",
            dict(
                schedules=schedules,
                universe=universe,
                overlap=overlap,
                targets={k: {d: r[-1] for d, r in rows.items()} for k, rows in samples.items()},
            ),
        )
        print("Lists locked", locked, flush=True)
        labels = json.loads(
            gzip.decompress(
                checked(ROOT / "data/research/ashare_signals_v1/periods.json.gz", old["labels"])
            )
        )
        records, stats = assess(samples, sections, labels)
        del labels, samples
        _write_new(
            out / "prediction.json",
            dict(
                **stats,
                selection_sha256=locked,
                periods_sha256=archive(out / "periods.json.gz", records),
            ),
        )
        print("Prediction", stats["checks"], stats["test"], flush=True)
        result = gated_accounts(out, stats, schedules, universe, inputs)
    result["usage"] = usage(started)
    _write_new(out / "summary.json", result)
    print("Accounts replayed:", result["replayed"], result["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
