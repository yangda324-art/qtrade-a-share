"""Bounded local replay on the fingerprinted 100-stock cohort, never a live run."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_etf_bos_volume import ROOT, _encode, _write_new
from scripts.run_etf_persistence import checked, limits, usage

PLAN = ROOT / "research/ashare_swing_v3/PLAN.md"
PIN = "ff8902b118c02dc4003677abaadd748e694119cc1db36ec143f0ed8ebf0409b3"
OLD = ROOT / "research/monthly_selection_v1/protocol.json"
OLD_PIN = "d1658e75cfd2f29bfa260f746750507032ef97d9431086effba761eccf6d4bc4"


def archive(path: Path, obj: dict) -> str:
    with gzip.GzipFile(str(path), "xb", compresslevel=3, mtime=0) as f:
        f.write(json.dumps(obj, default=_encode, allow_nan=False).encode())
    return sha256(path.read_bytes()).hexdigest()


def stage(out: Path, protocol: dict, name: str, candidates: list[str]) -> dict:
    from qtrade.backtest.swing_study import interval, observations, replay, select
    from qtrade.data.research_smc_search_inputs import load_prefix

    frames, events, endings, calendar, market = load_prefix(ROOT, protocol, name)
    start, end = protocol["periods"][name]
    tape = {d: {} for d in calendar if d <= end}
    ex = {(e["code"], e["ex_date"]) for e in events}
    for code, frame in frames.items():
        prev = None
        for row in frame.to_dict("records"):
            day = row["session_date"]
            if prev is not None and (code, day) not in ex and abs(row["preclose"] - prev) > 0.011:
                raise ValueError(f"Unexplained reference break {code} {day}")
            tape[day][code] = row
            prev = row["close"]
    del frames
    plans, stats, labels = observations(
        tape, events, endings, calendar, market, start, end, candidates
    )
    hashes = {"observations": archive(out / (name + "_observations.json.gz"), labels)}
    arms = {}
    for key in ["baseline", *candidates]:
        account, ledger = replay(tape, events, endings, calendar, start, end, plans[key])
        hashes[key] = archive(out / f"{name}_{key}.json.gz", ledger)
        arms[key] = {"account": account}
        if key != "baseline":
            arms[key]["prediction"] = {
                k: interval([s[k] for s in stats[key]], 3) for k in ("ic", "lift", "top")
            }
            arms[key]["periods"] = stats[key]
    return {
        "selected": select(name, arms, candidates),
        "arms": arms,
        "period": [start, end],
        "intervals": len(labels),
        "eligible_min": min(x["eligible"] for x in labels.values()),
        "eligible_max": max(x["eligible"] for x in labels.values()),
        "priced_rows": sum(map(len, tape.values())),
        "rights_in_labels": sum(r["rights"] for r in labels.values()),
        "events_with_warmup": len(events),
        "delisted_with_warmup": len(endings),
        "sha256": hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    import pyarrow as pa

    from qtrade.backtest.swing_study import PERIODS
    from qtrade.strategies.research_swing import NAMES

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    old = json.loads(checked(OLD, OLD_PIN))
    sources = [
        "scripts/run_swing_study.py",
        "src/qtrade/backtest/swing_study.py",
        "src/qtrade/strategies/research_swing.py",
        "src/qtrade/execution/historical_swing.py",
        "src/qtrade/execution/historical_account.py",
        "src/qtrade/risk/research_rules.py",
        "src/qtrade/backtest/monthly_selection.py",
        "src/qtrade/data/research_smc_search_inputs.py",
        "tests/test_swing_study.py",
    ]
    protocol = {k: old[k] for k in ("input_sha256", "selected", "event_audit_sha256")}
    protocol.update(
        plan=checked(PLAN, PIN).decode(),
        plan_sha256=PIN,
        parent_sha256=OLD_PIN,
        periods=PERIODS,
        historical_only=True,
        blind=False,
        code_sha256={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in sources},
    )
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    candidates = list(NAMES)
    selections = {}
    for name in PERIODS:
        try:
            result = stage(out, protocol, name, candidates)
            _write_new(out / f"{name}.json", result)
        except Exception as error:
            _write_new(out / "failure.json", {"stage": name, "reason": repr(error)})
            raise
        candidates = result["selected"]
        selections[name] = candidates
        if not candidates:
            break
    summary = {"selected": selections, "qualified": candidates, **usage(started)}
    _write_new(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
