"""Phase 10. Offline, one preflight and four sealed account replays."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256

from qtrade.backtest.size_diversification import audit, checks, widen
from qtrade.backtest.size_portfolios import finish
from qtrade.backtest.size_review import NAMES
from qtrade.backtest.swing_runoff import replay_reserved
from qtrade.backtest.swing_study import START
from scripts.audit_size_transfer import rights_check
from scripts.collect_size_transfer import periods
from scripts.run_size_portfolios import ROOT, _write_new, archive, checked, limits, usage
from scripts.study_size_transfer import DIR, prepare

PLAN = ROOT / "research/size_diversification_v1/PLAN.md"
OUT = DIR.parent.parent / "size_diversification_v1"
PINS = {
    "plan": "fbb527acc93ad0b8e7a5708c2f37f106f4c7a43ff1f8a2121d9fdaf963488ed5",
    "protocol.json": "a8188f09b03c177aa4161f5e90a3eae5d7c5c8a0e48f7aba2e61952dee99227f",
    "summary.json": "d3d6c9897fb534a402763a6dd73614e3055b779624c6608e14908dc6cd82b7cc",
    "snapshots.json.gz": "2a32ef95720fdc454c4e0a593b616b70a6b0500353354db203b0844e04484d2c",
    "digests.json": "42642c82d68f79f9df08ebff6a3e9a3763a1b470a6b44c111d0b90c2bb82609f",
}


def preflight() -> tuple:
    checked(PLAN, PINS["plan"])
    frozen = json.loads(checked(DIR / "protocol.json", PINS["protocol.json"]))
    summary = json.loads(checked(DIR / "summary.json", PINS["summary.json"]))["results"]
    digests = json.loads(checked(DIR / "digests.json", PINS["digests.json"]))
    meta, snapshots, tape, events, endings, calendar, _ = prepare()
    if meta != frozen or snapshots != json.loads(
        gzip.decompress(checked(DIR / "snapshots.json.gz", PINS["snapshots.json.gz"]))
    ):
        raise ValueError("Phase 9 inputs changed")
    ex = {(e["code"], e["ex_date"]) for e in events}
    schedules, base = {}, {}
    for stage, (days, dates) in periods(calendar).items():
        schedules[stage] = {}
        base[stage] = {}
        for k in NAMES:
            name = f"{stage}_combined_{k}"
            old = json.loads(
                gzip.decompress(checked(DIR / "accounts" / f"{name}.json.gz", digests[name]))
            )["ledger"]
            targets = meta["schedules"][stage]["combined"][k]
            if (
                old["schedule"] != targets
                or sorted(targets) != dates
                or [m["date"] for m in old["marks"]] != days
            ):
                raise ValueError("Old schedule mismatch")
            reference = summary[k][stage]["combined"]
            diagnostic = audit(old, reference, tape, ex, 10)
            if diagnostic["concentration"] != reference["audit"]["concentration"]:
                raise ValueError("Phase 9 contribution mismatch")
            base[stage][k] = reference | {"audit": diagnostic}
            schedules[stage][k] = widen(targets, snapshots, k)
        rights_check({"combined": schedules[stage]})
    files = ["src/qtrade/backtest/size_diversification.py", "scripts/study_size_diversification.py"]
    protocol = dict(
        pins=PINS,
        code={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
        schedules=schedules,
        historical_only=True,
    )
    return protocol, base, tape, events, endings, calendar, ex


def settle(obj: dict, days: list[str], tape: dict, ex: set) -> dict:
    stats, ledger = obj["stats"], obj["ledger"]
    if "invalid" in stats:
        return stats
    if days[-1] == "2023-12-29":
        result = finish(stats, ledger, days)
    else:
        marks = ledger["marks"]
        end = marks[-1]
        if (
            [m["date"] for m in marks] != days
            or end["market_value"]
            or end["receivables"]
            or any(
                a["side"] != "sell"
                for a in ledger["attempts"]
                if a["date"] > ledger["runoff"]["exit_signal"]
            )
        ):
            raise ValueError("Incomplete review account")
        result = stats | dict(
            annualized=end["net_assets"] / float(START) - 1,
            ending_assets=end["net_assets"],
            total_cost=round(sum(stats["costs"].values()), 2),
        )
    return result | dict(audit=audit(ledger, result, tape, ex, 20))


def run(mode: str) -> None:
    limits()
    start = time.monotonic()
    protocol, base, tape, events, endings, calendar, ex = preflight()
    if mode == "preflight":
        OUT.mkdir(exist_ok=False)
        _write_new(OUT / "protocol.json", protocol)
        print("Phase 9 matched; 20-stock targets frozen", usage(start))
        return
    if protocol != json.loads((OUT / "protocol.json").read_bytes()):
        raise ValueError("Changed preflight")
    parts = periods(calendar)
    accounts = OUT / "accounts"
    if mode == "run":
        accounts.mkdir(exist_ok=False)
        digests = {}
        for stage, (days, _) in parts.items():
            prefix = [d for d in calendar if d <= days[-1]]
            active = [e for e in events if e["record_date"] <= days[-1]]
            for k in NAMES:
                name = f"{stage}_{k}"
                _write_new(
                    accounts / f"{name}.started.json", dict(name=name, number=len(digests) + 1)
                )
                stats, ledger = replay_reserved(
                    tape,
                    active,
                    endings,
                    prefix,
                    days[0],
                    days[-1],
                    protocol["schedules"][stage][k],
                    staggered_entry=True,
                )
                digests[name] = archive(
                    accounts / f"{name}.json.gz", dict(stats=stats, ledger=ledger)
                )
                print(name, len(ledger["marks"]), stats.get("invalid", "settled"), flush=True)
        _write_new(OUT / "digests.json", digests)
        _write_new(OUT / "usage.json", usage(start))
    digests = json.loads((OUT / "digests.json").read_bytes())
    if len(digests) != 4:
        raise ValueError("Not four accounts")
    results = {k: {} for k in NAMES}
    for stage, (days, _) in parts.items():
        for k in NAMES:
            name = f"{stage}_{k}"
            obj = json.loads(gzip.decompress(checked(accounts / f"{name}.json.gz", digests[name])))
            if obj["ledger"]["schedule"] != protocol["schedules"][stage][k]:
                raise ValueError("Unexpected schedule")
            new = settle(obj, days, tape, ex)
            old = base[stage][k]
            gates = checks(old, new)
            results[k][stage] = dict(ten=old, twenty=new, checks=gates, passed=all(gates.values()))
            print(name, gates)
    adopt = {k: all(results[k][stage]["passed"] for stage in parts) for k in NAMES}
    _write_new(OUT / "summary.json", dict(results=results, adopt=adopt, usage=usage(start)))
    print(adopt, usage(start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "run", "audit"])
    run(parser.parse_args().mode)
