"""Phase 9. Offline preflight then exactly eight non-overwriting historical accounts."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256

from qtrade.backtest.size_portfolios import finish
from qtrade.backtest.size_review import NAMES, reconcile
from qtrade.backtest.size_stagger import audit
from qtrade.backtest.size_transfer import contribution, expanded_plans, verdict
from qtrade.backtest.swing_runoff import replay_reserved
from qtrade.data.research_smc_search_inputs import load_prefix
from scripts.audit_size_transfer import expansion, rights_check
from scripts.collect_size_review import histories
from scripts.collect_size_transfer import OUT, PLAN_HASH, TERMINATIONS, periods, scope
from scripts.run_size_portfolios import (
    PINS,
    ROOT,
    SIZE,
    _write_new,
    archive,
    batches,
    checked,
    inputs,
    limits,
    read_batch,
    share_events,
    usage,
)
from scripts.study_size_review import PANEL

DEV = OUT.parent / "size_stagger_v1"
REVIEW = OUT.parent / "size_stagger_2024_v1/review"
DIR = OUT / "study"


def originals() -> tuple:
    previous, dates = inputs()
    hashes = json.loads(checked(SIZE / "analysis/audit.json", PINS["size_audit"]))["raw_sha256"]
    early = {}
    for i, cs in enumerate(batches(previous)):
        key = f"shares/batch_{i:02}"
        data = read_batch(SIZE / key, cs, dates, True)
        if sha256(data).hexdigest() != hashes[key]:
            raise ValueError("Original equity drift")
        early.update(share_events(data, cs, dates))
    late, _ = histories()
    dev = json.loads(
        checked(
            DEV / "summary.json", "ca87746eca890aa4219d69ca4572aa66270f9b224e388d20f6bef0b4feb12e76"
        )
    )["arms"]
    rev = json.loads(
        checked(
            REVIEW / "summary.json",
            "42c2730452377a15c874d0751995671edce5a30b158e97cb6462b96f99f5e7e5",
        )
    )["arms"]
    p = json.loads(
        checked(
            REVIEW / "protocol.json",
            "9de63b57ec3aff31223d7a44273b2e95d59177a3d1494d34c43a08b1ca27bf1e",
        )
    )
    for path, h in p["code"].items():
        checked(ROOT / path, h)
    snap = json.loads(gzip.decompress((REVIEW / "size.json.gz").read_bytes()))
    if sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest() != p["snapshot_sha256"]:
        raise ValueError("Review eligibility drift")
    baseline = json.loads(
        gzip.decompress(
            checked(
                OUT.parent / "size_portfolios_v1/baseline.json.gz",
                "6f13047eb5b0ca8f27dd60a5478e76cea2eb73d4a249f3c003fde0924170396a",
            )
        )
    )["schedule"]
    orig = dict(
        dev=dict(symbols=sorted(previous), eligible=baseline),
        review=dict(symbols=sorted(previous), eligible={d: sorted(x) for d, x in snap.items()}),
    )
    ref = {}
    for k in NAMES:
        orig["dev"][k] = json.loads(
            gzip.decompress(checked(DEV / f"{k}.json.gz", dev[k]["ledger_sha256"]))
        )["schedule"]
        orig["review"][k] = p["plans"][k]
        ref[k] = dict(dev=dev[k]["stagger"]["annualized"], review=rev[k]["stagger"]["annualized"])
    return orig, dict(dev=early, review=late), ref


def prepare() -> tuple:
    orig, equity, ref = originals()
    source = json.loads(checked(ROOT / "data/research/ashare_swing_v3/protocol.json", PANEL))
    frames, events, endings, calendar, market = load_prefix(ROOT, source, "review")
    if (
        sorted(frames) != orig["dev"]["symbols"]
        or [x["date"] for x in market] != calendar
        or calendar != scope()[3]
    ):
        raise ValueError("Changed market, cohort or sessions")
    tape = {d: {} for d in calendar}
    for c, f in frames.items():
        for row in f.to_dict("records"):
            tape[row["session_date"]][c] = row
    del frames
    needs, shares, extra, checks = expansion(tape)
    events = events + extra
    endings.update({c: r[0] for c, r in TERMINATIONS.items()})
    schedules = {}
    snapshots = {}
    for stage, (days, dates) in periods(calendar).items():
        prefix = [d for d in calendar if d <= days[-1]]
        plans, points = expanded_plans(
            prefix,
            dates,
            tape,
            [r["close"] for r in market[: len(prefix)]],
            [e for e in events if e["record_date"] <= days[-1]],
            endings,
            equity[stage] | shares,
            orig[stage],
            needs,
        )
        rights_check(plans)
        schedules[stage] = plans
        snapshots.update(points)
        print(
            stage,
            len(points),
            "signals verified",
            sum(map(len, points.values())),
            "points",
            flush=True,
        )
    files = [
        "scripts/collect_size_transfer.py",
        "scripts/audit_size_transfer.py",
        "scripts/study_size_transfer.py",
        "src/qtrade/data/research_size_transfer.py",
        "src/qtrade/backtest/size_transfer.py",
    ]
    meta = dict(
        plan=PLAN_HASH,
        code={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
        inputs={
            str(f.relative_to(OUT)): sha256(f.read_bytes()).hexdigest()
            for f in sorted(OUT.glob("*/*.json"))
            if f.parent.name in ("equity", "prices", "actions", "payments")
        },
        reference=ref,
        schedules=schedules,
        checks=checks,
        event_sha256=sha256(json.dumps(events, sort_keys=True).encode()).hexdigest(),
        historical_only=True,
    )
    return meta, snapshots, tape, events, endings, calendar, set(needs)


def study(mode: str) -> None:
    limits()
    started = time.monotonic()
    meta, snapshots, tape, events, endings, calendar, extra = prepare()
    if mode == "preflight":
        DIR.mkdir(exist_ok=False)
        archive(DIR / "snapshots.json.gz", snapshots)
        _write_new(DIR / "protocol.json", meta)
        print("sealed", usage(started))
        return
    if meta != json.loads((DIR / "protocol.json").read_bytes()) or snapshots != json.loads(
        gzip.decompress((DIR / "snapshots.json.gz").read_bytes())
    ):
        raise ValueError("Preflight mismatch")
    accounts = DIR / "accounts"
    parts = periods(calendar)
    if mode == "run":
        accounts.mkdir(exist_ok=False)
        digests = {}
        for stage, (days, _) in parts.items():
            prefix = [d for d in calendar if d <= days[-1]]
            active = [e for e in events if e["record_date"] <= days[-1]]
            for pool, plans in meta["schedules"][stage].items():
                for k in NAMES:
                    name = f"{stage}_{pool}_{k}"
                    stats, ledger = replay_reserved(
                        tape,
                        active,
                        endings,
                        prefix,
                        days[0],
                        days[-1],
                        plans[k],
                        staggered_entry=True,
                    )
                    digests[name] = archive(
                        accounts / f"{name}.json.gz", dict(stats=stats, ledger=ledger)
                    )
                    print(name, len(ledger["marks"]), stats.get("invalid", "settled"), flush=True)
        _write_new(DIR / "digests.json", digests)
        _write_new(DIR / "replay_usage.json", usage(started))
    digests = json.loads((DIR / "digests.json").read_bytes())
    if len(digests) != 8:
        raise ValueError("Missing historical accounts")
    ex = {(e["code"], e["ex_date"]) for e in events}
    results = {k: {stage: {} for stage in parts} for k in NAMES}
    for stage, (days, _) in parts.items():
        for pool, plans in meta["schedules"][stage].items():
            for k in NAMES:
                name = f"{stage}_{pool}_{k}"
                obj = json.loads(
                    gzip.decompress(checked(accounts / f"{name}.json.gz", digests[name]))
                )
                ledger = obj["ledger"]
                if ledger["schedule"] != plans[k]:
                    raise ValueError("Calendar or ranking changed")
                if stage == "dev":
                    stats = finish(obj["stats"], ledger, days)
                    if "invalid" not in stats:
                        stats["audit"] = audit(ledger, stats, tape, ex)
                else:
                    stats = reconcile(obj["stats"], ledger, days, tape, ex, True)
                stats["attribution"] = contribution(ledger, tape, stats, extra)
                results[k][stage][pool] = stats
    decisions = {k: verdict(results[k], meta["reference"][k]) for k in NAMES}
    _write_new(
        DIR / "summary.json", dict(results=results, decisions=decisions, usage=usage(started))
    )
    print(decisions, usage(started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "run", "audit"])
    study(parser.parse_args().mode)
