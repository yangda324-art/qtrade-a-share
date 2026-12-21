"""Frozen two-candidate follow-up. Keep the previous screen and its artifacts intact."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import median

from scripts.run_etf_bos_volume import ROOT, _write_new
from scripts.run_etf_persistence import checked, limits, usage
from scripts.run_swing_study import archive, stage

PLAN = ROOT / "research/ashare_swing_followup_v1/PLAN.md"
PIN = "1678d9dc7b217579dfd111ffe8c3a9b8af42102a2c0b5614634b39e28ade9834"
PARENT = ROOT / "data/research/ashare_swing_v3"
PARENT_PIN = "93650b34f708a8c83e1f70dde2216207f253df4c066bdc6e0ca255a5421a06ec"
TRAIN_PIN = "c4970df0a5a608eb930432223ed7e9a629b252fbd4e52328b116c8914551271e"
PAIR = ("low_max", "illiquidity")
DRAWS = 20


def matched_plan(pool: dict, target: dict, draw: int) -> tuple[dict, int]:
    """Match intended (not realized) replacements using signal-date members only."""
    if sorted(pool) != sorted(target):
        raise ValueError("Calendar mismatch")
    schedule = {}
    last, held = set(), set()
    forced = 0
    for day in sorted(target):
        eligible, names = set(pool[day]), set(target[day])
        if not names:
            if day != max(target) or eligible:
                raise ValueError("Unexpected empty target")
            schedule[day] = []
            continue
        if len(names) != 10 or not names <= eligible or len(eligible) < 30:
            raise ValueError("Invalid selection universe")
        rank = sorted(
            eligible, key=lambda c, d=day: (sha256(f"20261217:{draw}:{d}:{c}".encode()).digest(), c)
        )
        keep = len(last & names)
        retained = [c for c in rank if c in held][:keep]
        forced += keep - len(retained)
        schedule[day] = retained + [c for c in rank if c not in held][: 10 - len(retained)]
        last, held = names, set(schedule[day])
    return schedule, forced


def compare(account: dict, controls: list[dict]) -> dict:
    valid = [x for x in controls if "invalid" not in x]
    if "invalid" in account or len(valid) != DRAWS or len(controls) != DRAWS:
        return {"valid": False, "complete": len(valid)}
    if min([account["exposure"], *(x["exposure"] for x in controls)]) <= 0:
        return {"valid": False, "complete": len(valid)}
    gaps = [
        min(account["exposure"], x["exposure"])
        * (account["return"] / account["exposure"] - x["return"] / x["exposure"])
        for x in controls
    ]
    return {
        "valid": True,
        "complete": DRAWS,
        "median_return": median(x["return"] for x in controls),
        "median_exposure": median(x["exposure"] for x in controls),
        "median_turnover": median(x["turnover"] for x in controls),
        "wins": sum(account["return"] > x["return"] for x in controls),
        "median_scaled_gap": median(gaps),
    }


def check(name: str, result: dict, key: str) -> dict:
    if name not in {"validation", "review"} or key not in PAIR:
        raise ValueError("Unregistered stage or factor")
    item = result["arms"][key]
    a, p, control = item["account"], item["prediction"], item["matched"]
    base = result["arms"]["baseline"]["account"]
    checks = {
        "settled": "invalid" not in a and "invalid" not in base and control["valid"],
        "coverage": result["intervals"] >= 20 and result["eligible_min"] >= 30,
        "ic": p["ic"]["mean"] > 0,
        "lift": p["lift"]["mean"] > 0,
        "absolute": p["top"]["mean"] > 0.0016,
    }
    if "invalid" not in a:
        checks.update(
            cycles=a["cycles"] >= 15,
            buy_days=a["buy_days"] >= 10,
            net=a["net"] > 0,
            baseline="invalid" not in base and a["return"] > base["return"],
            controls=control["valid"] and a["return"] > control["median_return"],
            sharpe=(a["sharpe"] or 0) >= 1,
            drawdown=a["drawdown"] <= 0.10,
        )
        if name == "review":
            checks.update(
                lift_precision=p["lift"]["ci95"][0] > 0, net_precision=a["daily_net"]["ci95"][0] > 0
            )
    return checks


def schedules(out: Path, name: str, key: str, result: dict) -> dict:
    raw = checked(out / f"{name}_{key}.json.gz", result["sha256"][key])
    return json.loads(gzip.decompress(raw))["schedule"]


def evaluate(out: Path, protocol: dict, name: str, candidates: list[str]) -> dict:
    from qtrade.backtest.swing_study import replay
    from qtrade.data.research_smc_search_inputs import load_prefix

    # Keep the old selector's conclusions for audit, never use them for admission.
    result = stage(out, protocol, name, candidates)
    result["legacy_selected"] = result.pop("selected")
    pool = schedules(out, name, "baseline", result)
    frames, events, endings, calendar, _ = load_prefix(ROOT, protocol, name)
    start, end = protocol["periods"][name]
    first = calendar[calendar.index(start) - 1]
    tape = {d: {} for d in calendar if first <= d <= end}
    for c, frame in frames.items():
        for r in frame[frame.session_date >= first].to_dict("records"):
            tape[r["session_date"]][c] = r
    del frames
    selected = []
    for key in candidates:
        item = result["arms"][key]
        item["legacy_checks"] = item.pop("checks")
        target = schedules(out, name, key, result)
        controls = []
        for draw in range(DRAWS):
            plan, forced = matched_plan(pool, target, draw)
            account, ledger = replay(tape, events, endings, calendar, start, end, plan)
            digest = archive(out / f"{name}_{key}_control_{draw:02}.json.gz", ledger)
            controls.append(
                {
                    "draw": draw,
                    "extra_replacements": forced,
                    "account": account,
                    "ledger_sha256": digest,
                    "plan_sha256": sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
                }
            )
        item["controls"] = controls
        item["matched"] = compare(item["account"], [c["account"] for c in controls])
        item["checks"] = check(name, result, key)
        if all(item["checks"].values()):
            selected.append(key)
    result["selected"] = selected
    return result


def followup(out: Path, protocol: dict) -> dict:
    selections = {}
    candidates = list(PAIR)
    for name in ("validation", "review"):
        try:
            result = evaluate(out, protocol, name, candidates)
            _write_new(out / f"{name}.json", result)
        except Exception as err:
            _write_new(out / "failure.json", {"stage": name, "error": repr(err)})
            raise
        candidates = result["selected"]
        selections[name] = candidates
        if not candidates:
            break
    return {"selections": selections, "qualified": candidates}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    limits()
    started = time.monotonic()
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    parent = json.loads(checked(PARENT / "protocol.json", PARENT_PIN))
    train = json.loads(checked(PARENT / "train.json", TRAIN_PIN))
    for path, digest in parent["code_sha256"].items():
        checked(ROOT / path, digest)
    if train["selected"] or any(train["arms"][k]["checks"]["unit"] for k in PAIR):
        raise ValueError("Unexpected training decision")
    protocol = {k: parent[k] for k in ("input_sha256", "event_audit_sha256", "selected", "periods")}
    protocol.update(
        plan=checked(PLAN, PIN).decode(),
        plan_sha256=PIN,
        parent_sha256=PARENT_PIN,
        train_sha256=TRAIN_PIN,
        candidates=PAIR,
        draws=DRAWS,
        historical_only=True,
        blind=False,
        code_sha256=parent["code_sha256"]
        | {
            f: sha256((ROOT / f).read_bytes()).hexdigest()
            for f in ("scripts/validate_swing_pair.py", "tests/test_validate_swing_pair.py")
        },
    )
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", protocol)
    result = followup(out, protocol)
    result.update(usage(started))
    _write_new(out / "summary.json", result)
    print(result)


if __name__ == "__main__":
    main()
