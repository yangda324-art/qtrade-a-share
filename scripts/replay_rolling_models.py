"""Replay one sealed year of Phase 5 forecasts in the original historical engine."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from qtrade.strategies.research_rolling_models import MODELS
from scripts import replay_fixed_holdout as rh
from scripts.rolling_panel import OUT, PIN, PLAN, YEARS, f, h

REPLAY = OUT / "replay"
STUDY = OUT / "study"


def schedules(table: pd.DataFrame, original: dict) -> dict:
    """Use the existing annual trading dates, including the empty liquidation target."""
    calendar = sorted(original)
    if original[calendar[-1]] or not all(len(original[d]) == 20 for d in calendar[:-1]):
        raise ValueError("Invalid reference schedule")
    result = {}
    for arm in ("fixed", "rolling"):
        for model in MODELS:
            subset = table[(table.arm == arm) & (table.model == model)].set_index("signal")
            if not subset.index.is_unique:
                raise ValueError("Non unique forecasts")
            plan = {}
            for day in calendar[:-1]:
                names = subset.at[day, "targets"].split()
                if len(set(names)) != 20 or len(names) != 20:
                    raise ValueError("Incomplete top 20")
                plan[day] = names
            plan[calendar[-1]] = []
            result[arm + "_" + model] = plan
    if result["fixed_equal"] != original:
        raise ValueError("Fixed equal forecast did not reproduce original")
    return result


def replay(year: str) -> None:
    from qtrade.backtest import batch_swing, size_diversification
    from qtrade.execution import historical_account
    from qtrade.risk import research_rules

    sys.addaudithook(f.stage._no_network)
    work = Path(os.environ["HOLDOUT_ROOT"]).resolve()
    for mod in (batch_swing, size_diversification, historical_account, research_rules):
        if not Path(mod.__file__).resolve().is_relative_to(work):
            raise RuntimeError("Needs original isolated engine")
    f.checked(PLAN, PIN)
    start = time.monotonic()
    path = STUDY / (year + ".csv")
    stamp = f.raw.fingerprint(path)
    df = pd.read_csv(path)
    if not df.signal.str.startswith(year).all() or len(df) != (320 if year == "2026" else 440):
        raise ValueError("Missing forecasts")
    if year == "2024":
        manifest, clock, _ = f.protocol()
        calendar = json.loads(
            f.checked(f.PANEL / "calendar.json", manifest["outputs"]["calendar.json"]).read_text()
        )["sessions"]
        original = rh.base.schedules(f.OUT, clock, calendar)
    else:
        panel, events, listed, original = rh.inputs(year)
    plans = schedules(df, original["equal"])
    dest = REPLAY / year
    dest.mkdir(parents=True, exist_ok=False)
    files = {}

    def record(file: str, data: dict) -> None:
        files[file] = h.save(dest / file, data)

    record(
        "lock.json",
        dict(
            plan=PIN,
            forecasts=stamp,
            schedules=plans,
            code=f.raw.fingerprint(Path(__file__)),
            patches=[f.raw.fingerprint(p) for p in (rh.base.PATCH, rh.YTD)],
        ),
    )
    for name, plan in plans.items():
        try:
            if year == "2024":
                args, unknown, proof = rh.base.prepare(manifest, plan)
            else:
                args, unknown, proof = rh.prepare(panel, events, listed, plan, year)
            tape, actions, _, _, days, _ = args
            if (
                len(days) != {"2024": 242, "2025": 243, "2026": 178}[year]
                or batch_swing.reserve_exit(days, plan) != plan
                or batch_swing.START != 3500000
                or float(batch_swing.CAP) != 0.8
            ):
                raise RuntimeError("Trading conditions changed")
            record(name + "_evidence.json", proof)
            result, ledger = batch_swing.batch_replay(*args)
            record(name + "_ledger.json", ledger)
            if "invalid" not in result:
                unpaid, alerts = rh.base.reconcile(ledger, actions, unknown)
                result.update(
                    unpaid=unpaid, alerts=alerts, total_cost=round(sum(result["costs"].values()), 2)
                )
                ex = {(e["code"], e["ex_date"]) for e in actions}
                result["audit"] = size_diversification.audit(ledger, result, tape, ex, 20)
                result["status"] = "unverified_reference" if alerts else "reconciled"
        except ValueError as error:
            result = {"invalid": str(error)}
        if "invalid" in result:
            result["status"] = "invalid"
        record(name + "_summary.json", result)
        print(
            year,
            name,
            result.get("return"),
            result["status"],
            result.get("invalid", result.get("alerts")),
            flush=True,
        )
    f.checked(path, stamp)
    h.save(dest / "audit.json", dict(files=files, usage=f.stage.usage(start)))


if __name__ == "__main__":
    year = sys.argv[1]
    if year not in YEARS:
        raise ValueError("Unexpected study year")
    rh.launch(["-c", f"from scripts.replay_rolling_models import replay; replay('{year}')"])
