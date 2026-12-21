"""Offline turnover study. Seal the forecasts before four paired account replays."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from hashlib import sha256
from pathlib import Path

from scripts.run_size_portfolios import ROOT, _write_new, archive, checked, limits, usage

PLAN = ROOT / "research/ashare_turnover_alpha_v1/PLAN.md"
PIN = "819634ef4ce11622f7c693e59a4aa425eb28601e0cd3169f2a5842043912757d"


def annual_plan(rows: dict, days: list[str]) -> dict:
    from qtrade.backtest.swing_runoff import reserve_exit
    from qtrade.strategies.research_turnover import MODELS

    exit_signal = days[days.index(max(rows)) + 10]
    plans = {}
    for k in MODELS:
        plan = {d: row[k]["target"] for d, row in rows.items()} | {exit_signal: []}
        if reserve_exit(days, plan) != plan:
            raise ValueError("Prediction dates would not match the trading calendar")
        plans[k] = plan
    return plans


def settle_year(obj: dict, days: list[str], tape: dict, ex: set) -> dict:
    from qtrade.backtest.size_diversification import audit
    from qtrade.backtest.swing_study import START

    stats, ledger = obj["stats"], obj["ledger"]
    if "invalid" in stats:
        return stats
    marks = ledger["marks"]
    if (
        not days
        or days[0][:4] != days[-1][:4]
        or [m["date"] for m in marks] != days
        or marks[-1]["market_value"]
        or marks[-1]["receivables"]
        or any(
            a["side"] != "sell"
            for a in ledger["attempts"]
            if a["date"] > ledger["runoff"]["exit_signal"]
        )
    ):
        raise ValueError("Incomplete annual settlement")
    ending = marks[-1]["net_assets"]
    result = stats | dict(
        annualized=ending / float(START) - 1,
        ending_assets=ending,
        total_cost=round(sum(stats["costs"].values()), 2),
    )
    return result | dict(audit=audit(ledger, result, tape, ex, 20))


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    import pyarrow as pa

    from qtrade.backtest.turnover_alpha import YEARS, study_panel
    from scripts.audit_size_transfer import rights_check
    from scripts.study_size_diversification import DIR, PINS, prepare

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    checked(PLAN, PIN)
    out.mkdir(exist_ok=False, parents=True)
    pins = {f: PINS[f] for f in ("protocol.json", "snapshots.json.gz")}
    sources = [
        "scripts/study_turnover_alpha.py",
        "src/qtrade/strategies/research_turnover.py",
        "src/qtrade/backtest/turnover_alpha.py",
        "src/qtrade/backtest/monthly_selection.py",
        "src/qtrade/backtest/swing_runoff.py",
        "src/qtrade/backtest/swing_study.py",
        "src/qtrade/execution/historical_swing.py",
        "src/qtrade/risk/research_rules.py",
        "src/qtrade/backtest/size_diversification.py",
    ]
    protocol = dict(
        historical_only=True,
        blind=False,
        plan_sha256=PIN,
        data=pins,
        code={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in sources},
    )
    _write_new(out / "protocol.json", protocol)
    meta, caps, tape, events, endings, calendar, _ = prepare()
    if meta != json.loads(
        checked(DIR / "protocol.json", pins["protocol.json"])
    ) or caps != json.loads(
        gzip.decompress(checked(DIR / "snapshots.json.gz", pins["snapshots.json.gz"]))
    ):
        raise ValueError("Changed Phase 9 inputs")
    records, weights, prediction = study_panel(caps, tape, events, endings, calendar)
    days = {y: [d for d in calendar if d[:4] == y] for y in YEARS}
    plans = {y: annual_plan(records[y], days[y]) for y in YEARS}
    rights_check(plans)
    digests = {"periods": archive(out / "periods.json.gz", records)}
    _write_new(out / "forecasts.json", dict(weights=weights, plans=plans, prediction=prediction))
    print("Predictions and targets frozen", usage(started), flush=True)
    complete_accounts(out, digests, tape, events, endings, calendar, started)


def complete_accounts(
    out: Path,
    digests: dict,
    tape: dict,
    events: list,
    endings: dict,
    calendar: list,
    started: float,
) -> None:
    from qtrade.backtest.swing_runoff import replay_reserved
    from qtrade.backtest.turnover_alpha import YEARS, decision
    from scripts.audit_size_transfer import rights_check

    forecast = json.loads((out / "forecasts.json").read_bytes())
    plans, prediction = forecast["plans"], forecast["prediction"]
    records = json.loads(gzip.decompress(checked(out / "periods.json.gz", digests["periods"])))
    days = {y: [d for d in calendar if d[:4] == y] for y in YEARS}
    if plans != {y: annual_plan(records[y], days[y]) for y in YEARS}:
        raise ValueError("Changed targets")
    rights_check(plans)
    accounts = {year: {} for year in YEARS}
    ex = {(e["code"], e["ex_date"]) for e in events}
    for year in YEARS:
        first, last = days[year][0], days[year][-1]
        active = [e for e in events if e["record_date"] <= last]
        prefix = calendar[: calendar.index(last) + 1]
        for model, schedule in plans[year].items():
            name = year + "_" + model
            path = out / f"{name}.json.gz"
            if name not in digests:
                _write_new(out / f"{name}.started.json", dict(account=name))
                stats, ledger = replay_reserved(
                    tape,
                    active,
                    endings,
                    prefix,
                    first,
                    last,
                    schedule,
                    staggered_entry=True,
                )
                digests[name] = archive(path, dict(stats=stats, ledger=ledger))
            obj = json.loads(gzip.decompress(checked(path, digests[name])))
            if obj["ledger"]["schedule"] != schedule:
                raise ValueError("Trading schedule drifted")
            result = settle_year(obj, days[year], tape, ex)
            accounts[year][model] = result
            print(name, result.get("invalid", "settled"), flush=True)
    verdict = decision(prediction["prediction_pass"], accounts)
    _write_new(
        out / "summary.json",
        dict(accounts=accounts, decision=verdict, sha256=digests, usage=usage(started)),
    )
    print(verdict, usage(started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
