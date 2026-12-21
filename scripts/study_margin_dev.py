"""Audit all dates, freeze the dev-only factor panel, then assess forward ranks offline."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from scripts.collect_margin_dev import CAL, CAP, Evidence, reports, schedule
from scripts.study_batch_swing import ROOT, _write_new, archive, checked, fingerprint, limits, usage

PLAN = "566730f85e6f82741100f06372ba7af1ff5b7fff92259db3329e91d7381abf4b"
CODE = [
    "scripts/study_margin_dev.py",
    "scripts/collect_margin_dev.py",
    "src/qtrade/data/research_margin_dev.py",
    "src/qtrade/data/research_margin_pilot.py",
    "src/qtrade/strategies/research_margin_dev.py",
    "src/qtrade/strategies/research_signal_alpha.py",
    "src/qtrade/strategies/research_volatility.py",
    "src/qtrade/backtest/margin_dev.py",
    "src/qtrade/backtest/monthly_selection.py",
    "src/qtrade/backtest/turnover_alpha.py",
]


def history(days: list[str]) -> tuple:
    import pyarrow as pa

    from qtrade.backtest.swing_study import verify
    from qtrade.data.research_smc_search_inputs import load_prefix
    from scripts.audit_size_transfer import events_by_code, price_checks
    from scripts.collect_size_transfer import TERMINATIONS, frames, scope
    from scripts.study_size_review import PANEL

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    protocol = json.loads(checked(ROOT / "data/research/ashare_swing_v3/protocol.json", PANEL))
    if protocol["periods"]["train"] != ["2021-01-04", "2022-12-30"]:
        raise ValueError("Changed development boundary")
    base, events, endings, sessions, series = load_prefix(ROOT, protocol, "train")
    if (
        [d for d in sessions if d < "2023"] != days
        or days[-1] != "2022-12-30"
        or [r["date"] for r in series] != days
    ):
        raise ValueError("Wrong history")
    original = set(base)
    extra, _, _, _ = scope()
    if len(original) != 100 or len(set(extra)) != 100 or original.intersection(extra):
        raise ValueError("Changed stock groups")
    terms = events_by_code(extra)
    tape = {day: {} for day in days}

    def add(code: str, frame) -> None:
        for row in frame.loc[frame.session_date <= days[-1]].to_dict("records"):
            tape[row["session_date"]][code] = row

    for code in sorted(base):
        add(code, base[code])
    del base
    for code, frame, _ in frames():
        price_checks(code, frame, terms[code])
        add(code, frame)
    events.extend(e for group in terms.values() for e in group if e["record_date"] <= days[-1])
    endings.update({c: v[0] for c, v in TERMINATIONS.items() if v[0] <= days[-1]})
    actions = verify(events, days)
    return tape, events, actions, endings, {r["date"]: r["close"] for r in series}, original


def composition(days: list[str], section: dict, balances: dict, tape: dict, actions: dict) -> dict:
    """Describe selection using only information through the signal close."""
    import numpy as np

    from qtrade.strategies.research_signal_alpha import historical_arrays

    codes = sorted(section)
    returns, _ = historical_arrays(days, codes, tape, actions)
    included = np.array([c in balances for c in codes])
    amount = np.array([[tape[d][c]["amount"] for c in codes] for d in days[-60:]])
    fields = {
        "total": np.array([float(section[c]["total"]) for c in codes]),
        "vol20": returns[-20:].std(axis=0, ddof=1),
        "amount60": amount.mean(axis=0),
    }
    if not all(np.isfinite(v).all() for v in fields.values()):
        raise ValueError("Incomplete pool comparison")
    return {
        k: dict(
            eligible=float(np.median(v)),
            comparable=float(np.median(v[included])) if included.any() else None,
        )
        for k, v in fields.items()
    }


def audit_date(
    store: Evidence, day: str, caps: dict, days: list[str], tape: dict, actions: dict
) -> dict:
    from qtrade.data.research_margin_dev import window_audit
    from scripts.audit_size_transfer import RIGHTS

    i = days.index(day)
    daily = {d: reports(store, d) for d in store.windows[day]}
    record = window_audit(day, caps[day], days[i - 65 : i + 1], daily, tape, actions, RIGHTS)
    record["composition"] = composition(
        days[i - 240 : i + 1], caps[day], record["balances"], tape, actions
    )
    return record


def run(out: Path) -> None:
    limits()
    started = time.monotonic()
    from qtrade.backtest.margin_dev import evaluate, summarize
    from qtrade.strategies.research_margin_dev import formation

    checked(ROOT / "research/ashare_margin_dev_v1/PLAN.md", PLAN)
    if out.exists():
        raise FileExistsError(out)
    store = Evidence()
    days, caps, windows = schedule()
    tape, events, actions, endings, market, original = history(days)
    audits = {}
    for day in windows:
        audits[day] = audit_date(store, day, caps, days, tape, actions)
    if len(store.used) != 48 * (6 * 3 + 4):
        raise ValueError("Missing dated source")
    out.mkdir(parents=True, exist_ok=False)
    data_ok = all(r["passed"] for r in audits.values())
    proof = dict(
        plan=PLAN,
        calendar=CAL,
        caps=CAP,
        code=fingerprint(CODE),
        cutoff=days[-1],
        historical_only=True,
        windows=windows,
        requests=store.count,
        budget_bytes=store.cost,
        sources_sha256=archive(out / "sources.json.gz", store.used),
        audit_sha256=archive(out / "audit.json.gz", audits),
        data_passed=data_ok,
    )
    _write_new(out / "protocol.json", proof)
    print(
        "Quality",
        data_ok,
        "min",
        min(r["comparable"] for r in audits.values()),
        usage(started),
        flush=True,
    )
    if min(r["comparable"] for r in audits.values()) < 30:
        _write_new(
            out / "summary.json", dict(passed=False, reason="too few names", usage=usage(started))
        )
        return
    factors = {}
    for t, record in audits.items():
        j = days.index(t)
        x = formation(days[j - 240 : j + 1], tape, actions, market, caps[t], record["balances"])
        factors[t] = x.to_dict(orient="split")
    pin = archive(out / "formation.json.gz", factors)
    print("Frozen", pin, flush=True)
    locked = json.loads(gzip.decompress(checked(out / "formation.json.gz", pin)))
    observations = evaluate(locked, days, tape, events, endings, original)
    result = summarize(observations, data_ok)
    result.update(
        formation_sha256=pin,
        periods_sha256=archive(out / "periods.json.gz", observations),
        usage=usage(started),
        replayed=False,
    )
    _write_new(out / "summary.json", result)
    print("Passed", result["passed"], result.get("checks"), result["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
