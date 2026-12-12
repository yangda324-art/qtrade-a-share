"""Fixed historical execution audit and 30-minute BOS study, without a grid or broker."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path

from scripts import run_etf_bos_cohort as cohort
from scripts.collect_etf_t0_cohort import audit_rows
from scripts.run_etf_bos_exit_grid import TRAIN, VALIDATION, load_inputs
from scripts.run_etf_bos_volume import ROOT, _encode, _no_network, _write_new

WINDOWS = (TRAIN, VALIDATION)
SOURCES = (
    "src/qtrade/data/research_etf_flow.py",
    "src/qtrade/execution/etf_participation.py",
    "src/qtrade/backtest/etf_bos_participation.py",
    "src/qtrade/strategies/etf_bos_features.py",
    "src/qtrade/backtest/etf_bos_events.py",
    "src/qtrade/backtest/monthly_selection.py",
    "scripts/run_etf_bos_exit_grid.py",
    "scripts/collect_etf_t0_cohort.py",
    "scripts/run_etf_bos_prediction.py",
)


def protocol(reference: dict) -> dict:
    from qtrade.backtest import etf_bos_events as study
    from qtrade.backtest import etf_bos_participation as engine
    from qtrade.execution import etf_participation as fills
    from qtrade.strategies import etf_bos_features as features

    if (
        str(fills.COMMISSION) != reference["costs"]["commission_per_side"]
        or str(fills.SLIPPAGE) != reference["costs"]["slippage_and_spread_charge_per_side"]
        or reference["capital"]["total_per_arm"] != 35 * engine.INITIAL_CASH
    ):
        raise ValueError("Original capital/cost mismatch")
    return {
        "schema": "bos_35_participation_events_v1",
        "research_only": True,
        "fixed_cohort_full_window_quality_screen": True,
        "previously_inspected_periods_not_blind": True,
        "windows": [asdict(w) for w in WINDOWS],
        "input_reference": {
            k: reference[k]
            for k in (
                "inventory",
                "inventory_sha256",
                "calendar_sha256",
                "symbols",
                "costs",
                "capital",
                "price_band_proxy",
                "pivot_side",
                "entry_cutoff",
                "time_exit_at_open",
            )
        },
        "code": {
            **reference["source_sha256"],
            **{s: sha256((ROOT / s).read_bytes()).hexdigest() for s in SOURCES},
        },
        "execution": {
            "entry": "unfiltered upward BOS; fix units and budget at close, next contiguous bar only",
            "entry_actual_volume_pct": fills.BUY_PCT,
            "exit_actual_volume_pct": fills.SELL_PCT,
            "pricing": "bar-end amount / volume; proxies only; no L2, queue or closing auction model",
            "fees": "min commission per filled bar slice; spread included in slippage",
            "stop": engine.STOP,
            "target": engine.TARGET,
            "exit": "entry bar close only, later OHLC open-first then stop-first; trigger at close,"
            " sell from following bar, time liquidation starts 14:50; retry remainder",
            "unresolved": "stop account and invalidate window; no fictitious liquidation",
            "reset": "independent cash at each window; previous two bars for bands only",
        },
        "study": {
            "volume": f"current / median of previous {features.LOOKBACK} days same ETF and clock",
            "breakout": f"(close - confirmed high) / prior {features.ATR_BARS} mean true ranges,"
            " excluding overnight gaps",
            "close_location": "(close-low)/(high-low); flat bars missing",
            "groups_strictly_above": study.THRESHOLDS,
            "label": f"next contiguous bar VWAP to VWAP {study.HORIZON} trading bars later;"
            " can span lunch, exit starts no later than 14:50, never overnight",
            "matched": "gross bp less previous 20 sessions same ETF/clock non-BOS mean,"
            " at least one matched prior required; history rolls across June/July",
            "interaction": "high minus normal RVOL excess using same RVOL group non-BOS matches",
            "net": "separate one-event notional, full exit required at horizon; no TP/SL;"
            " events may overlap and are not portfolio returns",
            "inference": "event-weighted; circular date blocks incl all ETFs, conditional on"
            " computed features/controls; exploratory unadjusted 95% intervals",
            "block_days": study.BLOCK,
            "repetitions": study.REPEATS,
            "seed": study.SEED,
        },
        "new_data": False,
        "model_calls": 0,
        "search": False,
        "workers": 1,
    }


def _sessions(entry: dict, days: tuple[str, ...]) -> list[tuple]:
    from qtrade.data.research_etf_flow import BAR_ENDS, build_session, read_prefix

    path = (ROOT / entry["file"]).resolve()
    if not path.is_relative_to(cohort.DATA) or path.name != entry["symbol"] + ".json.gz":
        raise ValueError("Invalid archive location")
    rows = read_prefix(path, entry, days)
    if not audit_rows(rows, entry["symbol"], days)["passes"]:
        raise ValueError(f"{entry['symbol']}: failed archived grid or amount check")
    n = len(BAR_ENDS)
    return [build_session(d, rows[i * n : (i + 1) * n]) for i, d in enumerate(days)]


def _tape(out: Path, name: str, records: list[dict]) -> dict:
    dest = out / (name + ".json.gz")
    raw = json.dumps(records, default=_encode, allow_nan=False, separators=(",", ":")).encode()
    data = gzip.compress(raw, compresslevel=4, mtime=0)
    with dest.open("xb") as handle:
        handle.write(data)
    return {"file": dest.name, "rows": len(records), "sha256": sha256(data).hexdigest()}


def execution(out: Path, entries: list[dict], days: tuple[str, ...]) -> dict:
    from qtrade.backtest.etf_bos import INITIAL_CASH, _reference_bands, verify_daily_bands
    from qtrade.backtest.etf_bos_participation import Basket, UnresolvedExit
    from qtrade.backtest.etf_bos_participation import replay_day as execute_day
    from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
    from qtrade.strategies.research_etf_bos import scan_upward_bos

    clocks = tuple(
        datetime.combine(date.fromisoformat(d), c, SHANGHAI) for d in days for c in BAR_ENDS
    )
    baskets = {w.name: Basket(clocks[slice(*w.bounds(days, len(BAR_ENDS)))]) for w in WINDOWS}
    failures = {w.name: [] for w in WINDOWS}
    proxy = {}
    for entry in entries:
        symbol = entry["symbol"]
        sessions = _sessions(entry, days)
        if flags := verify_daily_bands(tuple(b for session in sessions for b in session)):
            proxy[symbol] = flags
        for w in WINDOWS:
            cash = INITIAL_CASH
            start, end = w.bounds(days, 1)
            for i in range(start, end):
                bars = sessions[i]
                band = _reference_bands(sessions[i - 1][-2:])[0] if i else None
                signals = scan_upward_bos(bars, pivot_side=cohort.PIVOT_SIDE)
                try:
                    ledger = execute_day(bars, signals, band, cash)
                except UnresolvedExit as exc:
                    failures[w.name].append(
                        {
                            "symbol": symbol,
                            "reason": str(exc),
                            "remaining": exc.remaining,
                            "trade": exc.trade,
                        }
                    )
                    break
                baskets[w.name].add(symbol, (i - start) * len(BAR_ENDS), bars, ledger)
                cash = ledger.cash
    result = {"point_band_disagreements": proxy}
    for name, basket in baskets.items():
        result[name] = {
            "tape": _tape(out, name + "_trades", basket.trades),
            "failed": failures[name],
            "portfolio": None if failures[name] else basket.report(len(entries)),
        }
    return result


def prediction(out: Path, entries: list[dict], days: tuple[str, ...]) -> dict:
    from qtrade.backtest.etf_bos import _reference_bands
    from qtrade.backtest.etf_bos_events import EventStudy, summarize
    from qtrade.strategies.etf_bos_features import LOOKBACK, Features

    events = {w.name: [] for w in WINDOWS}
    skips = {w.name: Counter() for w in WINDOWS}
    counts = Counter()
    for entry in entries:
        features, study = Features(), EventStudy()
        sessions = _sessions(entry, days)
        for i, bars in enumerate(sessions):
            name = TRAIN.name if days[i] <= TRAIN.end else VALIDATION.name
            band = _reference_bands(sessions[i - 1][-2:])[0] if i else None
            obs = features.observe(bars)
            counts[name] += sum(x.signal is not None for x in obs)
            events[name].extend(study.session(entry["symbol"], bars, obs, band, skips[name]))
    result = {}
    for w in WINDOWS:
        name = w.name
        start, end = w.bounds(days, 1)
        if counts[name] != len(events[name]) + sum(skips[name].values()):
            raise ValueError("Incomplete BOS event accounting")
        sample = days[max(LOOKBACK, start) : end]
        result[name] = {
            "all_signals": counts[name],
            "excluded": dict(skips[name]),
            "sample_start": sample[0],
            "sample_end": sample[-1],
            "session_count": len(sample),
            "tape": _tape(out, name + "_events", events[name]),
            **summarize(events[name], sample),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    sys.addaudithook(_no_network)
    started = time.monotonic()
    entries, calendar, reference = load_inputs()
    days = calendar[: calendar.index(VALIDATION.end) + 1]
    if len(days) != TRAIN.sessions + VALIDATION.sessions:
        raise ValueError("Unexpected research calendar")
    out = args.output
    frozen = protocol(reference)
    out.mkdir(parents=True, exist_ok=False)
    _write_new(out / "protocol.json", frozen)
    fingerprint = sha256((out / "protocol.json").read_bytes()).hexdigest()
    for stage in (execution, prediction):
        print(
            f"Starting {stage.__name__}: {len(entries)} instruments through {days[-1]}", flush=True
        )
        try:
            report = stage(out, entries, days)
            _write_new(out / (stage.__name__ + ".json"), {"protocol_sha256": fingerprint, **report})
        except Exception as exc:
            _write_new(out / "failure.json", {"stage": stage.__name__, "reason": str(exc)})
            raise
    usage = resource.getrusage(resource.RUSAGE_SELF)
    _write_new(
        out / "run.json",
        {
            "seconds": round(time.monotonic() - started, 2),
            "peak_rss_mib": round(
                usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 1
            ),
            "historical_bars": len(days) * 48 * len(entries),
            "protocol_sha256": fingerprint,
        },
    )
    print(f"Finished: {out}", flush=True)


if __name__ == "__main__":
    main()
