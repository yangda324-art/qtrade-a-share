"""Run the fixed 35-ETF BOS exit grid, with chronological promotion and no network."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from scripts import run_etf_bos_cohort as cohort
from scripts import run_etf_bos_current_costs as costs
from scripts.collect_etf_t0_cohort import _reference_calendar
from scripts.run_etf_bos_volume import ROOT, _no_network, _write_new

if TYPE_CHECKING:
    from qtrade.data.research_etf_minutes import EtfBar
    from qtrade.strategies.research_etf_bos import BosSignal

INVENTORY = cohort.INVENTORY.with_name(cohort.INVENTORY.name.replace("round6", "round7"))
COST_REFERENCE = cohort.DATA / "etf_bos_34_cohort_340w_current_costs_v2"
TOTAL_CASH = 35 * cohort.PER_ETF_CASH
MAX_REPLAYS = 21


@dataclass(frozen=True)
class ExitPair:
    stop: Decimal
    target: Decimal

    @property
    def key(self) -> str:
        return f"sl{int(self.stop * 10000):03}_tp{int(self.target * 10000):03}"


BASELINE = ExitPair(Decimal("0.005"), Decimal("0.01"))
GRID = tuple(
    ExitPair(Decimal(stop), Decimal(target))
    for stop in ("0.003", "0.005", "0.0075", "0.010")
    for target in ("0.005", "0.0075", "0.010", "0.015")
)


@dataclass(frozen=True)
class Window:
    name: str
    start: str
    end: str
    sessions: int

    def bounds(self, days: tuple[str, ...], bars_per_day: int) -> tuple[int, int]:
        lo, hi = days.index(self.start), days.index(self.end) + 1
        if hi - lo != self.sessions:
            raise ValueError(f"{self.name}: unexpected reference calendar")
        return lo * bars_per_day, hi * bars_per_day


TRAIN = Window("train", "2026-01-05", "2026-06-30", 116)
VALIDATION = Window("validation", "2026-07-01", "2026-08-31", 44)
REVIEW = Window("review", "2026-09-01", "2026-11-20", 53)
WINDOWS = (TRAIN, VALIDATION, REVIEW)


def load_inputs() -> tuple[list[dict], tuple[str, ...], dict]:
    prior, prior_hash = costs._load_reference()
    cost_file = COST_REFERENCE / "protocol.json"
    cost_raw = cost_file.read_bytes()
    cost_protocol = json.loads(cost_raw)
    cost_hash = sha256(cost_raw).hexdigest()
    old_raw, raw = cohort.INVENTORY.read_bytes(), INVENTORY.read_bytes()
    old, inventory = json.loads(old_raw), json.loads(raw)
    old_entries = cohort.select_strict(old)
    entries = [row for row in inventory["archives"] if row["amount_volume_warning"] is False]
    days, calendar_hash = _reference_calendar()
    expected_costs = {
        "commission_per_side": str(costs.COMMISSION),
        "min_commission": "5.00",
        "slippage_and_spread_charge_per_side": str(costs.SLIPPAGE),
        "other_separate_costs": 0,
    }
    if (
        cost_protocol["schema"] != "etf_bos_34_cohort_340w_current_costs_v2"
        or json.loads((COST_REFERENCE / "summary.json").read_bytes())["protocol_sha256"]
        != cost_hash
        or cost_protocol["reference_1445_protocol_sha256"] != prior_hash
        or cost_protocol["runner_sha256"] != sha256(Path(costs.__file__).read_bytes()).hexdigest()
        or cost_protocol["costs"] != expected_costs
        or cost_protocol["pivot_side"] != cohort.PIVOT_SIDE
        or cost_protocol["entry_cutoff"] != prior["entry_cutoff"]
        or cost_protocol["time_exit_at_open"] != prior["time_exit_at_open"]
        or cost_protocol["volume_filter"][cohort.ARMS[0]] is not None
        or (
            Decimal(cost_protocol["exits"]["stop_fraction"]),
            Decimal(cost_protocol["exits"]["target_fraction"]),
        )
        != (BASELINE.stop, BASELINE.target)
        or (BASELINE.stop, BASELINE.target) != (cohort.STOP, cohort.TARGET)
        or Decimal(cost_protocol["capital"]["per_etf_isolated_initial_cash"]) != cohort.PER_ETF_CASH
        or Decimal(cost_protocol["capital"]["all_in_entry_cap"]) != cohort.ENTRY_CAP
        or sha256(old_raw).hexdigest() != prior["inventory_sha256"]
        or calendar_hash != prior["calendar_reference_sha256"]
        or {row["symbol"]: row["sha256"] for row in old_entries} != prior["input_sha256"]
        or old["schema"] != inventory["schema"]
        or old["scope"] != inventory["scope"]
        or inventory["previous_inventory_sha256"] != prior["inventory_sha256"]
        or len(entries) != 35
        or inventory["strict_no_amount_volume_warning"] != 35
        or entries[:-1] != old_entries
        or [row["symbol"] for row in entries] != inventory["strict_symbols"]
        or len({row["benchmark"] for row in entries}) != 35
        or entries[-1]["symbol"] != "159316.SZ"
        or entries[-1]["sha256"]
        != "e8c06bef0c3391363224168ef602de9e75c143aff3909cae8e12c2975a7dc70a"
        or entries[-1]["bars"] != 10224
    ):
        raise ValueError("The pinned 35-ETF cohort, calendar, or BOS reference changed")
    return (
        entries,
        days,
        {
            "inventory": str(INVENTORY.relative_to(ROOT)),
            "inventory_sha256": sha256(raw).hexdigest(),
            "calendar_sha256": calendar_hash,
            "reference": str(cost_file.relative_to(ROOT)),
            "reference_sha256": cost_hash,
            "source_sha256": prior["engine_code_hashes_sha256"],
            "symbols": {row["symbol"]: row["sha256"] for row in entries},
            "costs": expected_costs,
            "capital": {**cost_protocol["capital"], "total_per_arm": TOTAL_CASH},
            "pivot_side": cohort.PIVOT_SIDE,
            "entry": cost_protocol["entry"],
            "entry_cutoff": cost_protocol["entry_cutoff"],
            "time_exit_at_open": cost_protocol["time_exit_at_open"],
            "price_band_proxy": cost_protocol["price_band_proxy"],
            "exits_except_thresholds": {
                key: cost_protocol["exits"][key] for key in ("basis", "timing_and_limits")
            },
        },
    )


def replay_pair(
    bars: tuple[EtfBar, ...],
    warmup: tuple[EtfBar, ...],
    signals: tuple[BosSignal, ...],
    pair: ExitPair,
) -> dict:
    if warmup and (len(warmup) != 2 or warmup[-1].end.date() >= bars[0].end.date()):
        raise ValueError("Warmup must be the two preceding session bars only")
    if any(not (bars[0].end <= s.confirmed_at <= bars[-1].end) for s in signals):
        raise ValueError("BOS signal outside the evaluation window")
    with patch.multiple(cohort, STOP=pair.stop, TARGET=pair.target):
        ledger = costs.replay_arm((*warmup, *bars), signals, cohort.ARMS[0])
    if warmup:
        prior_cash = ledger["equity"][1]
        if prior_cash != (warmup[-1].end, cohort.PER_ETF_CASH):
            raise ValueError("Prior session warmup changed the evaluation account")
        initial_at = datetime.combine(
            bars[0].end.date() - timedelta(days=1),
            datetime.min.time(),
            bars[0].end.tzinfo,
        )
        ledger["equity"] = [(initial_at, cohort.PER_ETF_CASH), *ledger["equity"][2:]]
    return ledger


def evaluate_window(
    window: Window,
    pairs: tuple[ExitPair, ...],
    entries: list[dict],
    days: tuple[str, ...],
    times: tuple[datetime, ...],
) -> dict:
    from qtrade.backtest.etf_bos import verify_daily_bands
    from qtrade.data.research_etf_minutes import BAR_ENDS
    from qtrade.strategies.research_etf_bos import scan_upward_bos

    lo, hi = window.bounds(days, len(BAR_ENDS))
    baskets = {pair.key: cohort.Basket(times[lo:hi]) for pair in pairs}
    by_symbol: dict[str, dict] = {pair.key: {} for pair in pairs}
    results = {}
    proxy_exceptions = {}
    for index, row in enumerate(entries, 1):
        symbol = row["symbol"]
        whole = cohort.load_bars(row, days, times)
        warmup, bars = whole[max(0, lo - 2) : lo], whole[lo:hi]
        del whole
        if differences := verify_daily_bands((*warmup, *bars)):
            proxy_exceptions[symbol] = differences
        signals = scan_upward_bos(bars, pivot_side=cohort.PIVOT_SIDE)
        for pair in pairs:
            key = pair.key
            if key not in baskets:
                continue
            try:
                ledger = replay_pair(bars, warmup, signals, pair)
            except ValueError as exc:
                if not str(exc).endswith("no overnight fill assumed"):
                    raise
                results[key] = {"status": "invalid", "symbol": symbol, "reason": str(exc)}
                del baskets[key], by_symbol[key]
                continue
            baskets[key].add(bars, ledger)
            s = ledger["summary"]
            by_symbol[key][symbol] = {
                **{name: s[name] for name in cohort.PNL_KEYS},
                "trades": len(ledger["trades"]),
                "exit_counts": s["exit_counts"],
                "stop_first_count": s["stop_first_count"],
                "deferred_sell_bars": s["deferred_sell_bars"],
            }
        if index % 7 == 0 or index == len(entries):
            print(f"{window.name}: {index}/{len(entries)} ETFs", flush=True)
    for key, basket in baskets.items():
        if basket.initial != TOTAL_CASH or len(by_symbol[key]) != 35:
            raise ValueError(f"{key}: incomplete 35-ETF replay")
        results[key] = {"status": "ok", "portfolio": basket.report(), "by_symbol": by_symbol[key]}
    return {"results": results, "point_close_proxy_mismatch_days": proxy_exceptions}


def rank(pairs: tuple[ExitPair, ...], results: dict) -> list[ExitPair]:
    def key(pair: ExitPair) -> tuple[Decimal, float, str]:
        p = results[pair.key]["portfolio"]
        return -p["net_pnl"], -p["metrics"]["max_drawdown"], pair.key

    return sorted((p for p in pairs if results[p.key]["status"] == "ok"), key=key)


def qualified(candidate: dict, baseline: dict) -> bool:
    return candidate["status"] == baseline["status"] == "ok" and candidate["portfolio"][
        "net_pnl"
    ] > max(Decimal(0), baseline["portfolio"]["net_pnl"])


def search(evaluate: Callable[[Window, tuple[ExitPair, ...]], dict]) -> dict:
    training = rank(GRID, evaluate(TRAIN, GRID))
    result: dict[str, Any] = {
        "training_rank": [p.key for p in training],
        "training_best": training[0].key if training else None,
        "validation_passed": [],
        "selected_for_review": None,
        "retained": None,
        "decision": "no_valid_training_replay",
    }
    if not training:
        return result
    candidates = tuple(dict.fromkeys((*training[:2], BASELINE)))
    validation = evaluate(VALIDATION, candidates)
    passed = [
        p
        for p in rank(candidates, validation)
        if p != BASELINE and qualified(validation[p.key], validation[BASELINE.key])
    ]
    result.update(validation_passed=[p.key for p in passed], decision="validation_not_passed")
    if passed:
        winner = passed[0]
        result["selected_for_review"] = winner.key
        review = evaluate(REVIEW, (winner, BASELINE))
        if qualified(review[winner.key], review[BASELINE.key]):
            result.update(retained=winner.key, decision="retained_for_research")
        else:
            result["decision"] = "review_not_passed"
    return result


def main() -> None:
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Must not already exist")
    args = parser.parse_args()
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (150, 150))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    sys.addaudithook(_no_network)

    from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI

    started = time.monotonic()
    entries, days, reference = load_inputs()
    times = tuple(
        datetime.combine(date.fromisoformat(day), clock, SHANGHAI)
        for day in days
        for clock in BAR_ENDS
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        **reference,
        "schema": "etf_bos_35_exit_grid_v1",
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "arm": cohort.ARMS[0],
        "volume_filter": None,
        "baseline": BASELINE.key,
        "windows": [asdict(window) for window in WINDOWS],
        "grid": {pair.key: asdict(pair) for pair in GRID},
        "max_segment_replays": MAX_REPLAYS,
        "ranking": "net P&L descending, daily drawdown magnitude ascending, pair key ascending",
        "validation": "top two valid train pairs plus baseline, deduplicated; no third pair",
        "review": "best qualifying validation pair and baseline; no substitution after review",
        "gate": "both ledgers valid, candidate after-cost P&L positive and above same-window baseline",
        "boundary": "fresh independent cash accounts; previous session last two bars for band only",
        "prior_research_exposure": "window dates have been used in prior ETF studies",
        "research_only": True,
        "network_calls": 0,
        "llm_calls": 0,
        "numeric_threads": 1,
    }
    _write_new(out / "protocol.json", protocol)
    token = sha256((out / "protocol.json").read_bytes()).hexdigest()
    launches: dict[str, list[str]] = {}
    completed = []

    def evaluate(window: Window, pairs: tuple[ExitPair, ...]) -> dict:
        if window.name in launches or sum(map(len, launches.values())) + len(pairs) > MAX_REPLAYS:
            raise ValueError("Replay budget exceeded or a stage was already launched")
        launches[window.name] = [p.key for p in pairs]
        _write_new(
            out / f"{window.name}_launch.json",
            {
                "protocol_sha256": token,
                "pairs": launches[window.name],
            },
        )
        print(f"{window.name}: starting {len(pairs)} portfolio replays", flush=True)
        report = evaluate_window(window, pairs, entries, days, times)
        _write_new(out / f"{window.name}.json", {"protocol_sha256": token, **report})
        completed.append(window.name)
        return report["results"]

    try:
        decision = search(evaluate)
    except (ArithmeticError, KeyError, OSError, RuntimeError, ValueError) as exc:
        _write_new(
            out / "failure.json",
            {
                "protocol_sha256": token,
                "reason": str(exc),
                "launched": launches,
                "completed": completed,
            },
        )
        raise
    summary = {
        **decision,
        "protocol_sha256": token,
        "launched": launches,
        "completed": completed,
        "segment_replays_used": sum(map(len, launches.values())),
        "segment_replays_limit": MAX_REPLAYS,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "completed_at_utc": datetime.now(timezone.utc),
    }
    _write_new(out / "summary.json", summary)
    print(json.dumps(summary, default=str), flush=True)


if __name__ == "__main__":
    main()
