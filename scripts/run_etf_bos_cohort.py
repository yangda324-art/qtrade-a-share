"""Run the frozen five-minute ETF BOS comparison on 34 cash-isolated accounts."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from scripts.collect_etf_t0_cohort import _archive_payload, _reference_calendar, audit_rows
from scripts.run_etf_bos_volume import ROOT, _encode, _no_network, _write_new

if TYPE_CHECKING:
    from qtrade.data.research_etf_minutes import EtfBar
    from qtrade.strategies.research_etf_bos import BosSignal

DATA = ROOT / "data/research"
INVENTORY = DATA / "baostock_etf_5m_t0_20260105_20261120_inventory_20261124_round6.json"
BASELINE = DATA / "etf_bos_volume_5m_pivot1_breakout_lower_v5/protocol.json"
EXPECTED_COUNT = 34
EXPECTED_COVERAGE = ("2026-01-05", "2026-11-20", 213)
PER_ETF_CASH = Decimal("100000")
ENTRY_CAP = PER_ETF_CASH
STOP = Decimal("0.005")
TARGET = Decimal("0.01")
PIVOT_SIDE = 1
ARMS = ("bos_only", "bos_breakout_lower_volume")
PNL_KEYS = ("gross_reference_pnl", "fees", "modeled_slippage", "net_pnl")
ZERO = Decimal(0)
SIGNAL_VOLUME_CAP = Decimal("0.01")


def select_strict(inventory: dict[str, Any]) -> list[dict[str, Any]]:
    """Exclude the reference-only gold archive and require the exact frozen cohort."""
    scope = inventory["scope"]
    entries = [row for row in inventory["archives"] if row["amount_volume_warning"] is False]
    if (
        inventory["schema"] != "etf_t0_minute_archive_inventory_v1"
        or inventory["strict_no_amount_volume_warning"] != EXPECTED_COUNT
        or (scope["start_date"], scope["end_date"], scope["expected_sessions"]) != EXPECTED_COVERAGE
        or (scope["provider"], scope["frequency"], scope["adjustflag"], scope["timezone"])
        != ("BaoStock", "5min", "3", "Asia/Shanghai")
        or scope["expected_bars_per_session"] != 48
        or scope["expected_bars_per_etf"] != 10224
        or len(entries) != EXPECTED_COUNT
        or len({x["symbol"] for x in entries}) != EXPECTED_COUNT
        or len({x["benchmark"] for x in entries}) != EXPECTED_COUNT
        or [x["symbol"] for x in entries] != inventory["strict_symbols"]
        or any(x["bars"] != scope["expected_bars_per_etf"] for x in entries)
    ):
        raise ValueError("Expected the same 34 strict BaoStock ETF archives")
    return entries


def load_bars(
    entry: dict[str, Any], sessions: tuple[str, ...], times: tuple[datetime, ...]
) -> tuple[EtfBar, ...]:
    from qtrade.data.research_etf_minutes import EtfBar

    symbol = entry["symbol"]
    source = (ROOT / entry["file"]).resolve()
    if not source.is_relative_to(DATA) or source.name != f"{symbol}.json.gz":
        raise ValueError(f"{symbol}: invalid archive path")
    blob = source.read_bytes()
    if len(blob) != entry["bytes"] or sha256(blob).hexdigest() != entry["sha256"]:
        raise ValueError(f"{symbol}: archive fingerprint changed")
    payload = json.loads(gzip.decompress(blob))
    rows = payload["rows"]
    expected = _archive_payload(symbol, rows)
    if symbol == "513130.SH":
        expected.update(start_date=sessions[0], end_date=sessions[-1])
    if (
        payload != expected
        or len(rows) != entry["bars"]
        or len(times) != len(rows)
        or not audit_rows(rows, symbol, sessions)["passes"]
    ):
        raise ValueError(f"{symbol}: strict minute audit failed")
    return tuple(
        EtfBar(at, Decimal(row[3]), Decimal(row[4]), Decimal(row[5]), Decimal(row[6]), int(row[7]))
        for at, row in zip(times, rows, strict=True)
    )


def run_arm(bars: tuple[EtfBar, ...], signals: tuple[BosSignal, ...], arm: str) -> dict[str, Any]:
    from qtrade.backtest import etf_bos

    if arm not in ARMS or etf_bos.INITIAL_CASH != PER_ETF_CASH:
        raise ValueError("Unexpected BOS arm or per-symbol initial cash")
    chosen = (
        signals
        if arm == ARMS[0]
        else tuple(signal for signal in signals if signal.volumes[2] < signal.volumes[1])
    )
    terms = etf_bos.ReplayTerms(stop=STOP, target=TARGET, slippage_as_charge=True)
    # Limit the override to this single-worker research process; the frozen v5 code stays intact.
    with patch.object(etf_bos, "ENTRY_BUDGET", ENTRY_CAP):
        return etf_bos.replay(bars, chosen, require_increasing=False, terms=terms)


@dataclass
class FillVolumeAudit:
    above_one_pct: int = 0
    above_five_pct: int = 0
    above_entire_bar: int = 0
    max_fraction: Decimal = ZERO

    def observe(self, quantity: int, bar_volume: int) -> None:
        fraction = Decimal(quantity) / bar_volume
        self.above_one_pct += fraction > Decimal("0.01")
        self.above_five_pct += fraction > Decimal("0.05")
        self.above_entire_bar += fraction > 1
        self.max_fraction = max(self.max_fraction, fraction)

    def merge(self, other: FillVolumeAudit) -> None:
        self.above_one_pct += other.above_one_pct
        self.above_five_pct += other.above_five_pct
        self.above_entire_bar += other.above_entire_bar
        self.max_fraction = max(self.max_fraction, other.max_fraction)


def replay_marks(
    bars: tuple[EtfBar, ...], ledger: dict[str, Any]
) -> tuple[list[Decimal], list[Decimal], dict[str, FillVolumeAudit]]:
    """Reconcile subaccount fills and recover portfolio marks without using future volume for sizing."""
    entries = {trade["entry_at"]: trade for trade in ledger["trades"]}
    exits = {trade["exit_bar_end"]: trade for trade in ledger["trades"]}
    if len(entries) != len(ledger["trades"]) or len(exits) != len(entries):
        raise ValueError("Duplicate entry or exit in a single ETF ledger")
    start, *daily = ledger["equity"]
    if start[1] != PER_ETF_CASH or len(daily) != len({bar.end.date() for bar in bars}):
        raise ValueError("Unexpected subaccount funding or calendar")
    cash = start[1]
    close_cash = dict(daily)
    marks, market_values = [], []
    audits = {side: FillVolumeAudit() for side in ("buy", "sell")}
    held = None
    for bar in bars:
        if (opened := entries.pop(bar.start, None)) is not None:
            buy = opened["entry"]
            cost = buy["price"] * buy["quantity"] + buy["fee"] + buy["slippage_charge"]
            if (
                held is not None
                or cost > min(cash, ENTRY_CAP)
                or buy["quantity"] > SIGNAL_VOLUME_CAP * opened["signal"]["volumes"][-1]
                or opened["entry_at"].date() != opened["exit_bar_end"].date()
            ):
                raise ValueError(
                    "Entry violates account isolation, budget, T+0, or prior-volume cap"
                )
            cash -= cost
            held = opened
            audits["buy"].observe(buy["quantity"], bar.volume)
        if (closed := exits.pop(bar.end, None)) is not None:
            if held is not closed or closed["exit"]["quantity"] != closed["entry"]["quantity"]:
                raise ValueError("Unmatched ETF exit")
            sell = closed["exit"]
            cash += sell["price"] * sell["quantity"] - sell["fee"] - sell["slippage_charge"]
            audits["sell"].observe(sell["quantity"], bar.volume)
            held = None
        value = bar.close * held["entry"]["quantity"] if held is not None else ZERO
        market_values.append(value)
        marks.append(cash + value)
        if bar.end in close_cash and (held is not None or cash != close_cash.pop(bar.end)):
            raise ValueError("Reconstructed subaccount cash does not reconcile at the close")
    if entries or exits or close_cash or held is not None:
        raise ValueError("Unreconciled intraday marks or trades")
    return marks, market_values, audits


@dataclass
class Basket:
    times: tuple[datetime, ...]
    marks: list[Decimal] = field(init=False)
    positions: list[Decimal] = field(init=False)
    initial: Decimal = ZERO
    sums: dict[str, Decimal] = field(default_factory=lambda: dict.fromkeys(PNL_KEYS, ZERO))
    exits: Counter[str] = field(default_factory=Counter)
    skips: Counter[str] = field(default_factory=Counter)
    volume_checks: dict[str, FillVolumeAudit] = field(
        default_factory=lambda: {side: FillVolumeAudit() for side in ("buy", "sell")}
    )
    trades: list[dict[str, Any]] = field(default_factory=list)
    order_notionals: list[Decimal] = field(default_factory=list)
    notional: Decimal = ZERO
    gross_profitable_asset_count: int = 0
    traded_asset_count: int = 0
    profitable_asset_count: int = 0
    selected: int = 0

    def __post_init__(self) -> None:
        self.marks = [ZERO] * len(self.times)
        self.positions = [ZERO] * len(self.times)

    def add(self, bars: tuple[EtfBar, ...], ledger: dict[str, Any]) -> None:
        if tuple(bar.end for bar in bars) != self.times:
            raise ValueError("Cannot combine ETF ledgers on different minute grids")
        marks, positions, audits = replay_marks(bars, ledger)
        self.marks = [total + value for total, value in zip(self.marks, marks, strict=True)]
        self.positions = [
            total + value for total, value in zip(self.positions, positions, strict=True)
        ]
        self.initial += ledger["equity"][0][1]
        summary = ledger["summary"]
        for key in PNL_KEYS:
            self.sums[key] += summary[key]
        self.exits.update(summary["exit_counts"])
        self.skips.update(summary["skip_counts"])
        for side, audit in audits.items():
            self.volume_checks[side].merge(audit)
        self.selected += summary["selected_signals"]
        self.traded_asset_count += bool(ledger["trades"])
        self.gross_profitable_asset_count += summary["gross_reference_pnl"] > ZERO
        self.profitable_asset_count += summary["net_pnl"] > ZERO
        for trade in ledger["trades"]:
            self.trades.append({"entry_at": trade["entry_at"], "net_pnl": trade["net_pnl"]})
            self.order_notionals.append(trade["entry"]["price"] * trade["entry"]["quantity"])
            self.notional += sum(
                trade[side]["price"] * trade[side]["quantity"] for side in ("entry", "exit")
            )

    def report(self) -> dict[str, Any]:
        from qtrade.backtest.etf_bos import _periods
        from qtrade.backtest.metrics import compute_metrics
        from qtrade.data.research_etf_minutes import SHANGHAI

        initial_at = datetime.combine(
            self.times[0].date() - timedelta(days=1), datetime.min.time(), SHANGHAI
        )
        curve = [(initial_at, self.initial)]
        for i, at in enumerate(self.times):
            if i + 1 == len(self.times) or self.times[i + 1].date() != at.date():
                curve.append((at, self.marks[i]))
        friction = self.sums["fees"] + self.sums["modeled_slippage"]
        if (
            self.sums["gross_reference_pnl"] - friction != self.sums["net_pnl"]
            or curve[-1][1] != self.initial + self.sums["net_pnl"]
            or self.selected != len(self.trades) + sum(self.skips.values())
        ):
            raise ValueError("Portfolio accounting or signal-count reconciliation failed")
        peak, drawdown = self.initial, ZERO
        for mark in self.marks:
            peak = max(peak, mark)
            drawdown = min(drawdown, mark / peak - 1)
        metrics = compute_metrics(
            curve,
            trade_pnls=[float(trade["net_pnl"]) for trade in self.trades],
            fill_count=2 * len(self.trades),
            traded_notional=float(self.notional),
            exposures=[
                float(value / mark) for value, mark in zip(self.positions, self.marks, strict=True)
            ],
            risk_free=0.0,
        )
        return {
            **self.sums,
            "total_friction": friction,
            "initial_cash": self.initial,
            "final_cash": curve[-1][1],
            "net_return": self.sums["net_pnl"] / self.initial,
            "gross_return_on_initial": self.sums["gross_reference_pnl"] / self.initial,
            "metrics": asdict(metrics),
            "intraday_drawdown_at_5m_close": drawdown,
            "traded_sessions": len({trade["entry_at"].date() for trade in self.trades}),
            "traded_asset_count": self.traded_asset_count,
            "gross_profitable_asset_count": self.gross_profitable_asset_count,
            "net_profitable_asset_count": self.profitable_asset_count,
            "selected_signals": self.selected,
            "skip_counts": dict(self.skips),
            "exit_counts": dict(self.exits),
            "mean_net_pnl_per_trade": self.sums["net_pnl"] / len(self.trades)
            if self.trades
            else None,
            "mean_entry_notional": sum(self.order_notionals, ZERO) / len(self.trades)
            if self.trades
            else None,
            "max_entry_notional": max(self.order_notionals, default=ZERO),
            "fill_volume_checks_ex_post": {
                side: asdict(audit) for side, audit in self.volume_checks.items()
            },
            "daily_equity": curve,
            "periods": _periods(curve, self.trades),
        }


def main() -> None:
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
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    sys.addaudithook(_no_network)

    from qtrade.backtest.etf_bos import ENTRY_CUTOFF, TIME_EXIT, verify_daily_bands
    from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
    from qtrade.execution.research_etf_fills import (
        COMMISSION_MIN,
        COMMISSION_RATE,
        LOT,
        PRICE_LIMIT,
        SLIPPAGE,
    )
    from qtrade.strategies.research_etf_bos import scan_upward_bos

    started = time.monotonic()
    raw_baseline = BASELINE.read_bytes()
    baseline = json.loads(raw_baseline)
    exits = baseline["preserved_exit_rules"]
    if (
        baseline["schema"] != "etf_bos_breakout_lower_volume_v5"
        or tuple(baseline["coverage"]) != EXPECTED_COVERAGE
        or baseline["pivot_bars_per_side"] != PIVOT_SIDE
        or Decimal(exits["stop_fraction"]) != STOP
        or Decimal(exits["target_fraction"]) != TARGET
        or Decimal(baseline["preserved_slippage_per_side"]) != SLIPPAGE
        or baseline["only_strategy_change"]["volume"]["after"] != "V[t] < V[t-1]"
    ):
        raise ValueError("Prior BOS rules are not the expected frozen baseline")
    for path, digest in baseline["code_hashes_sha256"].items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen engine source changed: {path}")

    raw_inventory = INVENTORY.read_bytes()
    entries = select_strict(json.loads(raw_inventory))
    sessions, calendar_sha = _reference_calendar()
    times = tuple(
        datetime.combine(date.fromisoformat(day), clock, SHANGHAI)
        for day in sessions
        for clock in BAR_ENDS
    )
    protocol = {
        "schema": "etf_bos_34_cohort_340w_v1",
        "inventory": str(INVENTORY.relative_to(ROOT)),
        "inventory_sha256": sha256(raw_inventory).hexdigest(),
        "calendar_reference_sha256": calendar_sha,
        "baseline": str(BASELINE.relative_to(ROOT)),
        "baseline_sha256": sha256(raw_baseline).hexdigest(),
        "engine_code_hashes_sha256": baseline["code_hashes_sha256"],
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "coverage": EXPECTED_COVERAGE,
        "input_sha256": {x["symbol"]: x["sha256"] for x in entries},
        "arms": ARMS,
        "volume_filter": {ARMS[0]: None, ARMS[1]: "V[t] < V[t-1]"},
        "pivot_side": PIVOT_SIDE,
        "entry": "next contiguous bar open; one position per ETF; no overnight",
        "entry_cutoff": ENTRY_CUTOFF.isoformat(),
        "time_exit_at_open": TIME_EXIT.isoformat(),
        "exits": exits,
        "price_band_proxy": {
            "fraction": PRICE_LIMIT,
            "reference": "frozen v5 prior-session last-two-bar price envelope",
            "note": "a conservative proxy checked against each minute archive; not exchange preclose",
        },
        "capital": {
            "total_per_arm": EXPECTED_COUNT * PER_ETF_CASH,
            "per_etf_isolated_initial_cash": PER_ETF_CASH,
            "all_in_entry_cap": ENTRY_CAP,
            "per_etf_reinvestment_subject_to_entry_cap": True,
            "max_fraction_of_signal_bar_volume": SIGNAL_VOLUME_CAP,
            "unit_lot": LOT,
        },
        "costs": {
            "commission_per_side": COMMISSION_RATE,
            "min_commission": COMMISSION_MIN,
            "slippage_and_spread_charge_per_side": SLIPPAGE,
            "other_separate_costs": 0,
        },
        "fill_assumption": "no order-book or partial-fill data; compare filled units with realized bar volume only after replay",
        "research_only": True,
        "historical_replay_rounds": 1,
        "numeric_threads": 1,
        "network_calls": 0,
        "llm_calls": 0,
        "parameter_search": False,
    }

    args.output.mkdir(parents=True, exist_ok=False)
    _write_new(args.output / "protocol.json", protocol)
    portfolios = {arm: Basket(times) for arm in ARMS}
    results = {}
    proxy_differences = {}
    symbol = None
    try:
        for i, entry in enumerate(entries, 1):
            symbol = entry["symbol"]
            bars = load_bars(entry, sessions, times)
            if differences := verify_daily_bands(bars):
                proxy_differences[symbol] = differences
            signals = scan_upward_bos(bars, pivot_side=PIVOT_SIDE)
            row = {"name": entry["name"], "group": entry["group"], "benchmark": entry["benchmark"]}
            for arm, portfolio in portfolios.items():
                result = run_arm(bars, signals, arm)
                portfolio.add(bars, result)
                _write_new(args.output / f"{symbol}-{arm}.json", result)
                row[arm] = result["summary"]
            results[symbol] = row
            print(f"{i}/{EXPECTED_COUNT} {symbol}: {len(signals)} BOS signals", flush=True)
        portfolio_summary = {arm: portfolio.report() for arm, portfolio in portfolios.items()}
    except (ArithmeticError, ValueError, KeyError, OSError) as exc:
        _write_new(
            args.output / "failure.json",
            {"status": "stopped", "reason": str(exc), "symbol": symbol},
        )
        raise

    summary = {
        "created_at_utc": datetime.now(timezone.utc),
        "protocol_sha256": sha256((args.output / "protocol.json").read_bytes()).hexdigest(),
        "archive_rows": len(times) * len(entries),
        "portfolio": portfolio_summary,
        "by_symbol": results,
        "point_close_proxy_mismatch_days": proxy_differences,
        "seconds": round(time.monotonic() - started, 3),
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        ),
    }
    _write_new(args.output / "summary.json", summary)
    print(
        json.dumps(
            {
                arm: {"net_pnl": result["net_pnl"], "trades": result["metrics"]["n_trades"]}
                for arm, result in portfolio_summary.items()
            },
            default=_encode,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
