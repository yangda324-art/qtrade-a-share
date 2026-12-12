#!/usr/bin/env python3
"""One archived five-minute ETF BOS comparison, with fixed 2%/5% exits."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from datetime import date, datetime, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/research/baostock_etf_5m_20260105_20261120_v1"
FINGERPRINTS = (
    "scripts/run_etf_bos_volume.py",
    "src/qtrade/data/research_etf_minutes.py",
    "src/qtrade/execution/research_etf_fills.py",
    "src/qtrade/strategies/research_etf_bos.py",
    "src/qtrade/backtest/etf_bos.py",
    "src/qtrade/backtest/metrics.py",
    "tests/test_etf_bos_volume.py",
)
REFERENCES = {
    "rules_through_2026_07_05": "https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/c_20250612_10824490.shtml",
    "rules_from_2026_07_06": "https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml",
    "fund_close_auction_change": "https://www.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20260424_10816474.shtml",
    "etf_trading_lot_tick_and_t0": "https://etf.sse.com.cn/fund/quertion/",
    "etf_venue_fees": "https://www.sse.com.cn/services/tradingservice/charge/ssecharge/c/c_20251231_10803655.shtml",
    "etf_no_stock_stamp_duty": "https://etf.sse.com.cn/fund/learning/knowledge/c/5704298.shtml",
}


def _no_network(event: str, args: tuple) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname"}:
        raise RuntimeError("Network access is prohibited in this replay")


def _encode(value: object) -> str:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def _write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False, default=_encode)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="A new directory; never overwrite a run"
    )
    args = parser.parse_args()
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    sys.addaudithook(_no_network)

    from qtrade.backtest.etf_bos import (
        ENTRY_BUDGET,
        ENTRY_CUTOFF,
        INITIAL_CASH,
        PERIOD_ENDS,
        TIME_EXIT,
        replay,
        verify_daily_bands,
    )
    from qtrade.data.research_etf_minutes import ETF_TICK, load_etf_archive
    from qtrade.execution.research_etf_fills import (
        COMMISSION_MIN,
        COMMISSION_RATE,
        LOT,
        PRICE_LIMIT,
        SLIPPAGE,
        STOP,
        TARGET,
    )
    from qtrade.strategies.research_etf_bos import PIVOT_SIDE, scan_upward_bos

    started = time.monotonic()
    archive = load_etf_archive(INPUT)
    coverage = (
        archive.sessions[0].isoformat(),
        archive.sessions[-1].isoformat(),
        len(archive.sessions),
    )
    if coverage != ("2026-01-05", "2026-11-20", 213):
        raise ValueError(f"Unexpected fixed archive period: {coverage}")
    outside_point_bands = {}
    for symbol, bars in archive.bars.items():
        try:
            outside_point_bands[symbol] = verify_daily_bands(bars)
        except ValueError as error:
            raise ValueError(f"{symbol}: {error}") from error

    protocol = {
        "schema": "etf_bos_incremental_volume_5m_v1",
        "input": str(INPUT.relative_to(ROOT)),
        "input_hashes_sha256": archive.hashes,
        "code_hashes_sha256": {
            p: sha256((ROOT / p).read_bytes()).hexdigest() for p in FINGERPRINTS
        },
        "coverage": coverage,
        "symbols": list(archive.bars),
        "period_cutoffs_inclusive": PERIOD_ENDS,
        "mode": "one fixed, exploratory historical replay with chronological reporting; no fitting",
        "signals": {
            "pivot_bars_on_each_side": PIVOT_SIDE,
            "strict_pivots_only": True,
            "reset_swings_each_trading_date": True,
            "pivot_window_must_be_contiguous": True,
            "pivot_available_after_confirmation_bar": True,
            "require_two_rising_highs_and_two_rising_lows": True,
            "bos": "first upward close cross of the last preconfirmed high",
            "volume": "raw units V[t-2] < V[t-1] < V[t], three uninterrupted bars of same session",
        },
        "orders": {
            "buy": "next contiguous bar open only, with adverse slippage",
            "no_new_buy_at_or_after": ENTRY_CUTOFF.isoformat(),
            "stop_below_entry": STOP,
            "target_above_entry": TARGET,
            "time_exit_at_open": TIME_EXIT.isoformat(),
            "ambiguous_both_hit": "stop first if open between triggers; gap first otherwise",
            "limit_band": PRICE_LIMIT,
            "reference": "prior session last two bars' price extrema bound unknown official pre-close; no entry on first day",
            "limit_queue": "strict interior across all plausible bands; reject buys or defer exits, no fabricated flat close",
            "assumed_full_fills": "small orders only; no historical quote depth or tick queue",
            "t0": True,
        },
        "costs": {
            "assumed_commission_per_side_inclusive_of_venue": COMMISSION_RATE,
            "assumed_minimum_per_side_cny": COMMISSION_MIN,
            "assumed_slippage_and_spread_per_side": SLIPPAGE,
            "outward_tick_rounding_cny": ETF_TICK,
            "separate_stamp_duty": 0,
            "other_separate_stock_fees": 0,
        },
        "allocation": {
            "initial_cash_cny_per_symbol_per_arm": INITIAL_CASH,
            "all_in_order_cap_cny": ENTRY_BUDGET,
            "quantity_step": LOT,
            "max_fraction_of_signal_bar_volume": "0.01",
            "max_simultaneous_positions_per_arm": 1,
        },
        "quality": {
            "archived_amount_volume_check": archive.amount_quality,
            "amount_and_implied_vwap_used": False,
            "ohlcv_and_calendar_checked": True,
            "modeled_price_bands_consistent_with_bars": True,
            "days_incompatible_with_last_close_point_proxy": outside_point_bands,
        },
        "references": REFERENCES,
        "workers": 1,
        "numeric_threads": 1,
        "network_calls": 0,
        "llm_calls": 0,
        "parameter_search": False,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    _write_new(args.output / "protocol.json", protocol)
    results = {}
    try:
        for symbol, bars in archive.bars.items():
            signals = scan_upward_bos(bars)
            results[symbol] = {}
            for arm, filtered in (("bos_only", False), ("bos_increasing_volume", True)):
                result = replay(bars, signals, require_increasing=filtered)
                _write_new(args.output / f"{symbol}-{arm}.json", result)
                results[symbol][arm] = result["summary"]
    except (ValueError, ArithmeticError) as error:
        _write_new(args.output / "failure.json", {"status": "stopped", "reason": str(error)})
        raise

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_rows": sum(len(bars) for bars in archive.bars.values()),
        "protocol_sha256": sha256((args.output / "protocol.json").read_bytes()).hexdigest(),
        "results": results,
        "seconds": round(time.monotonic() - started, 3),
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        ),
    }
    _write_new(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False, default=_encode))


if __name__ == "__main__":
    main()
