"""Replay the frozen 34-ETF BOS study with the current research cost defaults."""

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
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from scripts import run_etf_bos_cohort as cohort
from scripts.collect_etf_t0_cohort import _reference_calendar
from scripts.run_etf_bos_volume import ROOT, _encode, _no_network, _write_new

if TYPE_CHECKING:
    from qtrade.data.research_etf_minutes import EtfBar
    from qtrade.strategies.research_etf_bos import BosSignal

COMMISSION = Decimal("0.0001")
SLIPPAGE = Decimal("0.00015")
REFERENCE = cohort.DATA / "etf_bos_34_cohort_340w_v1"


def replay_arm(
    bars: tuple[EtfBar, ...], signals: tuple[BosSignal, ...], arm: str
) -> dict[str, Any]:
    """Override frictions within this offline replay, including position sizing."""
    from qtrade.execution import research_etf_fills

    # The earlier research runners pin the original engine and fee module by hash.
    with patch.multiple(research_etf_fills, COMMISSION_RATE=COMMISSION, SLIPPAGE=SLIPPAGE):
        return cohort.run_arm(bars, signals, arm)


def _load_reference() -> tuple[dict[str, Any], str]:
    from qtrade.backtest import etf_bos
    from qtrade.execution import research_etf_fills

    raw = (REFERENCE / "protocol.json").read_bytes()
    digest = sha256(raw).hexdigest()
    protocol = json.loads(raw)
    report = json.loads((REFERENCE / "summary.json").read_bytes())
    if (
        protocol["schema"] != "etf_bos_34_cohort_340w_v1"
        or report["protocol_sha256"] != digest
        or protocol["runner_sha256"] != sha256(Path(cohort.__file__).read_bytes()).hexdigest()
        or tuple(protocol["arms"]) != cohort.ARMS
        or tuple(protocol["coverage"]) != cohort.EXPECTED_COVERAGE
        or protocol["entry_cutoff"] != "14:45:00"
        or etf_bos.ENTRY_CUTOFF.isoformat() != protocol["entry_cutoff"]
        or etf_bos.TIME_EXIT.isoformat() != protocol["time_exit_at_open"]
        or Decimal(protocol["costs"]["min_commission"]) != research_etf_fills.COMMISSION_MIN
    ):
        raise ValueError("The original 14:45 replay or its rules changed")
    for name, expected in protocol["engine_code_hashes_sha256"].items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen engine source changed: {name}")
    return protocol, digest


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

    from qtrade.backtest.etf_bos import verify_daily_bands
    from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
    from qtrade.strategies.research_etf_bos import scan_upward_bos

    started = time.monotonic()
    reference, reference_hash = _load_reference()
    raw_inventory = cohort.INVENTORY.read_bytes()
    entries = cohort.select_strict(json.loads(raw_inventory))
    sessions, calendar_hash = _reference_calendar()
    if (
        sha256(raw_inventory).hexdigest() != reference["inventory_sha256"]
        or calendar_hash != reference["calendar_reference_sha256"]
        or {row["symbol"]: row["sha256"] for row in entries} != reference["input_sha256"]
    ):
        raise ValueError("The original 34-ETF inputs changed")

    times = tuple(
        datetime.combine(date.fromisoformat(day), clock, SHANGHAI)
        for day in sessions
        for clock in BAR_ENDS
    )
    protocol = {
        **reference,
        "schema": "etf_bos_34_cohort_340w_current_costs_v2",
        "reference_1445_protocol": str((REFERENCE / "protocol.json").relative_to(ROOT)),
        "reference_1445_protocol_sha256": reference_hash,
        "cohort_runner_sha256": reference["runner_sha256"],
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "costs": {
            **reference["costs"],
            "commission_per_side": COMMISSION,
            "slippage_and_spread_charge_per_side": SLIPPAGE,
        },
        "comparison_basis": "same 14:45 entry cutoff; change assumed costs only, including sizing",
    }
    args.output.mkdir(parents=True, exist_ok=False)
    _write_new(args.output / "protocol.json", protocol)
    baskets = {arm: cohort.Basket(times) for arm in cohort.ARMS}
    by_symbol = {}
    proxy_differences = {}
    symbol = None
    try:
        for index, row in enumerate(entries, 1):
            symbol = row["symbol"]
            bars = cohort.load_bars(row, sessions, times)
            if differences := verify_daily_bands(bars):
                proxy_differences[symbol] = differences
            signals = scan_upward_bos(bars, pivot_side=cohort.PIVOT_SIDE)
            result = {key: row[key] for key in ("name", "group", "benchmark")}
            for arm, basket in baskets.items():
                ledger = replay_arm(bars, signals, arm)
                basket.add(bars, ledger)
                _write_new(args.output / f"{symbol}-{arm}.json", ledger)
                result[arm] = ledger["summary"]
            by_symbol[symbol] = result
            print(f"{index}/{len(entries)} {symbol}", flush=True)
        portfolio = {arm: basket.report() for arm, basket in baskets.items()}
    except (ArithmeticError, ValueError, KeyError, OSError) as error:
        _write_new(
            args.output / "failure.json",
            {"status": "stopped", "reason": str(error), "symbol": symbol},
        )
        raise

    summary = {
        "created_at_utc": datetime.now(timezone.utc),
        "protocol_sha256": sha256((args.output / "protocol.json").read_bytes()).hexdigest(),
        "archive_rows": len(times) * len(entries),
        "portfolio": portfolio,
        "by_symbol": by_symbol,
        "point_close_proxy_mismatch_days": proxy_differences,
        "seconds": round(time.monotonic() - started, 3),
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        ),
    }
    _write_new(args.output / "summary.json", summary)
    print(json.dumps({arm: stats["net_pnl"] for arm, stats in portfolio.items()}, default=_encode))


if __name__ == "__main__":
    main()
