#!/usr/bin/env python3
"""Read-only fixed cost comparison. No network, broker, tuning or held-out option."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest import (
    factor_portfolio,
    factors,
    metrics,
    reversal_portfolio,
    reversal_research,
)
from qtrade.data import research_audit, research_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("research/short_term_reversal/plan.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    plan_path = args.plan.resolve()
    inputs = {"plan": plan_path.read_bytes()}
    plan = json.loads(inputs["plan"])
    for key, filename in {
        "audit": plan["data_snapshot"], "calendar": "exchange_calendar.json",
        "protocol": "portfolio_protocol.json",
    }.items():
        inputs[key] = (plan_path.parent / filename).read_bytes()
    reversal_research.validate_reversal_plan(plan)
    start, end = date.fromisoformat(plan["data_start"]), date.fromisoformat(plan["periods"]["validation"]["end"])
    sessions = research_snapshot.research_sessions(json.loads(inputs["calendar"]), start=start, end=end)
    frames = research_snapshot.load_frozen_daily_bars(
        cache_dir=args.cache_dir, snapshot=json.loads(inputs["audit"]), symbols=plan["symbols"],
        start=start, end=end, max_rows=plan["resource_limits"]["max_daily_rows"],
    )
    report = reversal_portfolio.run_reversal_portfolio_diagnostic(
        plan=plan, protocol=json.loads(inputs["protocol"]), frames=frames, sessions=sessions,
    )
    report["reproducibility"] = {
        "input_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in inputs.items()},
        "code_sha256": {
            Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (factor_portfolio, factors, metrics, reversal_portfolio, reversal_research,
                           research_audit, research_snapshot)
        },
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pandas": pd.__version__, "numpy": np.__version__,
    }
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    if args.markdown:
        print(reversal_portfolio.portfolio_diagnostic_to_markdown(report), end="")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
