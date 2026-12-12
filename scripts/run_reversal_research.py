#!/usr/bin/env python3
"""Run fixed train/validation diagnostics offline; stdout only, no holdout option."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from qtrade.backtest import factors, reversal_research
from qtrade.data import research_audit, research_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("research/short_term_reversal/plan.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--markdown", action="store_true", help="Print Markdown instead of JSON")
    args = parser.parse_args()
    started = time.perf_counter()
    plan_path = args.plan.resolve()
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    reversal_research.validate_reversal_plan(plan)
    snapshot_path = plan_path.parent / plan["data_snapshot"]
    snapshot_bytes = snapshot_path.read_bytes()
    calendar_path = plan_path.parent / "exchange_calendar.json"
    calendar_bytes = calendar_path.read_bytes()
    sessions = research_snapshot.research_sessions(
        json.loads(calendar_bytes), start=date.fromisoformat(plan["data_start"]),
        end=date.fromisoformat(plan["data_end"]),
    )
    frames = research_snapshot.load_frozen_daily_bars(
        cache_dir=args.cache_dir, snapshot=json.loads(snapshot_bytes), symbols=plan["symbols"],
        start=date.fromisoformat(plan["data_start"]),
        end=date.fromisoformat(plan["periods"]["validation"]["end"]),
        max_rows=plan["resource_limits"]["max_daily_rows"],
    )
    report = reversal_research.run_reversal_diagnostics(plan=plan, frames=frames, sessions=sessions)
    report["reproducibility"] = {
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "audit_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
        "calendar_sha256": hashlib.sha256(calendar_bytes).hexdigest(),
        "code_sha256": {
            Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (factors, reversal_research, research_audit, research_snapshot)
        },
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pandas": pd.__version__, "numpy": np.__version__,
    }
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    if args.markdown:
        print(reversal_research.reversal_report_to_markdown(report), end="")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
