#!/usr/bin/env python3
"""Audit a research plan's local daily bars; JSON goes to stdout only."""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from qtrade.data.research_audit import audit_daily_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("research/short_term_reversal/plan.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    report = audit_daily_cache(
        cache_dir=args.cache_dir, symbols=plan["symbols"], adjust=plan["adjust"],
        start=date.fromisoformat(plan["data_start"]), end=date.fromisoformat(plan["data_end"]),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if report["status"] == "blocked":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
