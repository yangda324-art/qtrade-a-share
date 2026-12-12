"""Frozen, bounded inputs for SMC signal acceptance, separate from live adapters."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

STUDY = "research/short_term_reversal_v2"
SOURCES = {
    "bars": f"{STUDY}/normalization_v1/manifest.json",
    "actions": f"{STUDY}/actions_2026-11-06_retry1/manifest.json",
    "dividends": f"{STUDY}/dividends_2026-11-06_retry1/manifest.json",
    "review": f"{STUDY}/action_review_v1.json",
    "resolution": f"{STUDY}/action_resolution_v1.json",
    "accounting_summary": f"{STUDY}/accounting_run_v2/summary.json",
    "events": f"{STUDY}/accounting_run_v2/resolved_events.json",
    "calendar": f"{STUDY}/exchange_calendar.json",
    "benchmarks": "research/smc_data_probe_v1/review_01/benchmarks.json",
    "benchmark_review": "research/smc_data_probe_v1/review_01/review.json",
}
BUDGET = {"workers": 1, "numeric_threads": 1, "max_symbols": 10, "max_rows": 15000,
          "cpu_seconds": 60, "file_mib": 16, "network_calls": 0, "llm_calls": 0}
PERIOD = ["2020-01-02", "2022-12-30"]


def file_hash(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError(f"Invalid/oversized input: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def choose_codes(records: list[dict]) -> list[str]:
    """Code-only strata selection; no return, survival or signal-based screening."""
    codes = [r["code"] for r in records]
    if len(codes) != len(set(codes)) or len(codes) > 100:
        raise ValueError("Invalid source cohort")
    chosen = []
    for prefix, count in (("sh.60", 4), ("sz.00", 3), ("sz.30", 2), ("sh.688", 1)):
        group = sorted(c for c in codes if c.startswith(prefix))
        if len(group) < count:
            raise ValueError(f"Insufficient frozen stratum: {prefix}")
        chosen.extend(group[:count])
    return chosen


def prepare_protocol(root: Path, rules: dict) -> dict:
    """Pin identities and hashes without decoding any stock prices."""
    hashes = {key: file_hash(root / path) for key, path in SOURCES.items()}
    manifest = json.loads((root / SOURCES["bars"]).read_text())
    summary = json.loads((root / SOURCES["accounting_summary"]).read_text())
    if manifest["schema"] != "historical_cohort_normalization_v1" or summary["remaining_event_blockers"]:
        raise ValueError("Unreviewed source dataset")
    if any(hashes[key] != value for key, value in summary["input_sha256"].items()):
        raise ValueError("Reviewed accounting input drift")
    codes = choose_codes(manifest["records"])
    selected = []
    for code in codes:
        record = next(r for r in manifest["records"] if r["code"] == code)
        if record["file"] != f"bars/{code}.parquet":
            raise ValueError("Unexpected bar path")
        relative = f"{STUDY}/normalization_v1/{record['file']}"
        if file_hash(root / relative) != record["file_sha256"]:
            raise ValueError("Normalized bar hash mismatch")
        selected.append({"code": code, "path": relative, "sha256": record["file_sha256"], "source_rows": record["rows"]})
    return {"schema": "smc_daily_signal_check_v1", "period": PERIOD, "budget": BUDGET,
            "selection": "Code-first fixed board strata 4/3/2/1, before reading prices", "selected": selected,
            "rules": rules, "source_paths": SOURCES, "input_sha256": hashes,
            "stage": "signal_acceptance_not_performance_backtest", "expanded_collection": False,
            "read_2025_prices": False, "fundamentals_enabled": False, "industry_enabled": False,
            "news_sentiment_enabled": False}


def validate_protocol(root: Path, protocol: dict, rules: dict) -> None:
    if (protocol.get("schema") != "smc_daily_signal_check_v1" or protocol.get("period") != PERIOD
            or protocol.get("budget") != BUDGET or protocol.get("rules") != rules
            or protocol.get("source_paths") != SOURCES):
        raise ValueError("Unsupported/mutated frozen protocol")
    if prepare_protocol(root, rules) != protocol:
        raise ValueError("Protocol or frozen data drift; do not silently reselect")


def load_symbol(root: Path, selected: dict, period: list[str]) -> list[dict]:
    """Decode just one selected symbol and the frozen research period."""
    import pyarrow.parquet as pq

    if period != PERIOD or selected["path"] != f"{STUDY}/normalization_v1/bars/{selected['code']}.parquet":
        raise ValueError("Unexpected input scope")
    path = root / selected["path"]
    if file_hash(path) != selected["sha256"]:
        raise ValueError("Bar input changed")
    if not 1 <= selected["source_rows"] <= 1500 or pq.ParquetFile(path).metadata.num_rows != selected["source_rows"]:
        raise ValueError("Source row budget/mismatch")
    table = pq.read_table(path, filters=[("session_date", ">=", period[0]), ("session_date", "<=", period[1])], use_threads=False)
    if table.num_rows > 1500:
        raise ValueError("Selected row budget exceeded")
    rows = table.to_pylist()
    if any(not period[0] <= row["session_date"] <= period[1] for row in rows):
        raise ValueError("Rows escaped research window")
    return rows
