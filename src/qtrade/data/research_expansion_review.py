"""Bounded evidence checks for halted expansion samples; never edits source bars."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from qtrade.backtest.research_safety import assess_holding
from qtrade.data.research_cohort import sha256


def verify_notice(directory: Path, notice: dict) -> None:
    """Validate provenance of a manually reviewed notice, not its semantic claims."""
    name = notice["file"]
    if (Path(name).name != name or not name.endswith((".pdf", ".html"))
            or not notice["url"].startswith("https://") or not notice["locator"]):
        raise ValueError("invalid notice provenance")
    path = directory / name
    if (path.is_symlink() or path.stat().st_size > 5 * 1024**2
            or sha256(path.read_bytes()) != notice["sha256"]):
        raise ValueError("notice fingerprint/size mismatch")


def review_halted_rows(frame: pd.DataFrame, *, code: str, notices: list[dict]) -> dict[str, Any]:
    """Require notice coverage for ALL suspended rows, including ordinary zero activity."""
    details, blockers = [], []
    for row in frame.loc[frame.vendor_trade_status == "0"].to_dict("records"):
        day = row["session_date"]
        matching = [n for n in notices if n["code"] == code and day in n["dates"]]
        decision = assess_holding(day=day, quantity=100, row=row)
        reason = None
        if len(matching) != 1:
            reason = "missing_or_duplicate_halt_notice"
        elif not row["observed_activity_blocked"] or decision["market_data_eligible"]:
            reason = "halted_row_must_block_execution"
        if reason:
            blockers.append({"code": code, "date": day, "reason": reason})
        details.append({"code": code, "date": day,
                        "unknown_volume_or_amount": any(pd.isna(row[k]) for k in ("volume", "amount")),
                        "notice_file": matching[0]["file"] if len(matching) == 1 else None,
                        "execution_check": decision})
    actual = {d["date"] for d in details}
    for notice in notices:
        if notice["code"] == code and (not notice["dates"] or len(set(notice["dates"])) != len(notice["dates"])
                                       or not set(notice["dates"]) <= actual):
            blockers.append({"code": code, "reason": "notice_dates_do_not_match_halted_bars"})
    return {"details": details, "blockers": blockers}
