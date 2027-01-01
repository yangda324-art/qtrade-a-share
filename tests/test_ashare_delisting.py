"""Exercise the new scenario without opening historical data or changing v1."""

import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from qtrade.execution.historical_delisting import last_close


def test_missing_or_adjusted_close_is_not_a_halt() -> None:
    c, day = "sh.600001", "2024-04-02"
    row = dict(
        vendor_code=c, session_date=day, vendor_trade_status="1",
        observed_activity_blocked=False, volume=1000, close=8, adjustflag="2",
    )
    for data in ({}, {c: row}, {c: row | {"vendor_trade_status": "0"}}):
        with pytest.raises(ValueError):
            last_close(c, [day], {day: data})


def test_replay_in_isolated_engine(tmp_path: Path) -> None:
    from scripts.ashare_workspace import stage_engine

    stage_engine(tmp_path)
    env = dict(os.environ, PYTHONPATH=str(tmp_path / "src"), OPENBLAS_NUM_THREADS="1")
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve())], cwd=tmp_path, env=env, check=True
    )


def check_replay() -> None:
    import pandas as pd

    from qtrade.backtest.batch_swing import batch_replay
    from qtrade.backtest.size_diversification import audit
    from qtrade.backtest.swing_study import START

    days = pd.bdate_range("2025-03-03", periods=20).strftime("%Y-%m-%d").tolist()
    calendar = ["2025-02-28", *days]
    codes = [f"sh.60{i:04}" for i in range(20)]
    tape = {
        d: {
            c: dict(
                session_date=d, vendor_code=c, open=10, close=10, preclose=10, volume=2000000,
                vendor_trade_status="1", vendor_is_st="0", observed_activity_blocked=False,
                adjustflag="3",
            )
            for c in codes
        }
        for d in calendar
    }
    code = codes[0]
    tape[days[10]][code]["close"] = 5
    tape[days[11]][code].update(vendor_trade_status="0", observed_activity_blocked=True, volume=0)
    for d in days[12:]:
        del tape[d][code]
    stats, ledger = batch_replay(
        tape, [], {code: days[12]}, calendar, days, {days[0]: codes, days[10]: []}
    )
    buy, mark = [e for e in ledger["journal"] if e["code"] == code]
    assert mark["kind"] == "delisting_valuation" and mark["reference_date"] == days[10]
    assert mark["cash"] == mark["fee"] == 0
    expected = 4 * buy["quantity"]
    assert Decimal(mark["valuation"]) == expected
    assert stats["cycles"] == 19 and stats["delisted_cycles"] == 1 and stats["fills"] == 39
    assert stats["delisted_value"] == expected
    cash = ledger["marks"][11]["cash"]
    for m in ledger["marks"][12:]:
        assert m["cash"] == cash and m["delisted_value"] == expected
        assert m["net_assets"] == pytest.approx(cash + expected)
    assert stats["net"] == pytest.approx(cash + expected - float(START))
    stats["total_cost"] = round(sum(stats["costs"].values()), 2)
    audit(ledger, stats, tape, set(), 20)
    mark["valuation"] = "0"
    with pytest.raises(ValueError, match="Invalid delisting mark"):
        audit(ledger, stats, tape, set(), 20)


if __name__ == "__main__":
    check_replay()
