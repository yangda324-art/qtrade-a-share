"""Synthetic pooled ranking and zero-recovery ledger checks. No market archive."""

import importlib.util
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from scripts import study_elastic_combined as study


def test_distinct_universes_and_joint_top20() -> None:
    a = {f"a{i:03}" for i in range(200)}
    b = {f"b{i:03}" for i in range(200)}
    study.disjoint(a, b)
    with pytest.raises(ValueError):
        study.disjoint(a, (b - {"b000"}) | {"a000"})
    clock = ["d1", "d2", "d3"]
    col = pd.DataFrame({"elastic": range(400)}, index=sorted(a | b))
    plan = study.h.base.basket(clock, {"d1": col}, "elastic")
    assert plan["d1"] == plan["d2"] == sorted(b, reverse=True)[:20]
    assert plan["d3"] == []


def test_bad_endings_blocked() -> None:
    a = study.SwingAccount(Decimal(3500000), [])
    a.begin_day("2024-04-02")
    a.trade("sh.600111", "buy", 100, Decimal(10))
    a.close_day()
    a.begin_day("2024-04-03")
    row = dict(vendor_code="sh.600111", session_date="2024-04-02", close=10)
    with pytest.raises(ValueError):
        study.write_off(a, "sh.600111", row, "2024-04-04")
    assert a.quantity("sh.600111") == 100


def test_zero_after_failed_sale_in_isolated_engine(tmp_path: Path) -> None:
    files = []
    for name in ("batch_swing", "size_diversification"):
        rel = Path("src/qtrade/backtest") / (name + ".py")
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(study.ROOT / rel, dst)
        files.append(dst)
    subprocess.run(["git", "apply", str(study.ROOT / study.SCENARIO)], check=True, cwd=tmp_path)
    modules = []
    for path in files:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        modules.append(m)
    engine, auditor = modules
    days = pd.bdate_range("2024-03-01", periods=20).strftime("%Y-%m-%d").tolist()
    codes = [f"sh.60{i:04}" for i in range(20)]
    tape = {
        d: {
            c: dict(
                session_date=d,
                vendor_code=c,
                open=10,
                close=10,
                preclose=10,
                volume=2000000,
                vendor_trade_status="1",
                vendor_is_st="0",
                observed_activity_blocked=False,
            )
            for c in codes
        }
        for d in days
    }
    tape["2024-02-29"] = {}
    code = codes[3]
    tape[days[11]][code].update(vendor_trade_status="0", observed_activity_blocked=True, close=8)
    for d in days[12:]:
        del tape[d][code]
    stats, ledger = engine.batch_replay(
        tape,
        [],
        {code: days[12]},
        ["2024-02-29", *days],
        days,
        {days[0]: codes, days[10]: []},
        write_off=study.write_off,
    )
    assert "invalid" not in stats
    assert stats["fills"] == 39 and stats["cycles"] == 20 and stats["retry"] == 1
    buy, loss = [e for e in ledger["journal"] if e["code"] == code]
    assert loss["kind"] == study.WRITE_OFF and loss["date"] == days[12]
    assert loss["cash"] == loss["fee"] == loss["recovery"] == 0
    before, after = ledger["marks"][11:13]
    assert after["cash"] == before["cash"]
    assert before["net_assets"] - after["net_assets"] == 8 * buy["quantity"]
    stats["total_cost"] = round(sum(stats["costs"].values()), 2)
    auditor.audit(ledger, stats, tape, set(), 20)
    loss["quantity"] += 100
    with pytest.raises(ValueError, match="noncash"):
        auditor.audit(ledger, stats, tape, set(), 20)
