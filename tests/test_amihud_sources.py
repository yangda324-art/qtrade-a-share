import gzip
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.amihud_attribution import analyze, controls, cross_section
from qtrade.backtest.swing_runoff import replay_reserved, reserve_exit
from qtrade.data.research_baostock import FIELDS
from qtrade.data.research_swing_prefix import stock_prefix

CODE = "sh.600020"


def days(n):
    return [(date(2023, 1, 1) + timedelta(days=i)).isoformat() for i in range(n)]


def test_trade_session_buffer_and_no_calendar_shift() -> None:
    dates = days(242)
    plan = {dates[i]: [CODE] for i in range(0, 240, 10)} | {dates[240]: []}
    original = {k: list(v) for k, v in plan.items()}
    amended = reserve_exit(dates, plan)
    assert plan == original and max(amended) == dates[230]
    assert amended[dates[230]] == [] and len(amended) == 24
    assert reserve_exit(dates, amended) == amended
    assert reserve_exit(days(247), plan) == plan
    with pytest.raises(ValueError):
        reserve_exit(dates[:14], {dates[0]: [CODE], dates[10]: []})


@pytest.mark.parametrize("blocked", [False, True])
def test_partial_exits_retry_and_never_mark_as_sold(blocked) -> None:
    dates = days(23)
    schedule = {dates[1]: [CODE], dates[11]: [CODE], dates[21]: []}
    tape = {
        d: {
            CODE: {
                "vendor_trade_status": "1",
                "observed_activity_blocked": False,
                "open": 10,
                "close": 10,
                "preclose": 10,
                "vendor_is_st": "0",
                "volume": 10000000,
            }
        }
        for d in dates
    }
    tape[dates[11]][CODE]["volume"] = 100000
    if blocked:
        for d in dates[13:]:
            tape[d][CODE]["vendor_trade_status"] = "0"
    stats, evidence = replay_reserved(tape, [], {}, dates, dates[1], dates[-1], schedule)
    assert evidence["runoff"]["exit_signal"] == dates[11]
    assert evidence["attempts"][1]["quantity"] == 1000
    assert evidence["attempts"][1]["pending"]
    assert not any(a["side"] == "buy" for a in evidence["attempts"][1:])
    if blocked:
        assert stats["invalid"] == "unsettled_claim" and stats["pending"] == [CODE]
        assert evidence["attempts"][-1]["date"] == dates[-1]
    else:
        assert stats["cycles"] == 1 and stats["retry"] == 1
        assert evidence["attempts"][-1]["date"] == dates[13]


def test_controls_and_collinearity() -> None:
    rows = [dict(open=10, close=10, amount=15, observed_activity_blocked=False)] * 60
    assert controls(rows) == dict(low_amount=-15, vol=0, trend=0, low_price=-10)
    rng = np.random.default_rng(19)
    frame = pd.DataFrame(
        rng.normal(size=(60, 7)),
        columns=["low_amount", "low_price", "vol", "trend", "low_max", "illiquidity", "label"],
        index=[f"sh.60{i:04}" for i in range(60)],
    )
    frame["label"] = frame["illiquidity"]
    assert cross_section(frame)["stats"]["net_all"]["ic"] == pytest.approx(1)
    frame["illiquidity"] = frame["low_amount"]
    with pytest.raises(ValueError, match="Unidentified"):
        cross_section(frame)


def test_panel_controls_end_at_signal_and_use_saved_membership() -> None:
    dates = days(61)
    rng = np.random.default_rng(88)
    codes = [f"sh.60{i:04}" for i in range(50)]
    daily = {
        c: [
            dict(
                session_date=d,
                open=10,
                close=rng.uniform(9, 11),
                amount=rng.uniform(10, 100),
                observed_activity_blocked=d == dates[-1],
            )
            for d in dates
        ]
        for c in codes
    }
    scores = {name: {c: rng.normal() for c in codes} for name in ("low_max", "illiquidity")}
    item = {"labels": scores["illiquidity"], "eligible": len(codes), "scores": scores}
    result = analyze({dates[-2]: item}, daily)
    assert result["summary"]["net_all"]["ic"]["mean"] == pytest.approx(1)
    with pytest.raises(ValueError, match="Membership"):
        analyze({dates[-2]: item | {"eligible": 51}}, daily)


def test_prefix_stops_before_invalid_later_record(tmp_path) -> None:
    raw = {
        "kind": "daily",
        "start": "2020-01-01",
        "code": CODE,
        "fields": FIELDS.split(","),
        "rows": [
            [d, CODE, "1", "1", "1", "1", "1", "", "", "3", "0", "0"]
            for d in ("2020-01-02", "2023-12-29")
        ]
        + [["must not parse"]],
    }
    path = tmp_path / "stock.gz"
    path.write_bytes(gzip.compress(json.dumps(raw).encode()))
    records = stock_prefix(path, CODE)
    assert len(records) == 2 and records[-1]["amount"] is None
