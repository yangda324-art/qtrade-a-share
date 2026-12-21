from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path

import pytest

from qtrade.backtest.etf_bos_participation import UnresolvedExit
from qtrade.backtest.etf_factor_decay import (
    BUY,
    HORIZONS,
    choose_training,
    outcomes,
    reserve,
    schedules,
)
from qtrade.backtest.etf_intraday_momentum import replay_day
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from scripts import run_etf_factor_decay as runner

BAND = (D(9), D(11))
CASH = D(100000)
DAY = date(2026, 3, 2)


def session(day: date = DAY) -> list[FlowBar]:
    return [
        FlowBar(
            datetime.combine(day, t, SHANGHAI), D(10), D(10), D(10), D(10), 2000000, D(20000000)
        )
        for t in BAR_ENDS
    ]


def test_five_minute_price_is_not_executable_return() -> None:
    bars = session()
    bars[BUY] = replace(bars[BUY], high=D("10.2"), close=D("10.2"), amount=D(20200000))
    label = outcomes(tuple(bars), BAND, 1000, HORIZONS[0], training=True)
    assert label["price_bp"] == label["increment_bp"] == 200
    assert label["gross_bp"] == pytest.approx(-100 / 10100 * 10000)
    bars[BUY] = replace(bars[BUY], volume=40000, amount=D(404000))
    (trade,) = replay_day(
        tuple(bars), BAND, CASH, 1000, active=True, buy_index=BUY, sell_index=HORIZONS[0].sell
    ).trades
    assert trade["order_at"] == trade["signal_end"] == bars[5].end
    assert trade["entry_end"] == bars[6].end and trade["exit_end"] == bars[7].end
    assert trade["requested"] == 1000 and trade["entry"]["quantity"] == 400
    assert trade["entry"]["price"] == D("10.1")
    with pytest.raises(ValueError, match="later exit"):
        replay_day(tuple(bars), BAND, CASH, 1000, active=True, buy_index=6, sell_index=6)


def test_lunch_retry_and_minimum_commissions() -> None:
    bars = session()
    noon = HORIZONS[4]
    bars[noon.sell] = replace(bars[noon.sell], volume=8000, amount=D(80000))
    ledger = replay_day(
        tuple(bars), BAND, CASH, 1000, active=True, buy_index=BUY, sell_index=noon.sell
    )
    (trade,) = ledger.trades
    assert [s["end"].strftime("%H:%M") for s in trade["sales"]] == ["11:30", "13:05"]
    assert [s["fill"]["quantity"] for s in trade["sales"]] == [400, 600]
    assert trade["fees"] == 15 and ledger.cash == CASH - 18
    assert ledger.positions[23:25] == [6000, 0]
    for i in range(24, len(bars)):
        bars[i] = replace(bars[i], amount=D(1))
    with pytest.raises(UnresolvedExit):
        outcomes(tuple(bars), BAND, 1000, noon, training=False)


def test_exit_reserve_is_same_clock_and_prior_only() -> None:
    prev = [tuple(session(DAY - timedelta(days=i))) for i in range(20, 0, -1)]
    last = list(prev[-1])
    for i in (23, 24):
        last[i] = replace(last[i], volume=55000)
    prev[-1] = tuple(last)
    assert reserve(prev, HORIZONS[4], DAY) == 1100
    assert reserve(prev, HORIZONS[-1], DAY) == 40000
    with pytest.raises(ValueError):
        reserve(prev, HORIZONS[-1], DAY - timedelta(days=1))


def test_post_train_has_no_increment_or_alternative_windows() -> None:
    bars = session()
    bars[23] = replace(bars[23], close=D("10.1"), high=D("10.1"))
    h = HORIZONS[5]
    assert outcomes(tuple(bars), BAND, 1000, h, training=True)["increment_bp"] < 0
    assert outcomes(tuple(bars), BAND, 1000, h, training=False) == {"price_bp": 0, "gross_bp": 0}
    for stage in ("validation", "review"):
        assert schedules(stage, "restart") == (h,)
        with pytest.raises(ValueError):
            schedules(stage, None)
    assert replay_day(tuple(bars), BAND, CASH, 1000, active=True) == replay_day(
        tuple(bars), BAND, CASH, 1000, active=True, buy_index=42, sell_index=46
    )


def mock_results() -> dict:
    return {
        h.key: {
            "stage": "train",
            "horizon": h.key,
            "accounts": {"leaders": {"net": -1, "buy_notional": 100}},
        }
        for h in HORIZONS
    }


def test_training_ranks_net_per_amount_and_rejects_wrong_window() -> None:
    rows = mock_results()
    assert choose_training(rows)["selected"] == "m05"
    rows["noon"]["accounts"]["leaders"] = {"net": -2, "buy_notional": 1000}
    rows["late"]["accounts"]["leaders"] = {"net": 0, "buy_notional": 0}
    choice = choose_training(rows)
    assert choice["selected"] == "noon" and not choice["positive_train"]
    rows["noon"]["stage"] = "review"
    with pytest.raises(ValueError, match="training results only"):
        choose_training(rows)


def test_selection_is_frozen_before_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def evaluate(out, window, entries, calendar, selected):
        calls.append((window.name, selected))
        if selected is None:
            return mock_results()
        assert (out / "selection.json").is_file()
        poor = {"value": -1, "ci95": [-2, -0.1]}
        return {
            selected: {
                "accounts": {
                    "leaders": {"net": -1000, "buy_notional": 10, "daily_net": poor, "net_bp": poor}
                },
                "prediction": {"paired": {"ic": poor, "excess": poor}},
            }
        }

    monkeypatch.setattr(runner, "evaluate", evaluate)
    result = runner.run_stages(tmp_path, {}, (), "protocol")
    assert calls == [("train", None), ("validation", "m05"), ("review", "m05")]
    assert not result["decision"]["adopt"]
    lock = tmp_path / "selection.json"
    with pytest.raises(ValueError, match="Selection changed"):
        runner.read_selection(lock, "wrong", "protocol")
    (tmp_path / "train.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Training results changed"):
        runner.read_selection(lock, sha256(lock.read_bytes()).hexdigest(), "protocol")
