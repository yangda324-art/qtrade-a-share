from __future__ import annotations

from datetime import time
from decimal import Decimal as D

from qtrade.execution import research_etf_fills
from scripts.run_etf_bos_cohort import ARMS, run_arm
from scripts.run_etf_bos_current_costs import replay_arm
from tests.test_etf_bos_volume import PRIOR, bar, intent


def test_revised_costs_size_and_price_a_post_1400_trade() -> None:
    confirm = bar("2026-01-06T14:00")
    buy = bar("2026-01-06T14:05", "9.996", "10", "9.98", "9.996")
    tail = bar("2026-01-06T14:55", "10.010", "10.010", "10.010", "10.010")
    bars = (PRIOR, confirm, buy, tail)
    signal = intent(confirm, volumes=(1_000_000, 1_500_000, 2_000_000))
    (old,) = run_arm(bars, (signal,), ARMS[0])["trades"]
    (new,) = replay_arm(bars, (signal,), ARMS[0])["trades"]

    assert old["entry"]["quantity"] == 9_900
    assert new["entry"]["quantity"] == 10_000
    assert new["entry_at"].time() == time(14, 0)
    assert new["exit_at_open"].time() == time(14, 50) and new["reason"] == "time"
    assert new["entry"]["price"] == buy.open
    assert new["fees"] == D("20.01")
    assert new["modeled_slippage"] == D("30.009")
    assert new["net_pnl"] == D("89.981")
    assert old["stop"] == new["stop"] and old["target"] == new["target"]
    assert research_etf_fills.etf_fee(D("100000")) == D("25.00")
    assert research_etf_fills.proportional_slippage(D("100000")) == D("50.00")


def test_preserves_minimum_commission_and_1445_entry_cutoff() -> None:
    before_close = bar("2026-01-06T14:35")
    at_cutoff = bar("2026-01-06T14:45")
    bars = (
        PRIOR,
        before_close,
        bar("2026-01-06T14:40"),
        at_cutoff,
        bar("2026-01-06T14:50"),
        bar("2026-01-06T14:55"),
    )
    early = intent(before_close, volumes=(50_000, 150_000, 100_000))
    late = intent(at_cutoff, volumes=(50_000, 150_000, 100_000))
    result = replay_arm(bars, (early, late), ARMS[1])
    (trade,) = result["trades"]
    assert trade["entry"]["quantity"] == 1_000
    assert trade["fees"] == D("10.00")
    assert trade["modeled_slippage"] == D("3.00")
    assert result["summary"]["skip_counts"] == {"entry_cutoff": 1}
