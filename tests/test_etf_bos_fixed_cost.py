from __future__ import annotations

from copy import deepcopy
from decimal import Decimal as D

import pytest

from qtrade.backtest.etf_bos import ReplayTerms, replay, reprice_recorded_ledger
from qtrade.execution.research_etf_fills import affordable_units, exit_levels

from .test_etf_bos_volume import CONFIRM, PRIOR, bar, intent

TERMS = ReplayTerms(stop=D("0.005"), target=D("0.01"), slippage_as_charge=True)


def test_exact_cash_charge_is_included_in_entry_budget() -> None:
    assert exit_levels(D("0.754"), stop=TERMS.stop, target=TERMS.target) == (D("0.750"), D("0.762"))
    assert affordable_units(D("9.991"), D("10000"), 10_000_000) == 1000
    assert affordable_units(D("9.991"), D("10000"), 10_000_000, slippage_as_charge=True) == 900


@pytest.mark.parametrize(
    ("lowest", "reason", "reference", "net"),
    [("9.900", "stop", "9.950", "-63.9775"), ("9.970", "target", "10.100", "70.955")],
)
def test_new_exits_trigger_without_rounding_slippage_into_the_price(
    lowest: str,
    reason: str,
    reference: str,
    net: str,
) -> None:
    entry_bar = bar("2026-01-06T10:05", "10", "10.101", lowest, "10.02")
    result = replay((PRIOR, CONFIRM, entry_bar), (intent(),), require_increasing=True, terms=TERMS)
    (trade,) = result["trades"]
    assert trade["entry_at"] == CONFIRM.end
    assert trade["entry"]["price"] == trade["entry"]["reference"] == D("10")
    assert trade["exit"]["price"] == trade["exit"]["reference"] == D(reference)
    assert trade["entry"]["slippage_charge"] == D("4.5000")
    assert trade["exit"]["slippage_charge"] == D(reference) * 900 * D("0.0005")
    assert (
        trade["modeled_slippage"]
        == trade["entry"]["slippage_charge"] + trade["exit"]["slippage_charge"]
    )
    assert trade["reason"] == reason and trade["net_pnl"] == D(net)
    assert trade["ambiguous_stop_first"] is (reason == "stop")
    assert result["equity"][-1][1] == D("100000") + D(net)


def test_restatement_preserves_every_old_trade_and_reconciles_both_balances() -> None:
    ledger = {
        "summary": {"metrics": {"n_trades": 1}, "exit_counts": {"stop": 0, "target": 0, "time": 1}},
        "equity": [
            ["2026-01-04T00:00:00+08:00", "100000"],
            ["2026-01-05T15:00:00+08:00", "100000"],
            ["2026-01-06T15:00:00+08:00", "100003.20"],
        ],
        "trades": [
            {
                "entry_at": "2026-01-06T10:00:00+08:00",
                "exit_at_open": "2026-01-06T14:50:00+08:00",
                "exit_bar_end": "2026-01-06T14:55:00+08:00",
                "entry": {"reference": "0.754", "price": "0.755", "quantity": 13200, "fee": "5.00"},
                "exit": {"reference": "0.757", "price": "0.756", "quantity": 13200, "fee": "5.00"},
                "gross_reference_pnl": "39.60",
                "fees": "10.00",
                "modeled_slippage": "26.40",
                "net_pnl": "3.20",
            }
        ],
    }
    original = deepcopy(ledger)
    result = reprice_recorded_ledger(ledger)
    assert ledger == original
    assert result["summary"]["gross_reference_pnl"] == D("39.60")
    assert result["summary"]["fees"] == D("10")
    assert result["summary"]["modeled_slippage"] == D("9.97260")
    assert result["summary"]["net_pnl"] == D("19.62740")
    assert result["equity"][-1][1] == D("100019.62740")
    assert result["trades"][0]["recorded_trade"] == original["trades"][0]
    ledger["equity"][-1][1] = "100004.20"
    with pytest.raises(ValueError, match="Recorded daily equity"):
        reprice_recorded_ledger(ledger)
