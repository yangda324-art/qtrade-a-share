import csv
from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.data.research_training_panel import Panel
from qtrade.execution.historical_account import CorporateAction, HistoricalAccount
from scripts import replay_verified_transfer as replay
from scripts import study_verified_transfer as study


@pytest.fixture(params=["synthetic", "archive"])
def sample(request) -> tuple:
    if request.param == "archive":
        path = study.PLAN.with_name("notices.csv")
        if not path.is_file():
            pytest.skip("Local distribution notices not included in public checkout")
        with path.open(encoding="utf-8") as f:
            row = next(r for r in csv.DictReader(f) if r["code"] == "sh.688058")
    else:
        # 96.75% of shares participate; quote terms differ from holder entitlements.
        row = dict(
            code="fixture",
            notice="2024-06-17",
            record="2024-06-20",
            ex="2024-06-21",
            total="1000000",
            participating="967500",
            cash="0.26",
            transfer="0.4",
            ref_cash="0.25155",
            ref_transfer="0.387",
        )
    bars = np.ones((1, 3, 9))
    bars[0, 0, 3] = 31
    bars[0, 1, 4] = 22.17
    panel = Panel(
        [row["code"]],
        [row["record"], row["ex"], "2024-06-24"],
        bars,
        {},
        np.array([[0, 0.26, 0]]),
        np.array([[1.0, 1.4, 1.0]]),
        np.array([[False, True, True]]),
        {},
    )
    terms = dict(
        notice=row["notice"], record=row["record"], cash=D(".26"), bonus=D(0), cap=D(".4"), rows=1
    )
    return panel, {(row["code"], row["ex"]): terms}, row


def test_reference_is_not_entitlement_and_source_is_unchanged(sample) -> None:
    panel, events, row = sample
    patched, _ = study.rights.verified(panel, events, [row])
    assert patched.cash[0, 1] == 0.26 and patched.multiplier[0, 1] == 1.4
    assert panel.anomalies.tolist() == [[False, True, True]]
    assert patched.anomalies.tolist() == [[False, False, True]]
    assert patched.bars is panel.bars


@pytest.mark.parametrize(
    "change",
    [
        {"ref_cash": "0.19"},
        {"participating": "56000000"},
        {"transfer": "0.39"},
        {"notice": "2024-06-22"},
    ],
)
def test_wrong_evidence_never_clears_flag(change: dict, sample) -> None:
    panel, events, row = sample
    with pytest.raises(ValueError):
        study.rights.verified(panel, events, [row | change])
    assert panel.anomalies[0, 1]


def test_no_tolerance_relaxation_or_second_override(sample) -> None:
    panel, events, row = sample
    with pytest.raises(ValueError):
        study.rights.verified(panel, events, [row, row])
    panel.bars[0, 1, 4] = 22.16
    with pytest.raises(ValueError):
        study.rights.verified(panel, events, [row])


def test_factor_inputs_stop_at_signal_and_use_true_distribution() -> None:
    bars = np.full((1, 22, 9), 10.0)
    cash = np.zeros((1, 22))
    cash[0, 20] = 0.2
    bars[0, 20, 3] = 7
    mult = np.ones((1, 22))
    mult[0, 20] = 1.4
    panel = Panel([], [], bars, {}, cash, mult, np.zeros((1, 22), bool), {})
    values = study.rank_inputs(panel, np.array([0]), 20)
    bars[0, 21] = 999
    np.testing.assert_allclose(study.rank_inputs(panel, np.array([0]), 20), values)
    np.testing.assert_allclose(values, [[90, 0]], atol=1e-9)


def test_a_failed_check_blocks_just_that_factor() -> None:
    results = {k: {"passed": True, "checks": {"coverage": True}} for k in replay.FACTORS}
    results["G150"]["checks"]["coverage"] = False
    assert replay.eligible(results) == ["ILLIQ_20D"]
    with pytest.raises(ValueError):
        replay.eligible({"G150": results["G150"]})


def test_delayed_exit_entitlement_uses_remaining_record_date_quantity() -> None:
    code, ex = "sh.688215", "2024-07-10"
    action = CorporateAction("carry", code, "2024-07-09", ex, ex, ex, D(".1"), D(0), D(".3"))
    account = HistoricalAccount(D(200000), [action])
    for day, side, qty in [
        ("2024-06-07", "buy", 4900),
        ("2024-07-08", "sell", 1900),
        ("2024-07-09", "sell", 2500),
    ]:
        account.begin_day(day)
        account.trade(code, side, qty, D(22))
        account.close_day()
    assert account.quantity(code) == 500
    account.begin_day(ex)
    assert account.available(code) == 650
    assert account.receivables == D(50)
    assert account.tax_reserve == D(10)
    account.trade(code, "sell", 500, D("17.06"))
    before = account.cash
    account.close_day()
    assert account.quantity(code) == 150
    assert account.cash == before + D(50)
    assert account.receivables == 0
