"""Early supplement, identity, and development-only panel guards; no private inputs."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from qtrade.data import research_early_history as eh
from qtrade.data.research_training_panel import rolling_folds
from scripts import build_early_training as build
from scripts import prepare_early_inputs as prep


def test_payment_checks_share_units_and_timing():
    row = dict(
        code="sz.000001",
        dividPlanDate="2019-03-01",
        dividRegistDate="2019-03-04",
        dividOperateDate="2019-03-05",
        dividCashStock="10送1转增4派2元（含税）",
        dividCashPsBeforeTax="0.2",
        dividStocksPs="0.1",
        dividReserveToStockPs="0.4",
    )
    event = eh.payment(row)
    assert event["cash_per_share_before_tax"] == 0.2
    assert event["share_multiplier"] == 1.5
    for invalid in (
        dict(dividCashPsBeforeTax="2"),
        dict(dividStocksPs=""),
        dict(dividPlanDate="2019-03-05"),
        dict(dividCashStock="10转4派2元"),
    ):
        with pytest.raises(ValueError):
            eh.payment(row | invalid)


def test_avoid_fake_delisting_and_duplicate_history():
    dates = ["2019-12-13", prep.SWITCH]
    b = np.ones((2, 2, 9))
    b[0, 1, 7] = 0
    wrong = b.copy()
    wrong[1, 1, 4] = 2
    with pytest.raises(ValueError):
        prep.link([prep.OLD, prep.NEW], dates, wrong)
    prep.link([prep.OLD, prep.NEW], dates, b)
    assert np.isnan(b[0]).all() and np.isfinite(b[1]).all()
    assert prep.identity("sz.302132") == "sz.300114"


def test_special_cash_and_reference_are_not_interchangeable():
    days = ["2021-08-20", "2021-08-23"]
    b = np.ones((1, 2, 9))
    b[0, 0, 3], b[0, 1, 4] = 46.1, 43.32
    event = dict(
        code="sz.000651",
        ex_date=days[1],
        announcement_date="2021-08-14",
        record_date=days[0],
        cash_per_share_before_tax=3,
        share_multiplier=1,
    )
    cash, _, bad, detail = prep.reconcile([event["code"]], days, b, [event], {})
    assert cash[0, 1] == 3 and not bad[0, 1]
    assert detail.iloc[0].deduction == 2.784787
    b[0, 1, 4] = 43.1
    with pytest.raises(ValueError):
        prep.reconcile([event["code"]], days, b, [event], {})


def test_original_notice_unmodified_and_no_double_count():
    key = ("sh.600188", "2021-07-23")
    event = dict(
        announcement_date="2021-07-15",
        record_date="2021-07-22",
        cash_per_share_before_tax=0.6,
        share_multiplier=1,
    )
    rows = {key: event}
    prep.notices(rows)
    assert event["cash_per_share_before_tax"] == 0.6
    assert rows[key]["cash_per_share_before_tax"] == 1
    assert rows["sh.600068", "2021-05-21"]["cash_per_share_before_tax"] == 0.073
    with pytest.raises(ValueError):
        prep.notices(rows)


def test_exceptions_quarantined_by_day():
    days = ["2019-01-02", "2019-01-03", "2019-01-04", "2019-01-07"]
    b = np.ones((1, 4, 9))
    b[0, 3, 4] = 0.7
    c = "sh.600000"
    _, _, bad, _ = prep.reconcile([c], days, b, [], {(c, days[1]): False, (c, days[2]): True})
    assert bad.tolist() == [[False, False, True, True]]


def test_coverage_gate_checks_worst_signal_even_with_high_average():
    df = pd.DataFrame(
        [
            dict(year=y, pool=100, eligible=n, missing_share=0, blocked_event=100 - n)
            for y in list(prep.YEARS)[1:]
            for n in (100, 100, 89)
        ]
    )
    assert all(not r["accepted"] for r in prep.gate(df).values())
    df.loc[df.eligible == 89, ["eligible", "blocked_event"]] = [90, 10]
    assert all(r["accepted"] for r in prep.gate(df).values())


def test_early_clock_does_not_cross_validation_boundary():
    dates = pd.bdate_range("2019-01-02", "2023-12-29").strftime("%Y-%m-%d").tolist()
    w = build.clock(dates)
    assert w.signal.iloc[0] == "2020-01-02" and w.exit.max() < "2024"
    assert (w.offset.diff().dropna() == 5).all() and w.uniqueness.min() == 0.25
    assert all(dates[t.offset + 21] == t.exit for t in w.itertuples())
    for f in rolling_folds(w):
        assert w[w.signal.isin(f["train"])].exit.max() < min(f["validation"])
        assert len(f["purged"]) > 0
    with pytest.raises(ValueError):
        build.clock(dates + [date(2024, 1, 2).isoformat()])


def test_batch_cache_identity_must_match(tmp_path):
    path = tmp_path / "cash_SH_01.json.gz"
    eh.em.save(
        path, dict(url="", params={}, response=dict(result=dict(count=1, pages=1, data=[{}])))
    )
    with pytest.raises(ValueError, match="Unexpected response"):
        eh.distributions(tmp_path)
    with pytest.raises(ValueError):
        eh.shares(tmp_path, ["bad"])


def test_multiple_entitlement_classes_are_never_summed(tmp_path, monkeypatch):
    code = "sh.600989"
    monkeypatch.setattr(eh, "exceptions", lambda path: [(code, "2019")])
    (tmp_path / "payments").mkdir()
    rows = []
    for value in ("0.32091", "0.27545"):
        event = dict(
            code=code,
            dividPlanDate="2019-09-23",
            dividRegistDate="2019-09-26",
            dividOperateDate="2019-09-27",
            dividCashPsBeforeTax=value,
            dividCashStock=f"10派{float(value) * 10:.4f}元",
        )
        rows.append([event.get(key, "") for key in eh.FIELDS])
    eh.em.save(
        tmp_path / "payments/sh.600989_2019.json.gz",
        dict(source="baostock-0.9.4", code=code, year="2019", fields=eh.FIELDS, rows=rows),
    )
    assert eh.payments(tmp_path) == ({}, [(code, "2019-09-27")])
