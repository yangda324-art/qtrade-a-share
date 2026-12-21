"""Offline, synthetic-only checks for the development study."""

import json
from decimal import Decimal
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.margin_dev import CONTROLS, interval, partial, summarize, tail
from qtrade.data.research_margin_dev import roster_rows, window_audit
from qtrade.strategies.research_margin_dev import denominator, formation
from scripts.check_margin_dev import reconcile
from scripts.collect_margin_dev import Evidence, request_spec
from scripts.study_margin_dev import composition


def test_sse_balance_reconciliation_keeps_the_daily_mismatches():
    class Store:
        def read(self, kind, day):
            d = day.replace("-", "")
            row = dict(stockCode="600001", opDate=d, rqyl=data[day], rqmcl=8, rqchl=5)
            return json.dumps(
                dict(
                    detailsDate=d,
                    tabType="mxtype",
                    actionErrors=[],
                    fieldErrors={},
                    pageHelp=dict(pageCount=1, pageNo=1, total=1, pageSize=1),
                    result=[row],
                )
            ).encode()

    data = {"2022-01-04": 10, "2022-01-05": 13, "2022-01-06": 17, "2022-01-07": 19}
    items = reconcile(list(data), {"sh.600001": [10, 19]}, Store())
    assert [r["difference"] for r in items] == [1, -1]
    with pytest.raises(ValueError, match="End balance"):
        reconcile(list(data), {"sh.600001": [10, 20]}, Store())


def test_sz_short_flag_is_distinct_from_margin_buy_and_roster_status():
    m = dict(
        catalogid="1834_xxpl",
        tabkey="tab1",
        name="融资融券标的证券信息",
        recordcount=1,
        subname="2021-05-27",
        pagesize=20,
        pagecount=1,
        pageno=1,
        cols=dict(zqdm="证券代码", rjbz="融券标的", jrkrj="当日可融券"),
    )
    data = [dict(zqdm="000001", rjbz="Y", jrkrj="N")]
    sheet = [["证券代码", "当日可融资", "当日可融券", "融券标的"], ["000001", "Y", "N", "Y"]]

    def read():
        meta = json.dumps([dict(error=None, metadata=m, data=data)]).encode()
        return roster_rows("2021-05-27", sheet, meta)

    assert read() == {"sz.000001": (True, False)}
    sheet[1][2] = "Y"
    with pytest.raises(ValueError, match="differ"):
        read()
    m["subname"] = "2021-06-01"
    with pytest.raises(ValueError, match="Undated"):
        read()


def test_network_and_date_boundaries(monkeypatch, tmp_path):
    dates = [f"2021-01-{j:02d}" for j in range(1, 7)]
    monkeypatch.setattr("scripts.collect_margin_dev.schedule", lambda: ([], {}, {"t": dates}))
    destination = tmp_path / "margin"
    store = Evidence(root=destination)
    with pytest.raises(FileNotFoundError):
        store.read("sh", dates[1])
    for kind, d in [("sh", "2023-01-03"), ("sz", dates[2]), ("roster", "2024-09-11")]:
        with pytest.raises(ValueError, match="Outside"):
            store.read(kind, d)
    assert not destination.exists()


def test_busy_response_survives_restart_without_replacing_original(monkeypatch, tmp_path):
    d = "2022-11-09"
    monkeypatch.setattr("scripts.collect_margin_dev.schedule", lambda: ([], {}, {"t": [d]}))
    url, params, _ = request_spec("sh", d)
    busy = '\n({"success":"false","error":"系统繁忙..."})'.encode()
    good = b'{"result":[1]}'
    for i, body in enumerate((busy, good)):
        suffix = ".retry" if i else ""
        (tmp_path / f"sh_{d}{suffix}.raw").write_bytes(body)
        receipt = dict(
            kind="sh",
            day=d,
            url=url,
            params=params,
            host="host",
            start=i,
            ok=True,
            status=200,
            charged=len(body),
            size=len(body),
            sha256=sha256(body).hexdigest(),
            retry_file=bool(i),
        )
        (tmp_path / f"{i}.request.json").write_text(json.dumps(receipt))
        store = Evidence(root=tmp_path)
        assert store.index[("sh", d)][0]["error"] == "ExchangeBusy"
        if i == 0:
            with pytest.raises(FileNotFoundError):
                store.read("sh", d)
        else:
            assert store.read("sh", d) == good
            assert store.count == 2 and store.cost == len(busy) + len(good)
    assert (tmp_path / f"sh_{d}.raw").read_bytes() == busy


def _days(n):
    return pd.bdate_range("2020-01-02", periods=n).strftime("%Y-%m-%d").tolist()


def _tape(days, codes):
    return {
        d: {
            c: dict(
                session_date=d,
                vendor_code=c,
                volume=100,
                amount=1000,
                adjustflag="3",
                vendor_trade_status="1",
                observed_activity_blocked=False,
                close=10,
                preclose=10,
            )
            for c in codes
        }
        for d in days
    }


def test_interior_disqualifications_and_zero_balances():
    days = _days(66)
    codes = [
        "sz.000001",
        "sz.000002",
        "sh.600001",
        "sh.600002",
        "sh.600003",
        "sh.600004",
        "sh.600005",
    ]
    caps = {c: dict(notice=days[0], effective=days[1], status="ok") for c in codes}
    tape = _tape(days, codes)
    tables = {
        d: (
            {c: 0 for c in codes[2:]},
            {c: (True, True) for c in codes[:2]},
            {c: 0 for c in codes[:2]},
            {c: Decimal(0) for c in codes[:2]},
        )
        for d in days[-7:-1]
    }
    tables[days[-4]][1][codes[0]] = (True, False)
    tables[days[-2]][3][codes[1]] = Decimal("1.01")
    del tables[days[-5]][0][codes[2]]
    tape[days[-3]][codes[3]]["vendor_trade_status"] = "0"
    event = dict(announcement_date=days[0], share_multiplier=2, cash_per_share_before_tax=0)
    actions = {
        (codes[4], days[-2]): event,
        (codes[5], days[-2]): dict(event, share_multiplier=1, cash_per_share_before_tax=0.1),
    }
    r = window_audit(days[-1], caps, days, tables, tape, actions, (codes[6], days[-5]))
    assert r["both"] == 7 and r["comparable"] == 1 and r["zero_both"] == 1
    assert r["balances"] == {codes[5]: [0, 0]} and r["cash"] == 1
    assert r["excluded"] == {
        codes[0]: ["sz_unavailable"],
        codes[1]: ["sz_amount_check"],
        codes[2]: ["sh_not_listed"],
        codes[3]: ["halt_or_uncertain"],
        codes[4]: ["units_changed"],
        codes[6]: ["paid_rights"],
    }
    del tables[days[-4]]
    with pytest.raises(ValueError, match="Missing"):
        window_audit(days[-1], caps, days, tables, tape, actions, ("other", days[0]))


def test_composition_compares_same_date_medians_and_handles_empty_sample():
    days = _days(241)
    caps = {"sh.600001": {"total": "20"}, "sz.000001": {"total": "10"}}
    tape = _tape(days, list(caps))
    tape[days[-1]]["sh.600001"]["amount"] += 600
    paired = composition(days, caps, {"sh.600001": [0, 0]}, tape, {})
    assert paired["total"] == dict(eligible=15, comparable=20)
    assert paired["amount60"] == dict(eligible=1005, comparable=1010)
    assert composition(days, caps, {}, tape, {})["vol20"]["comparable"] is None


def test_volume_scaling_does_not_scale_ex_day():
    days = _days(60)
    c = "sh.600000"
    tape = _tape(days, [c])
    event = dict(announcement_date=days[0], share_multiplier=2)
    assert denominator(days, c, tape, {(c, days[30]): event}) == 750
    assert denominator(days, c, tape, {(c, days[0]): event}) == 500
    with pytest.raises(ValueError):
        denominator(days[1:], c, tape, {})


def test_excludes_five_day_volume_and_future_information():
    all_days = _days(242)
    days = all_days[:-1]
    code = "sh.600000"
    tape = _tape(all_days, [code])
    caps = {code: dict(total=1000000, float=600000)}
    market = {d: 1000 + j for j, d in enumerate(all_days)}

    def frame():
        return formation(days, tape, {}, market, caps, {code: [5, 105]})

    original = frame()
    assert original.loc[code, "score"] == pytest.approx(-0.2)
    for d in days[-6:]:
        tape[d][code]["volume"] = 50000
    tape[all_days[-1]][code]["close"] = 1
    market[all_days[-1]] = 20000
    pd.testing.assert_frame_equal(frame(), original)
    tape[days[-7]][code]["volume"] = 200
    assert frame().loc[code, "normal_volume"] == pytest.approx(6100 / 12)


def test_avoidance_handles_all_ties_and_boundary_ties():
    y = pd.Series([1.0, 2.0, 4.0, 5.0, 8.0, 10.0, 20.0, 40.0, 50.0, 100.0])
    tied = tail(y * 0, y)
    assert tied["avoid"] == pytest.approx(0)
    score = pd.Series([-1, 0, 0, 1, 2, 3, 4, 5, 6, 7])
    r = tail(score, y)
    assert r["weak"] == pytest.approx(2)
    assert r["avoid"] == pytest.approx(-r["spread"] / 4)
    assert tail(score[::-1], y[::-1]) == pytest.approx(r)


def test_matches_manual_rank_projection():
    rng = np.random.default_rng(149)
    frame = pd.DataFrame(rng.normal(size=(85, len(CONTROLS))), columns=CONTROLS)
    frame["sh"] = rng.integers(0, 2, size=85)
    frame["score"] = rng.integers(-5, 6, size=85)
    y = pd.Series(rng.normal(size=85))
    z = np.column_stack([np.ones(85), frame.sh, frame[list(CONTROLS)].rank()])
    u = np.column_stack([y.rank(), frame.score.rank()])
    expected = np.corrcoef((u - z @ np.linalg.pinv(z) @ u).T)[0, 1]
    assert partial(frame, y) == pytest.approx(expected)
    with pytest.raises(ValueError, match="order"):
        partial(frame, y[::-1])


def test_fixed_gate_and_calendar_year_split():
    def record(year):
        item = dict(
            partial=0.1,
            ic=0.09,
            weak=-0.02,
            pool=0,
            spread=-0.02,
            avoid=0.005,
            exit=year + "-12-31",
        )
        item["sub"] = {"without_double_zero": dict(n=50, partial=0.07)}
        return item

    records = {
        d: record(d[:4])
        for year in ("2021", "2022")
        for d in pd.bdate_range(year + "-01-01", periods=24).strftime("%Y-%m-%d")
    }
    assert summarize(records, True)["passed"]
    assert not summarize(records, False)["passed"]
    for d, r in records.items():
        if d.startswith("2022"):
            r["partial"] = -0.01
    r = summarize(records, True)
    assert not r["passed"] and not r["checks"]["annual_ic"]
    assert r["ci95"] == interval(np.array([0.1] * 24 + [-0.01] * 24))
    records[min(records)] = {"error": "unknown"}
    assert summarize(records, True)["reason"] == "incomplete labels"
