from datetime import date, timedelta

import pytest

from qtrade.backtest.size_portfolios import finish, signal_days, yearly
from qtrade.backtest.swing_runoff import replay_reserved
from qtrade.data.research_size_portfolios import actions
from qtrade.strategies.research_size_portfolios import targets


def test_continuous_ten_days_and_reserve() -> None:
    d = [(date(2021, 1, 4) + timedelta(days=i)).isoformat() for i in range(727)]
    signals, exit_day = signal_days(d)
    assert signals == d[:720:10] and exit_day == d[720]
    assert len(d[d.index(exit_day) + 2 :]) == 5


def test_targets_use_announcements_not_lookahead() -> None:
    names = [f"sh.60{i:04}" for i in range(35)]
    rows = {c: {"close": 10} for c in names}
    amihud = {c: 100 - i for i, c in enumerate(names)}
    shares = {
        c: [
            dict(
                shares=200 - i,
                listed=i + 1,
                effective="2021-01-04",
                change="2021-01-04",
                notice="2021-01-01",
            )
        ]
        for i, c in enumerate(names)
    }
    shares[names[-1]].append(
        dict(
            shares=500, listed=300, effective="2021-01-04", change="2021-01-04", notice="2021-01-04"
        )
    )
    result = targets("2021-01-04", amihud, rows, shares)
    assert result["small_total"] == names[::-1][:10]
    assert result["small_float"] == names[:10]
    assert result["amihud"] == names[:10] and result["baseline"] == names
    shares[names[15]] = []
    with pytest.raises(ValueError, match="Unknown historical size"):
        targets("2021-01-04", amihud, rows, shares)


def test_skip_out_of_window_record_before_decoding(tmp_path) -> None:
    path = tmp_path / "archive.json"
    path.write_bytes(
        b'[\n  {\n    "code": "x",\n    "ex_date": "2024-01-02",\n'
        b'    "announcement_date": "2024-01-01",\n'
        b'    "record_date": "2024-01-01",\n    not-json\n  }\n]'
    )
    assert actions(path) == []


@pytest.mark.parametrize("suspended", [False, True])
def test_position_held_over_new_year_or_unsettled(suspended) -> None:
    dates = [(date(2022, 12, 22) + timedelta(days=i)).isoformat() for i in range(23)]
    c = "sh.600020"
    tape = {
        d: {
            c: dict(
                open=10,
                close=10,
                preclose=10,
                vendor_is_st="0",
                vendor_trade_status="1",
                observed_activity_blocked=False,
                volume=10000000,
            )
        }
        for d in dates
    }
    if suspended:
        for d in dates[12:]:
            tape[d][c]["vendor_trade_status"] = "0"
    stats, ledger = replay_reserved(
        tape, [], {}, dates, dates[1], dates[-1], {dates[1]: [c], dates[11]: [c], dates[21]: []}
    )
    annual = yearly(ledger["marks"])
    assert annual["2022"]["end"] == annual["2023"]["start"] != 3500000
    assert len([x for x in ledger["journal"] if x["side"] == "buy"]) == 1
    if suspended:
        assert finish(stats, ledger, dates[1:])["invalid"] == "unsettled_claim"
        assert "annualized" not in stats
    else:
        assert stats["cycles"] == 1
        assert ledger["journal"][-1]["date"] == dates[12]


def test_annualized_uses_three_years_and_net_cash() -> None:
    days = ["2021-01-04", "2022-12-30", "2023-12-21", "2023-12-22", "2023-12-29"]
    marks = [
        dict(date=d, net_assets=net, cash=net, market_value=0, tax_reserve=0, receivables=0)
        for d, net in zip(days, [3500000, 3850000, 4658500, 4658500, 4658500], strict=True)
    ]
    evidence = dict(
        marks=marks, attempts=[], runoff=dict(exit_signal=days[2], retry_dates=days[4:])
    )
    assert finish({"costs": {}}, evidence, days)["annualized"] == pytest.approx(0.10)
    marks[-1]["market_value"] = 10
    with pytest.raises(ValueError, match="Unsettled"):
        finish({"costs": {}}, evidence, days)
