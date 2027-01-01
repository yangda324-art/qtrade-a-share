from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import score_fixed_validation as frozen
from scripts import study_fixed_validation as validation


def test_bounded_prices(tmp_path: Path) -> None:
    index = dict(
        names=["a", "b", "c"], dates=["2022-12-30", "2023-01-03", "2024-12-31", "2025-01-02"]
    )
    data = np.arange(108, dtype=float).reshape(3, 4, 9)
    path = tmp_path / "fixture.npy"
    np.save(path, data)
    dates = index["dates"][1:3]
    bars, stamp = frozen.read_slice(path, index, ["b", "a"], dates)
    np.testing.assert_array_equal(bars, data[[1, 0], 1:3])
    data[:, 3] = -1
    np.save(path, data)
    assert frozen.read_slice(path, index, ["b", "a"], dates)[1] == stamp
    with pytest.raises(ValueError, match="interval"):
        frozen.read_slice(path, index, ["b"], index["dates"][1:])


def test_mixed_date_projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip
    import json

    monkeypatch.setattr(frozen.raw, "OUT", tmp_path)
    sources = {"actions/001.json.gz": "missing newer page"}
    (tmp_path / "actions").mkdir()
    for i, dates in enumerate([["2025-01-02", "2024-12-31"], ["2023-12-29"]], 2):
        key = f"actions/{i:03}.json.gz"
        rows = [dict(SECUCODE="x", EX_DIVIDEND_DATE=d) for d in dates]
        (tmp_path / key).write_bytes(
            gzip.compress(json.dumps(dict(response=dict(result=dict(data=rows)))).encode())
        )
        sources[key] = frozen.raw.fingerprint(tmp_path / key)
    rows = list(frozen.dated_rows(sources, "actions", "EX_DIVIDEND_DATE"))
    assert [r["EX_DIVIDEND_DATE"] for r in rows] == ["2023-12-29", "2024-12-31"]


def test_decision_is_per_model_and_strict() -> None:
    days = pd.date_range("2024-01-01", periods=44, freq="7D")
    rows = []
    for day in days:
        for model in frozen.MODELS:
            row = dict(
                signal=day,
                quarter=day.quarter,
                model=model,
                ic=0.03,
                partial_ic=0.02,
                benchmark=0.01,
                g1=0.015,
                g2=0.014,
                g3=0.013,
                g4=0.012,
                g5=0.009,
                spread=0.006,
                top1=0.01,
                top5=0.005,
                cover1=1.0,
                cover5=1.0,
            )
            if model == "equal":
                row["g3"] = row["g2"]
            if model == "ols":
                row["partial_ic"] = 0.019
            if model == "elastic":
                row["ic"] = 0.029
            rows.append(row)
    tab = validation.summarize(pd.DataFrame(rows))["summary"].set_index("model")
    assert not tab.loc["equal", "groups"]
    assert not tab.loc["ols", "controls"]
    assert not tab.loc["elastic", "prediction"]
    assert tab.index[tab.passed].tolist() == ["ridge"]


def test_missing_score_blocks_labels(tmp_path: Path) -> None:
    import json

    record = dict(
        plan=frozen.PIN,
        models=frozen.MODELS,
        script=frozen.raw.fingerprint(Path(frozen.__file__)),
        dates={},
    )
    (tmp_path / "predictions.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Incomplete"):
        validation.locked(tmp_path, pd.DataFrame(dict(signal=["2024-01-03"])))


def test_isolated_twenty_day_unpaid_dividend() -> None:
    from scripts import replay_fixed_validation

    replay_fixed_validation.launch(
        [
            "-c",
            "from scripts.replay_fixed_validation import reconcile\n"
            + """
import pandas as pd
from qtrade.backtest import batch_swing as engine, size_diversification as auditor
days = pd.bdate_range("2024-03-01",periods=31).strftime("%Y-%m-%d").tolist()
codes = [f"sh.60{i:04}" for i in range(20)]
tape = {d:{c:dict(open=10, close=10, preclose=10, vendor_trade_status="1",
                  vendor_is_st="0", observed_activity_blocked=False, volume=2000000)
           for c in codes} for d in days}
event = dict(event_id="div", code=codes[0], record_date=days[2], ex_date=days[3],
             cash_per_share_before_tax=.1, bonus_per_share=0, capitalization_per_share=0,
             bonus_listing_date=None, cash_pay_date=None)
stats,ledger=engine.batch_replay(tape,[event],{},days,days[1:],{days[1]:codes, days[21]:[]})
amount,alerts=reconcile(ledger,[event],{})
assert not alerts and amount==1390
marks=ledger["marks"]
assert marks[1]["cash"] == marks[2]["cash"]
assert marks[1]["receivables"] == 0 and marks[2]["receivables"] == amount
assert marks[-1]["market_value"] == 0 and marks[-1]["receivables"] == amount
stats.update(unpaid=amount,total_cost=round(sum(stats["costs"].values()),2))
auditor.audit(ledger,stats,tape,{(codes[0],days[3])},20)
""",
        ]
    )
