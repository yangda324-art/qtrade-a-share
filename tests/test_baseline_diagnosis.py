import gzip
import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.baseline_diagnosis import GROUPS, contributions, paired_max_test
from qtrade.backtest.baseline_robustness import summarize
from qtrade.data import research_diagnosis_prefix as prefix


def test_daily_gzip_stops_without_later_decoding(tmp_path):
    def row(day):
        return [day, "x", "1", "2", "0.9", "1.1", "1", "10", "11", "3", "1", "0"]

    source = dict(
        fields=prefix.FIELDS.split(","),
        kind="daily",
        start="2020-01-01",
        code="x",
        rows=[row("2020-01-02"), row(prefix.END)],
    )
    path = tmp_path / "bars.gz"
    path.write_bytes(gzip.compress(json.dumps(source).encode()[:-2] + b',["2024-01-02",invalid'))
    assert [r["session_date"] for r in prefix.prices(path, "x")] == ["2020-01-02", prefix.END]
    source["rows"][-1] = row("2024-01-02")
    path.write_bytes(gzip.compress(json.dumps(source).encode()))
    with pytest.raises(ValueError, match="Unexpected price date"):
        prefix.prices(path, "x")


def test_archived_distributions_filter_before_decoding(tmp_path):
    path = tmp_path / "flat.gz"
    path.write_bytes(
        gzip.compress(
            b'{"data":[{"EX_DIVIDEND_DATE":"2024-01-03","value":INVALID},'
            b'{"EX_DIVIDEND_DATE":"2023-02-08 00:00:00","SECURITY_CODE":"000001"}]}'
        )
    )
    assert list(prefix.distributions(path, ["sz.000001"])["sz.000001"]) == ["2023-02-08"]
    payments = dict(
        code="x",
        years=[dict(year=y, fields=prefix.DIVIDEND_FIELDS, rows=[]) for y in range(2020, 2024)],
    )
    path.write_bytes(
        gzip.compress(json.dumps(payments).encode()[:-2] + b',{"year":2024,"rows":INVALID')
    )
    assert prefix.payments(path, "x") == {}


def test_caps_end_on_last_scheduled_tick(tmp_path):
    stamps = pd.date_range("2021-01-04", periods=71, freq="14D").strftime("%Y-%m-%d").to_list()
    data = {d: {str(i): {} for i in range(20)} for d in [*stamps, "2023-12-07"]}
    path = tmp_path / "cap.gz"
    path.write_bytes(gzip.compress(json.dumps(data).encode()[:-1] + b',"2024-01-02":INVALID'))
    assert prefix.snapshots(path) == data
    data.pop(stamps[0])
    path.write_bytes(gzip.compress(json.dumps(data).encode()))
    with pytest.raises(ValueError, match="prefix"):
        prefix.snapshots(path)


def test_annual_boundary_explicit_and_no_cross_year():
    x = pd.DataFrame(
        dict(
            day=[f"2023-{m:02}-01" for m in range(1, 12)],
            n=20,
            ic=0.1,
            monotone=True,
            q1=0,
            q2=1,
            q3=2,
            q4=3,
            q5=4,
        )
    )
    assert summarize(x, year="2023")["rows"] == 220
    with pytest.raises(ValueError):
        summarize(x)
    with pytest.raises(ValueError):
        summarize(x.assign(day=x.day.str.replace("2023", "2024")), year="2024")


def test_fixed_score_ablation_is_not_refitting():
    rng = np.random.default_rng(26)
    columns = sorted(set().union(*GROUPS.values()) | {"open_price"})
    x = pd.DataFrame(rng.normal(size=(100, len(columns))), columns=columns)
    w = pd.Series(rng.normal(size=len(columns)), index=columns)
    f = pd.DataFrame(
        dict(
            total=rng.uniform(1, 5, 100),
            float=rng.uniform(0.1, 0.9, 100),
            score=x @ w,
            outcome=rng.normal(size=100),
        )
    )
    rows, vifs = contributions(x, f, w.to_dict())
    assert len(rows) == 25 and len(vifs) == 18
    y = f.outcome.rank()
    for row in rows:
        cols = list(GROUPS.get(row["mask"], [row["mask"]]))
        expected = x.drop(columns=cols) @ w.drop(cols)
        assert row["delta"] == pytest.approx(y.corr(f.score.rank()) - y.corr(expected.rank()))
    with pytest.raises(ValueError):
        contributions(x, f.assign(score=f.score * 2), w.to_dict())


def test_block_flips_reset_at_year_boundary():
    dates = [f"{y}-{i:02}-01" for y in ("2022", "2023") for i in range(1, 12)]
    d = pd.DataFrame(np.random.default_rng(83).normal(size=(22, 3)), index=dates)
    maxima = []
    for signs in product((-1, 1), repeat=12):
        s = [signs[(i // 11) * 6 + (i % 11) // 2] for i in range(len(d))]
        maxima.append(abs(s @ d.to_numpy()).max())
    p = (np.array(maxima)[:, None] >= np.abs(d.to_numpy().sum(axis=0)) - 1e-12).mean(axis=0)
    np.testing.assert_allclose(paired_max_test(d), p)
    with pytest.raises(ValueError):
        paired_max_test(d.iloc[::-1])
