import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.factor_horizons import (
    HORIZONS,
    STAGES,
    YEARS,
    Panel,
    measure,
    paired_intervals,
    panels,
    summarize,
    windows,
)
from qtrade.strategies.research_cost_overhang import independent
from qtrade.strategies.research_volatility import remove_controls
from scripts.study_factor_horizons import replay, schedule


def test_matching_and_calendar_buffer():
    days = pd.bdate_range("2023-01-02", periods=127).strftime("%Y-%m-%d").tolist()
    paths = windows(days + ["2024-01-02"], days[::10], "2023")
    assert list(paths) == days[:61:10]
    assert paths[days[60]][61] == days[-6]
    assert paths[days[0]][61] == paths[days[60]][1]
    with pytest.raises(ValueError, match="cadence"):
        windows(days, days[::20], "2023")
    with pytest.raises(ValueError, match="calendar"):
        windows(days + ["2025-01-02"], days[::10], "2023")


def test_liquidation_signal_is_one_session_before_exit():
    calendar, manifest = [], {}
    for y in YEARS:
        days = pd.bdate_range(y + "-01-02", periods=127).strftime("%Y-%m-%d").tolist()
        calendar.extend(days)
        manifest[y] = {
            d: dict(
                nonoverlap=[60] if j % 6 == 0 else [10],
                exits={"60": path[61]},
                factors={"d1": {"target": ["a"]}},
            )
            for j, (d, path) in enumerate(windows(days, days[::10], y).items())
        }
    plans = schedule(manifest, calendar, "d1")
    assert plans["2023"] == {calendar[0]: ["a"], calendar[60]: ["a"], calendar[120]: []}


def test_fixed_rankings_and_opposite_controls():
    rng = np.random.default_rng(11)
    codes = [f"{i:06}" for i in range(130)]
    x = pd.DataFrame(rng.normal(size=(130, 21)), index=codes).rank()
    delay = pd.Series(rng.normal(size=130), index=codes)
    score = remove_controls(delay.rank(), x)
    row = dict(
        controls=x.to_dict("list"),
        codes=codes,
        d1=delay.tolist(),
        score=score.tolist(),
        target=score.nlargest(20).index.tolist(),
    )
    frame = pd.DataFrame(
        rng.normal(size=(130, 5)), index=codes, columns=["cgo", "r60", "r120", "r240", "turn240"]
    )
    frame["mass"] = 0.8
    frame.loc[codes[0], "mass"] = 0.79
    raw, _, cgo = independent(frame, row)
    names = cgo.nlargest(20).index.tolist()
    group = panels(row, frame, codes[1:], names)
    assert group["mutual"].score.index.equals(cgo.index)
    assert abs(group["mutual"].score.corr(raw.rank())) < 1e-10
    assert abs(cgo.corr(delay.loc[cgo.index].rank())) < 1e-10
    with pytest.raises(ValueError, match="selection"):
        panels(row, frame, codes[1:], names[::-1])


def test_unknown_stock_never_replaced_or_dropped():
    rng = np.random.default_rng(8)
    x = pd.DataFrame({"x": rng.random(45)})
    score = pd.Series(rng.random(45))

    def make(n):
        s = score.iloc[:n]
        return Panel(x.iloc[:n], s, s.nlargest(20).index.tolist())

    group = dict(d1=make(45), cgo=make(40), mutual=make(40))
    y = {h: pd.Series(rng.random(45)) for h in HORIZONS}
    y[40].iloc[-1] = np.nan
    result = measure(group, y)
    assert result["d1"] is None and len(result["cgo"]) == 4


def test_paired_draws_keep_constant_difference_and_equal_year_weights():
    values = {}
    for year, n, level in (("2023", 12, 0.0), ("2024", 18, 0.1)):
        ref = np.arange(n) * 0.001 + level
        values[year] = np.column_stack((ref + 0.03, ref))
    result = paired_intervals(values, 60)
    assert result["block"] == 6
    assert result["delta"] == pytest.approx([0.03, 0.03])
    assert result == paired_intervals(values, 60)
    assert 0.08 <= result["partial"][0] < result["partial"][1] < 0.098


def test_gate_uses_primary_and_first_nonoverlap_only(tmp_path):
    def sample():
        return {
            "metrics": {
                "d1": {
                    str(h): dict(
                        partial=h / 1000, mutual=0.02, ic=0.01, top=0.01, lift=0.01, spread=0.02
                    )
                    for h in HORIZONS
                }
            }
        }

    periods = {k: {i: sample() for i in range(18)} for k in STAGES}
    good = summarize(periods, "d1")
    assert good["passed"]
    assert good["stages"]["2024"]["60"]["sparse_n"] == 3
    for year in YEARS:
        for i in range(0, 18, 6):
            periods[year][i]["metrics"]["d1"]["60"]["partial"] = -0.01
    bad = summarize(periods, "d1")
    assert bad["pooled"]["60"]["partial"] > 0
    assert not bad["checks"]["sparse_partial"] and not bad["passed"]
    out = tmp_path / "horizons"
    out.mkdir()
    assert not replay(out, {"d1": bad}, {}, {}, ())["d1"]["replayed"]
    assert not list(out.iterdir())
    periods["2023"][0]["metrics"]["d1"] = None
    assert summarize(periods, "d1")["reason"] == "unknown_labels"
