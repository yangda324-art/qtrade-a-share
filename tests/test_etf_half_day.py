from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.backtest.etf_half_day import evaluate, observation
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI, EtfBar
from scripts import run_etf_half_day as runner


def test_signal_and_target_exclude_lunch_and_last_bar() -> None:
    bars = [
        EtfBar(datetime.combine(date(2026, 2, 2), t, SHANGHAI), D(10), D(21), D(8), D(10), 100)
        for t in BAR_ENDS
    ]
    bars[23] = replace(bars[23], close=D("10.1"))
    bars[24] = replace(bars[24], open=D(9), close=D("19.5"))
    bars[25] = replace(bars[25], open=D(20))
    bars[46] = replace(bars[46], close=D("19.9"))
    assert observation(tuple(bars)) == (100, -50)
    bars[24] = replace(bars[24], open=D(18))
    bars[47] = replace(bars[47], close=D(12))
    assert observation(tuple(bars)) == (100, -50)
    with pytest.raises(ValueError, match="Shanghai"):
        observation(tuple(bars[1:]))


def test_sign_and_magnitude_are_separate() -> None:
    x = np.tile([[1.0], [1.0], [1.0], [-1.0], [-1.0]], (12, 2))
    y = np.tile([[1.0], [1.0], [-20.0], [-30.0], [-30.0]], (12, 2))
    r = evaluate(x, y, "train")
    assert r["checks"] == {"direction": True, "positive_bull": False, "positive_difference": True}
    assert not r["passed"] and r["bull_bp"]["value"] == -6
    assert evaluate(x, x, "train")["passed"]
    assert not evaluate(x, -x, "validation")["passed"]


def test_flats_count_in_mean_and_invalid_etf_cannot_be_dropped() -> None:
    x = np.tile([[1.0], [1.0], [0.0], [-1.0], [-1.0]], (10, 2))
    y = np.tile([[4.0], [0.0], [6.0], [-3.0], [-1.0]], (10, 2))
    r = evaluate(x, y, "train")
    assert r["counts_up_flat_down"]["bull"] == [20, 20, 0]
    assert r["trials"] == 60 and r["bull_bp"]["value"] == 2
    assert r["ba"]["value"] == 1 and r["slope"]["value"] == pytest.approx(2)
    y[:, 1] = 1
    assert not evaluate(x, y, "review")["passed"]


@pytest.mark.parametrize("fail", ["train", "validation", "review"])
def test_no_later_stage_after_failure(tmp_path, monkeypatch, fail) -> None:
    called = []

    def fake(out, entries, calendar, window):
        called.append(window.name)
        return {"passed": window.name != fail}

    monkeypatch.setattr(runner, "run_stage", fake)
    runner.sequential(tmp_path, [], ())
    expected = ["train", "validation", "review"]
    assert called == expected[: expected.index(fail) + 1]
