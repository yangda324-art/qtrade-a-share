"""Synthetic tests; no historical data or model training."""

import pandas as pd
import pytest

from qtrade.backtest.right_tail import EXCLUDED, diagnostics, evaluate, event_counts

NAMES = [f"s{i:02d}" for i in range(40)]
PICKS = {"base": NAMES[:20], "add": NAMES[1:21], "interaction": NAMES[20:]}
DATES = [f"{y}-01-{i:02d}" for y in ("2023", "2024") for i in range(1, 24)]


def _returns() -> pd.Series:
    return pd.Series(0.0, index=[*NAMES, EXCLUDED])


def test_exclude_everywhere_no_replacement_and_average_rank_tie() -> None:
    y = _returns()
    y[EXCLUDED] = 1.5
    y["s21"] = 0.20
    y[["s22", "s23"]] = 0.10
    y["s39"] = 0.099
    picks = PICKS | {"interaction": [EXCLUDED, *NAMES[21:]]}
    row = event_counts(picks, y)
    assert row["size"] == dict(base=20, add=20, interaction=19, pool=40)
    assert row["large"]["interaction"] == row["large"]["pool"] == ["s21", "s22", "s23"]
    assert row["relative"]["interaction"] == row["extreme"]["pool"] == ["s21"]
    assert EXCLUDED not in row["large_returns"]


def test_repeated_events_and_overlapping_lists() -> None:
    y = _returns()
    y[["s00", "s20", "s21"]] = 0.11
    result = diagnostics({d: event_counts(PICKS, y) for d in DATES})
    counts = result["summary"]["pooled"]["large"]["interaction"]
    assert counts == dict(slots=920, hits=92, names=2, dates=46, rate=0.1, recall=2 / 3)
    audit = result["attribution"]
    assert audit["changes"]["base"] == dict(added=92, lost=46, shared=0)
    assert audit["changes"]["add"] == dict(added=46, lost=0, shared=46)
    assert (audit["names"], audit["dates"]) == (1, 46)
    assert audit["peak_codes"] == [("s21", 46)]
    assert result["consider_classifier"]


def test_one_date_cannot_pass_and_empty_dates_count() -> None:
    y = _returns()
    rows = dict.fromkeys(DATES, event_counts(PICKS, y))
    y[NAMES[20:]] = 0.11
    rows[DATES[0]] = event_counts(PICKS, y)
    result = diagnostics(rows)
    contrast = result["tests"]["base"]
    assert contrast["mean"] == pytest.approx(1 / 46)
    assert contrast["leave_one_out"][0] == 0
    assert contrast["interval"][0] == 0
    assert not result["consider_classifier"]


def test_must_beat_additive_even_if_better_than_pool_and_base() -> None:
    y = _returns()
    y["s20"] = 0.12
    result = diagnostics(dict.fromkeys(DATES, event_counts(PICKS, y)))
    tests = result["tests"]
    assert tests["base"]["passed"] and tests["pool"]["passed"]
    assert not tests["add"]["passed"] and not result["consider_classifier"]


def test_reject_invalid_lists_and_unexpected_dates() -> None:
    with pytest.raises(ValueError, match="distinct"):
        event_counts(PICKS | {"base": ["s01"] * 20}, _returns())
    with pytest.raises(ValueError, match="review years"):
        evaluate({}, {}, {"P": 1, "V": 1, "X": 1})
    with pytest.raises(ValueError, match="46 review dates"):
        diagnostics({})
