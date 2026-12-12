from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from run_study import build_panel, match_volume, study_period


def bars(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({
        "session_date": sessions, "close": 100 * 0.99 ** np.arange(len(sessions)),
        "volume": 100.0, "vendor_trade_status": "1", "vendor_is_st": "0",
        "observed_activity_blocked": False,
    })


def test_signal_has_nonoverlapping_volume_windows_and_uses_no_future_values():
    dates = pd.bdate_range("2020-01-01", periods=33)
    frame = bars(dates)
    frame.loc[20:24, "volume"] = 200
    first = build_panel({"stock": frame}, [], dates)
    assert np.isnan(first.loc[23, "relative_volume"])
    assert first.loc[24, "relative_volume"] == 2
    assert first.loc[24, "past_return"] == pytest.approx(0.99**5 - 1)
    frame.loc[25, "close"] = frame.loc[25, "close"] * 2
    frame.loc[29, "close"] = frame.loc[29, "close"] * 2
    frame.loc[25, "volume"] = 5000
    revised = build_panel({"stock": frame}, [], dates)
    pd.testing.assert_frame_equal(first.loc[:24, ["past_return", "relative_volume"]],
                                  revised.loc[:24, ["past_return", "relative_volume"]])
    assert revised.loc[24, "target_return"] != first.loc[24, "target_return"]


def test_suspension_masks_windows_and_effective_actions_mask_volume():
    dates = pd.bdate_range("2020-01-01", periods=35)
    frame = bars(dates)
    frame.loc[26, "vendor_trade_status"] = "0"
    result = build_panel({"stock": frame}, [], dates)
    assert np.isnan(result.loc[24, "target_return"])
    assert np.isnan(result.loc[26, "relative_volume"])
    assert np.isnan(result.loc[28, "past_return"])
    frame.loc[26, "vendor_trade_status"] = "1"
    ex_date = dates[22]
    event = {"code": "stock", "ex_date": ex_date, "cash_per_share_before_tax": "0",
             "share_multiplier": "2"}
    frame.loc[22:, "close"] /= 2
    result = build_panel({"stock": frame}, [event], dates)
    assert result.loc[24, "past_return"] == pytest.approx(0.99**5 - 1)
    assert np.isnan(result.loc[24, "relative_volume"])


def test_matched_spread_uses_all_three_bins_and_never_moves_members_after_missing_labels():
    day = pd.Timestamp("2020-02-03")
    candidates = pd.DataFrame({
        "date": day,
        "past_return": np.linspace(-0.15, -0.01, 18),
        "relative_volume": np.tile(np.arange(1, 7), 3),
        "target_return": np.tile([0.03, 0.03, 0, 0, -0.01, -0.01], 3),
    })
    daily = match_volume(candidates)
    assert daily.loc[day, "matched_stocks"] == 12
    assert daily.loc[day, "spread"] == pytest.approx(0.04)
    candidates.loc[0, "target_return"] = np.nan
    assert match_volume(candidates).empty


def test_period_drops_boundary_labels_and_pairs_baseline_and_candidate_on_same_dates():
    dates = pd.bdate_range("2020-01-01", periods=7)
    panels = []
    for day, label, index in zip(dates[:2], dates[5:], range(2), strict=True):
        panels.append(pd.DataFrame({
            "date": day, "session_number": index, "label_date": label,
            "past_return": np.linspace(-0.15, -0.01, 18),
            "relative_volume": np.tile(np.arange(1, 7), 3),
            "target_return": np.linspace(0.05, 0.01, 18),
        }))
    result, daily = study_period(pd.concat(panels), str(dates[0].date()), str(dates[5].date()))
    assert result["eligible_stock_days"] == 18
    assert result["last_allowed_label"] == str(dates[5].date())
    assert result["ic_days"] == 1
    assert daily.loc[dates[0], "baseline_ic"] == pytest.approx(1)
    assert pd.isna(daily.loc[dates[1], "candidate_ic"])


def test_caliper_pairing_uses_price_and_does_not_rematch_unknown_outcomes():
    from run_balance_check import pair_stocks

    data = pd.DataFrame({
        "code": list("ABCDEF"),
        "past_return": [-0.06, -0.08, -0.061, -0.079, -0.0801, -0.061],
        "relative_volume": range(1, 7),
        "target_return": [0.05, 0.04, 0, 0, -0.02, -0.03],
    })
    pairs = pair_stocks(data, 0.0025)
    assert len(pairs) == 2
    assert [p[2] for p in pairs] == pytest.approx([0.06, 0.08])
    data.loc[data["code"].eq("F"), "target_return"] = np.nan
    revised = pair_stocks(data, 0.0025)
    assert len(revised) == 2
    assert [p[0] for p in revised] == [p[0] for p in pairs]
    assert np.isnan(revised[1][2])
