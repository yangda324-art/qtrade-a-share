import numpy as np
import pandas as pd
import pytest

from qtrade.backtest import single_transfer as metrics
from scripts import study_single_transfer as study


def sample() -> pd.DataFrame:
    sections = []
    for year, n in metrics.PERIODS.items():
        i = np.arange(n)
        d = pd.bdate_range(year + "-01-02", periods=5 * n + 21)
        marks = {
            key: d[5 * i + offset].strftime("%Y-%m-%d")
            for key, offset in [("signal", 0), ("entry", 1), ("exit", 21)]
        }
        sections.append(
            pd.DataFrame(
                dict(
                    **marks,
                    cohort=i % 4,
                    scheduled=i % 4 == 0,
                    ic=0.08 + 0.01 * np.sin(i),
                    market=0.0,
                    coverage=0.995,
                    cover5=0.99,
                    top5=0.01,
                    top20=0.02,
                    observed=20,
                    spread=0.01,
                    g1=0.01,
                    g2=0.005,
                    g3=0.003,
                    g4=0.001,
                    g5=0.0,
                )
            )
        )
    return pd.concat(sections, ignore_index=True)


def test_single_scores_have_frozen_signs_and_ties() -> None:
    x = np.arange(1, 101)
    x[1] = 1
    a = np.column_stack((x, -x))
    r = (2 * pd.DataFrame(a).rank().to_numpy()).astype(np.uint16)
    score = study.score_day(a, r, np.array([0.04, 0.03, -0.08, 0.06]))
    assert score[0, 0] > score[-1, 0] and score[0, 1] < score[-1, 1]
    assert score[0, 2] > score[-1, 2] and score[0, 3] > score[-1, 3]
    assert (score[0] == score[1]).all()
    with pytest.raises(ValueError):
        study.score_day(a, r + 1, np.ones(4))


def test_missing_labels_are_not_replaced() -> None:
    score = np.arange(100.0)
    head = study.membership(np.arange(100), score)
    y = score.copy()
    y[99] = np.nan
    result = metrics.measure(score, head, y)
    assert result["observed"] == 19 and result["cover5"] == pytest.approx(0.8)
    assert result["top20"] == pytest.approx(np.mean(y[80:99]) - np.nanmean(y))
    assert result["top5"] == pytest.approx(np.mean(y[95:99]) - np.nanmean(y))


def test_bad_annual_clock_and_overlap_stop_review() -> None:
    frame = sample()
    metrics.validate_calendar(frame)
    with pytest.raises(ValueError):
        metrics.validate_calendar(frame.iloc[1:])
    frame.loc[0, "exit"] = frame.at[5, "entry"]
    with pytest.raises(ValueError):
        metrics.validate_calendar(frame)


def test_ic_does_not_override_inconsistent_portfolio_or_coverage() -> None:
    panel = sample()
    summary, r = metrics.summarize(panel)
    assert r["passed"] and summary.iloc[0].rotations == 30
    assert metrics.lower_bound(panel, 4) == r["lower"]["4"]
    panel.loc[panel.scheduled & (panel.signal < "2026"), "top20"] = -0.001
    _, r = metrics.summarize(panel)
    assert not r["passed"] and not r["checks"]["top20"]
    panel.loc[0, "observed"] = 17
    assert not metrics.summarize(panel)[1]["checks"]["coverage"]


def test_block_gate_does_not_count_stock_days_as_observations() -> None:
    panel = sample()
    panel["ic"] = np.where(np.arange(len(panel)) % 20 < 12, 0.24, -0.26)
    _, r = metrics.summarize(panel)
    assert r["checks"]["rank_ic"] and r["checks"]["hit"]
    assert not r["checks"]["lower"] and not r["passed"]


def test_missing_reasons_use_only_post_entry_actions_and_original_endpoints() -> None:
    from types import SimpleNamespace

    from scripts.audit_single_transfer import reasons

    panel = SimpleNamespace(
        codes=list("abcdef"),
        dates=[f"2024-05-{k:02d}" for k in range(1, 23)],
        endings={"a": "2024-05-22"},
        bars=np.ones((6, 22, 9)),
        anomalies=np.zeros((6, 22), bool),
    )
    panel.bars[0, -1, 7] = np.nan
    panel.bars[1, 1, 7] = 0
    panel.bars[2, -1, 0] = 0
    panel.bars[3, 3, 7] = np.nan
    panel.anomalies[4, -1] = True
    panel.anomalies[5, 1] = True
    assert reasons(panel, 0, np.arange(6)).tolist() == [
        "ended",
        "entry",
        "exit",
        "gap",
        "action",
        "ok",
    ]
