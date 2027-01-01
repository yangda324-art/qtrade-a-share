import time

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest import base_forward as metrics
from scripts import study_base_forward as study


def test_splits_exclude_both_sides_of_crossing_windows() -> None:
    dates = pd.bdate_range("2021-08-02", "2023-06-30")
    clock = pd.DataFrame(
        {
            k: dates[i : i + 400 : 5].strftime("%Y-%m-%d")
            for k, i in [("signal", 0), ("entry", 1), ("exit", 21)]
        }
    )
    folds = metrics.inner_folds(clock)
    for (tr, va), start, end in zip(
        folds,
        ["2022-01", "2022-04", "2022-07", "2022-10"],
        ["2022-04", "2022-07", "2022-10", "2023-01"],
        strict=True,
    ):
        assert clock.exit.iloc[tr].max() < start <= clock.signal.iloc[va].min()
        assert clock.exit.iloc[va].max() < end
        assert va[0] - tr[-1] > 1
        assert not np.intersect1d(tr, va).size
    clock.loc[0, "exit"] = "2024-01-02"
    with pytest.raises(ValueError):
        metrics.inner_folds(clock)


def test_pairwise_reorders_common_rows_splits_ties_and_skips_poor_coverage() -> None:
    x = np.random.default_rng(1).integers(1, 8, size=(40, 6))
    x[0:2, 0] = 0
    x[2:4, 1] = 0
    x[:6, 3] = 0
    x[:, 4] = 3
    x[:, 5] = 9 - x[:, 2]
    expected = pd.DataFrame(x).replace(0, np.nan).corr(method="spearman", min_periods=36)
    np.testing.assert_allclose(metrics.pairwise(x), expected.to_numpy(), atol=1e-12, equal_nan=True)


def test_fixed_anchors_free_path_and_no_increment_stop() -> None:
    rng = np.random.default_rng(56)
    x = rng.normal(size=(200, 5))
    y = x[:, 0].copy()
    y[3] = np.nan
    g = study.fm.gram(x, y)
    r = pd.Series(y[np.isfinite(y)]).rank().to_numpy()
    p = study.previous.Validation(x.T, y, np.empty((len(y), 0)), study.stats.unit(r - r.mean()))
    names = ["perfect", *study.data.BASES]
    folds = [([], np.array([k])) for k in range(4)]
    chosen, stages, trials = study.paths(
        names, np.arange(5), folds, [g] * 4, dict.fromkeys(range(4), p), time.monotonic()
    )
    for k, arm in enumerate("ABCD"):
        assert chosen[arm][0] == k + 1
        assert chosen[arm][1] == 0
    assert chosen["E"] == [0]
    assert stages.forced.sum() == 4
    assert not trials.loc[(trials.arm == "E") & (trials.step == 2), "winner"].any()


def test_paired_gates_need_consistent_gain_and_headroom() -> None:
    t = np.arange(44)
    ref = pd.DataFrame(
        dict(signal=t, quarter=t // 11 + 1, cohort=t % 4, ic=t * 0.0001, excess=0.001)
    )
    good = ref.assign(ic=ref.ic + 0.004, excess=0.002)
    assert study.compare(good, ref)["passes"]
    assert not study.compare(good.assign(excess=-0.001), ref)["passes"]
    single = good.assign(ic=ref.ic + np.where(t < 11, 0.1, 0))
    bad = study.compare(single, ref)
    assert bad["quarters_up"] == 1 and not bad["ic_gate"]
    assert not study.compare(ref, ref)["passes"]
    with pytest.raises(ValueError):
        metrics.paired(good, ref.iloc[::-1])


def test_training_cannot_load_any_outcome_exiting_in_review(monkeypatch) -> None:
    clock = pd.DataFrame(
        {
            "signal": ["2021-12-01", "2022-01-03", "2022-12-20", "2023-01-04"],
            "exit": ["2021-12-29", "2022-02-08", "2023-01-18", "2023-02-08"],
        }
    )
    seen = []
    y = np.arange(30, dtype=float)
    names = study.data.BASES
    ranks = np.column_stack([np.roll(2 * (y + 1), i) for i in range(4)]).astype(np.uint16)

    def read_day(day, digest):
        seen.append(day)
        return None, ranks, None

    monkeypatch.setattr(study, "read_day", read_day)
    monkeypatch.setattr(study.pq, "ParquetFile", lambda path: None)
    monkeypatch.setattr(study, "outcomes", lambda tape, i, w, codes, rows: y if i == 0 else -y)
    folds = [(np.array([0]), np.array([1]))]
    grams, final, panels, _ = study.training(
        names,
        clock,
        folds,
        dict.fromkeys(clock.signal),
    )
    assert seen == ["2021-12-01", "2022-01-03"] and list(panels) == [1]
    direct = study.fm.gram(study.fm.matrix(ranks), y)
    np.testing.assert_allclose(grams[0], direct)
    np.testing.assert_allclose(final[:-1, -1], 0, atol=1e-12)
