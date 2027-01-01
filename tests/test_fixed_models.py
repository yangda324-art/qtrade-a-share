"""Synthetic data only. No archive or network dependencies."""

import numpy as np
import pandas as pd
import pytest

from qtrade.strategies import research_fixed_models as fm
from scripts import study_fixed_models as study


def test_balanced_reduced_problem_matches_direct_dense_fits():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import ElasticNet, Ridge

    rng = np.random.default_rng(19)
    moments, blocks = [], []
    for n in [40, 87, 131]:
        x = rng.normal(size=(n, 9))
        x[:, 2] = x[:, 0] + 0.015 * x[:, 1] + 0.01 * x[:, 2]
        y = 0.3 * x[:, 0] - 0.2 * x[:, 6] + rng.normal(size=n)
        y[3] = np.nan
        moments.append(fm.gram(x, y))
        keep = np.isfinite(y)
        target = pd.Series(y[keep]).rank().to_numpy()
        target = (target - target.mean()) / target.std()
        blocks.append(np.column_stack([x[keep], target]) / np.sqrt(keep.sum() * 3))
    raw = np.vstack(blocks)
    X, Y = raw[:, :-1], raw[:, -1]
    for (model, a, b), (weights, kkt) in fm.fit_grid(np.array(moments)).items():
        if model == "ridge":
            ref = Ridge(alpha=b, fit_intercept=False).fit(X, Y).coef_
        elif model == "elastic":
            ref = (
                ElasticNet(
                    alpha=(a + b) / len(Y),
                    l1_ratio=a / (a + b),
                    fit_intercept=False,
                    tol=1e-11,
                    max_iter=30000,
                )
                .fit(X, Y)
                .coef_
            )
        else:
            ref = np.linalg.lstsq(X, Y, rcond=None)[0]
        np.testing.assert_allclose(weights, ref, atol=1e-8)
        assert kkt < 1e-8


def test_missing_label_does_not_promote_replacement_and_ties_share_boundary():
    scores = np.arange(100, dtype=float)
    scores[-2:] = 100.0
    gross = np.arange(100, dtype=float)
    weights = fm.bucket(scores, 0, 0.01)
    np.testing.assert_allclose(weights[-2:], [0.5, 0.5])
    gross[-1] = np.nan
    assert fm.headroom(weights, gross) == (98.0, 0.5)
    fifths = [fm.bucket(scores, i / 5, (i + 1) / 5) for i in range(5)]
    np.testing.assert_allclose(np.mean(fifths, axis=0), 0.01)
    np.testing.assert_allclose(fm.rank_ic(np.column_stack([scores, -scores]), gross), [1.0, -1.0])


def test_center_missing_and_rank_before_gross():
    ranks = np.array([[2, 2], [4, 0], [6, 4]], dtype=np.uint16)
    x = fm.matrix(ranks)
    np.testing.assert_allclose(x.std(axis=0), 1.0)
    assert x[1, 1] == 0.0
    with pytest.raises(ValueError):
        fm.matrix(np.vstack([ranks, [0, 0]]))


def test_selection_cannot_use_next_quarter_and_rejects_zero_forecasts():
    history = {
        tuple([t]): {(k, a, b): 0.1 for k, grid in fm.PENALTIES.items() for a, b in grid}
        for t in (6, 12, 18)
    }
    folds = [(np.arange(t - 4), np.array([t])) for t in (6, 12)]
    history[(6,)][("ridge", 0.0, 0.02)] = 0.103
    history[(12,)][("elastic", 0.02, 0.40)] = np.nan
    before, _ = fm.choose(history, folds)
    assert before["ridge"] == ("ridge", 0.0, 0.40)
    assert before["elastic"] == ("elastic", 0.02, 0.10)
    history[(18,)][("ridge", 0.0, 0.02)] = 1.0
    assert fm.choose(history, folds)[0] == before


def test_fold_rejects_both_types_of_leakage():
    clock = pd.DataFrame(
        dict(
            signal=["2022-11-01", "2022-12-19", "2023-01-06", "2023-03-07"],
            exit=["2022-12-01", "2023-01-18", "2023-02-10", "2023-04-10"],
        )
    )

    def check(train, test):
        return study.dated_folds(clock, {"q": [(np.array(train), np.array(test))]})

    assert len(check([0], [2])) == 1
    with pytest.raises(ValueError, match="Training labels"):
        check([0, 1], [2])
    with pytest.raises(ValueError, match="Validation labels"):
        check([0], [2, 3])


def test_reversing_final_validation_labels_cannot_change_its_weights():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(45)
    sessions = pd.bdate_range("2022-01-03", "2023-12-29")
    clock = pd.DataFrame(
        {
            "signal": sessions[:-21:5].strftime("%Y-%m-%d"),
            "exit": sessions[21::5].strftime("%Y-%m-%d"),
        }
    )
    runs = {
        q: study.roll.inner(clock, int((clock.exit < str(pd.Period(q).start_time.date())).sum()))
        for q in study.roll.PERIODS
    }
    runs["replay"] = study.roll.inner(clock, len(clock))
    fixed = pd.Series({"A": 1, "B": -1, "C": 1})
    sections = []
    for _ in range(len(clock)):
        r = np.stack([rng.permutation(np.arange(1, 41)) * 2 for _ in fixed], axis=1)
        y = r[:, 0] - r[:, 1] + rng.normal(0, 10, 40)
        sections.append(study.Section(np.arange(40), r, np.ones((40, 1)), y))

    def replay():
        moments = np.array([fm.gram(fm.matrix(s.ranks), s.gross) for s in sections])
        run = study.study(fixed, clock, runs, sections, moments)
        return run["weights"].query("period != 'refit'"), run["daily"].query("period == '2023Q4'")

    original, before = replay()
    for i in runs["replay"][-1][1]:
        sections[i].gross *= -1
    repeated, after = replay()
    pd.testing.assert_frame_equal(original, repeated)
    np.testing.assert_allclose(before.ic, -after.ic, atol=1e-12)
