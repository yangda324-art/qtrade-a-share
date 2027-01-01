import numpy as np
import pandas as pd
import pytest

from qtrade.strategies import research_size_forward as fs
from scripts import study_size_forward as study


def test_smaller_cap_is_higher_with_midrank_ties() -> None:
    x = np.array([[1.0, 2.0], [2.0, 1.0], [1.0, 3.0]])
    assert fs.size_ranks(x).tolist() == [[5, 4], [2, 6], [5, 2]]
    x[1, 0] = np.nan
    with pytest.raises(ValueError):
        fs.size_ranks(x)


def test_schur_refits_are_full_ridge_not_frozen_previous_weights() -> None:
    rng = np.random.default_rng(95)
    x = rng.normal(size=(55, 7))
    x[:, 2] = x[:, 1]
    g = x.T @ x / len(x)
    for before in ([], [1], [3, 1]):
        choices = np.setdiff1d(np.arange(6), before)
        previous, new = fs.additions(g, before, choices)
        for i, k in enumerate(choices):
            z = x[:, [*before, k]]
            naive = np.linalg.solve(z.T @ z + len(z) * 0.1 * np.eye(z.shape[1]), z.T @ x[:, -1])
            np.testing.assert_allclose(np.r_[previous[:, i], new[i]], naive, atol=1e-12)


def test_rank_ic_ties_and_constants() -> None:
    y = np.array([1.0, 2.0, 2.0, 6.0, 4.0])
    x = np.array([[1.0, 1.0, 3.0, 6.0, 4.0], [4.0, 3.0, 2.0, 1.0, 0.0], [5.0] * 5])
    z = pd.Series(y).rank().to_numpy()
    scores = fs.rank_correlations(x, (z - z.mean()) / np.linalg.norm(z - z.mean()))
    expected = [pd.Series(v).rank().corr(pd.Series(y).rank()) for v in x[:2]]
    np.testing.assert_allclose(scores, [*expected, 0.0], atol=1e-12)


def test_stable_not_unconditionally_highest_and_stop() -> None:
    y = np.array([[0.5, 0.5, -0.02, -0.02], [0.01, 0.01, 0.01, -0.01], [0.001] * 4]).T
    names = np.array(["highest", "stable", "small"])
    table = fs.competition(names, y, np.zeros(4), False, np.arange(4))
    assert table.loc[table.winner, "factor"].tolist() == ["stable"]
    assert not fs.competition(names, y, np.full(4, 0.01), False, np.arange(4)).winner.any()
    initial = fs.competition(names[2:], y[:, [2]], np.zeros(4), True, np.arange(4))
    assert initial.winner.all()


def test_blocked_trials_match_full_scores_with_unobserved_labels() -> None:
    rng = np.random.default_rng(101)
    x = rng.normal(size=(80, 136))
    g = x.T @ x / len(x)
    y = x[:, -1].copy()
    y[[2, 31]] = np.nan
    good = np.isfinite(y)
    ranks = pd.Series(y[good]).rank().to_numpy()
    target = (ranks - ranks.mean()) / np.linalg.norm(ranks - ranks.mean())
    p = study.Validation(x[:, :-1].T, y, np.ones((len(y), 1)), target)
    scores = study.trial_scores([0], np.arange(1, 135), [g], [(None, [1])], {1: p})
    for j in [1, 2, 128, 129, 134]:
        ids = [0, j]
        prediction = x[:, ids] @ fs.weights(g, ids)
        np.testing.assert_allclose(
            scores[0, j - 1], study.fm.rank_ic(prediction, y)[0], atol=1.0e-12
        )
