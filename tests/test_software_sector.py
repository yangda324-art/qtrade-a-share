import numpy as np
import pandas as pd
import pytest

from qtrade.data.research_industry import SOFTWARE, IndustryHistory
from qtrade.strategies import research_neutral_target as nt
from qtrade.strategies import research_software_sector as sector
from scripts.study_software_sector import SoftwareTraining, paired_scores


def monthly() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("2022-01-31", "a", SOFTWARE),
            ("2022-01-31", "b", SOFTWARE),
            ("2022-02-28", "a", "other"),
            ("2022-02-28", "c", SOFTWARE),
        ],
        columns=["snapshot_date", "code", "industry"],
    ).assign(industryClassification="证监会行业分类", updateDate=lambda x: x.snapshot_date)


def test_as_of_membership_is_one_prior_snapshot_not_forward_or_per_code() -> None:
    history = IndustryHistory(monthly())
    codes = np.array(["a", "b", "c"])
    indices, record = history.select("2022-02-28", codes, SOFTWARE)
    assert indices.tolist() == [0, 1] and record["snapshot"] == "2022-01-31"
    indices, record = history.select("2022-03-01", codes, SOFTWARE)
    assert indices.tolist() == [2] and record["unknown"] == 1
    for day in ("2022-01-31", "2022-04-25"):
        with pytest.raises(ValueError):
            history.select(day, codes, SOFTWARE)


def test_reject_duplicate_forward_and_missing_month() -> None:
    frame = monthly()
    for bad in [
        pd.concat([frame, frame]),
        frame.assign(updateDate="2022-04-01"),
        frame.replace("2022-02-28", "2022-03-31"),
    ]:
        with pytest.raises(ValueError):
            IndustryHistory(bad)


def test_rerank_preserves_missing_and_ties() -> None:
    raw = np.array([[90, 0, 11], [0, 10, 11], [90, 12, 11], [73, 0, 11]], dtype=np.uint16)
    expected = [[5, 0, 5], [0, 2, 5], [5, 4, 5], [2, 0, 5]]
    assert sector.local_ranks(raw).tolist() == expected
    with pytest.raises(ValueError):
        sector.size_controls(np.array([[0, np.nan]]))


def test_paired_roster_excludes_only_unscoreable_rows_before_ranking() -> None:
    x = np.array([[20, 40], [10, 0], [11, 12], [0, 14]])
    arms = {"refit136": ([0], np.ones(1)), "sector": ([1], np.ones(1))}
    keep, scores = paired_scores(x, np.arange(4.0), arms)
    assert keep.tolist() == [True, False, True, False]
    np.testing.assert_allclose(scores, [[0.0, 1.0, 1.0], [2.0, -1.0, -1.0]])


def test_ridge_matches_prior_fixed_fit() -> None:
    rng = np.random.default_rng(79)
    x = rng.normal(size=(60, 8))
    g = x.T @ x / len(x)
    weights, err = sector.ridge(g)
    assert err < 1e-8
    np.testing.assert_allclose(weights, nt.fit(g)[0]["ridge"], atol=1e-10)


def test_training_cannot_read_the_following_quarter() -> None:
    training = object.__new__(SoftwareTraining)
    training.n_train = 93
    training.sections = []
    for i in (-1, 1, 93):
        with pytest.raises(ValueError, match="beyond training"):
            training.read(i)
