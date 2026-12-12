"""Cross-sectional research regressions using only synthetic, in-memory data."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from qtrade.backtest.factors import (
    FactorMiningReport,
    FactorScore,
    FactorWindowScore,
    _build_symbol_factor_data,
    _daily_buckets,
    _factor_sample,
    _layer_window,
    _score_window,
    _split_by_date,
    _validation_start,
    build_factor_candidates,
    evaluate_factor,
    factor_report_to_markdown,
    limit_factor_report,
    run_factor_layering,
    run_factor_mining,
    sort_factor_report,
    sort_factor_scores,
    write_factor_report_csv,
)


def _sample(factors, returns, dates=None):
    n = len(factors)
    return pd.DataFrame({
        "date": dates if dates is not None else [date(2024, 1, 2)] * n,
        "symbol": [f"stock_{i}" for i in range(n)],
        "factor": factors,
        "target_return": returns,
    })


def _bars():
    close = np.arange(10.0, 50.0)
    return pd.DataFrame({
        "date": pd.bdate_range("2024-01-02", periods=len(close)),
        "symbol": "000001.SZ", "close": close, "high": close + 1,
        "low": close - 1, "volume": 1000.0,
    })


def test_daily_ic_does_not_pool_market_regimes():
    sample = _sample(
        [0, 1, 2, 100, 101, 102], [.02, .01, 0, 1.02, 1.01, 1],
        [date(2024, 1, 2)] * 3 + [date(2024, 1, 3)] * 3,
    )
    assert sample["factor"].rank().corr(sample["target_return"].rank()) > 0
    score = _score_window(sample)
    assert score.ic == pytest.approx(-1)
    assert score.rank_ic == pytest.approx(-1)
    assert score.n_ic_dates == 2
    assert score.n_spread_dates == 0
    assert np.isnan(score.spread_return)


def test_daily_ic_is_date_weighted_not_observation_weighted():
    sample = _sample(
        list(range(3)) + list(range(6)),
        list(range(3)) + list(reversed(range(6))),
        [date(2024, 1, 2)] * 3 + [date(2024, 1, 3)] * 6,
    )
    assert _score_window(sample).rank_ic == pytest.approx(0)
    assert _score_window(sample).ic == pytest.approx(0)


def test_layer_returns_use_daily_groups_and_equal_day_weights():
    sample = _sample(
        list(range(5)) + list(range(100, 110)),
        list(range(5)) + list(range(10, 20)),
        [date(2024, 1, 2)] * 5 + [date(2024, 1, 3)] * 10,
    )
    layer = _layer_window(sample, groups=5)
    score = _score_window(sample)
    assert layer.n_layer_dates == 2
    assert [b.n_obs for b in layer.buckets] == [3] * 5
    assert layer.top_return == pytest.approx((4 + 18.5) / 2)
    assert layer.bottom_return == pytest.approx((0 + 10.5) / 2)
    assert score.top_return == layer.top_return
    assert score.bottom_return == layer.bottom_return
    assert score.n_spread_dates == 2
    first = sample.iloc[:5]
    pd.testing.assert_frame_equal(
        _daily_buckets(first, groups=5), _daily_buckets(sample, groups=5).iloc[:5],
    )


def test_constant_or_small_cross_sections_are_missing_not_zero():
    sample = _sample(
        [1, 1, 1, 2, 3], [1, 2, 3, 4, 5],
        [date(2024, 1, 2)] * 3 + [date(2024, 1, 3)] * 2,
    )
    for part in (sample, sample.iloc[:0]):
        score = _score_window(part)
        assert score.n_ic_dates == 0
        assert np.isnan(score.rank_ic)
        assert np.isnan(score.ic)
        layer = _layer_window(part, groups=3)
        assert layer.n_layer_dates == 0
        assert np.isnan(layer.spread_return)


def test_invalid_days_do_not_dilute_daily_ic_average():
    sample = _sample(
        [1, 2, 3, 4, 4, 4], [1, 2, 3, 1, 2, 3],
        [date(2024, 1, 2)] * 3 + [date(2024, 1, 3)] * 3,
    )
    score = _score_window(sample)
    assert score.n_ic_dates == 1
    assert score.rank_ic == pytest.approx(1)


def test_ties_are_not_split_by_symbol_or_input_order():
    sample = _sample([0, 0, 1, 1, 2, 2], list(range(6)))
    buckets = _daily_buckets(sample, groups=3)
    assert len(buckets) == 6
    assert buckets.groupby("factor")["bucket"].nunique().eq(1).all()
    shuffled = _daily_buckets(sample.sample(frac=1, random_state=7), groups=3)
    pd.testing.assert_frame_equal(buckets.sort_index(), shuffled.sort_index())
    assert _daily_buckets(_sample([1] * 6, list(range(6))), groups=3).empty


def test_label_dates_are_metadata_not_candidate_factors():
    bars = _bars()
    data = _build_symbol_factor_data(bars, windows=[2], horizon_days=5)
    assert data.loc[0, "label_end_date"] == bars.loc[5, "date"]
    assert data["label_end_date"].tail(5).isna().all()
    candidates = build_factor_candidates(data, include_interactions=True)
    assert len(candidates) == 25
    assert all("label_end_date" not in name for name in candidates)


def test_purging_uses_actual_label_end_dates_including_missing_sessions():
    bars = _bars().drop(index=[8, 9, 10]).reset_index(drop=True)
    data = _build_symbol_factor_data(bars, windows=[2], horizon_days=5)
    sample = _factor_sample(data, data["ret_2"])
    boundary = _validation_start(data, train_ratio=.5)
    train, validation = _split_by_date(sample, train_ratio=.5, split_date=boundary)
    assert not train.empty and not validation.empty
    assert train["label_end_date"].max() < validation["date"].min()
    crossing = sample[(sample["date"] < boundary) & (sample["label_end_date"] >= boundary)]
    assert not crossing.empty
    assert set(crossing.index).isdisjoint(train.index)
    assert (validation["date"] >= boundary).all()


def test_candidate_warmup_does_not_move_validation_boundary():
    data = _build_symbol_factor_data(_bars(), windows=[2, 10], horizon_days=5)
    scores = [evaluate_factor(
        data, name=name, values=data[name], expression=name, horizon_days=5, train_ratio=.7,
    ) for name in ("ret_2", "ret_10")]
    assert scores[0].test_start == scores[1].test_start
    assert scores[0].train_end == scores[1].train_end
    assert scores[0].train_start != scores[1].train_start


def test_missing_label_end_or_duplicate_symbols_fail_closed():
    data = _build_symbol_factor_data(_bars(), windows=[2], horizon_days=5)
    with pytest.raises(ValueError, match="label_end_date"):
        _factor_sample(data.drop(columns="label_end_date"), data["ret_2"])
    duplicate = pd.concat([data, data], ignore_index=True)
    with pytest.raises(ValueError, match="重复"):
        _factor_sample(duplicate, duplicate["ret_2"])


def _factor_score(name, train_ic, valid_ic):
    return FactorScore(
        name=name, expression=name, horizon_days=5,
        train=FactorWindowScore(30, train_ic, train_ic, .1, .0, .1, 10, 6),
        test=FactorWindowScore(30, valid_ic, valid_ic, .1, .0, .1, 10, 6),
        train_start=None, train_end=None, test_start=None, test_end=None,
    )


def test_default_selection_never_uses_validation_scores(tmp_path):
    rows = [_factor_score("train_winner", .8, .1), _factor_score("valid_winner", .1, .9)]
    report = FactorMiningReport(["A", "B", "C"], date(2024, 1, 2), date(2024, 5, 1), 5, .7, rows)
    assert sort_factor_scores(list(reversed(rows)))[0].name == "train_winner"
    assert report.best_by_train_rank_ic_abs.name == "train_winner"
    changed = [replace(row, test=replace(row.test, rank_ic=-1)) for row in rows]
    assert sort_factor_scores(changed)[0].name == "train_winner"
    assert limit_factor_report(sort_factor_report(report), top=1).rows[0].name == "train_winner"
    exploratory = limit_factor_report(sort_factor_report(report, sort_by="test_rank_ic_abs"), top=1)
    assert exploratory.rows[0].name == "valid_winner"
    assert exploratory.sort_by == "test_rank_ic_abs"
    markdown = factor_report_to_markdown(exploratory)
    assert "仅用于探索" in markdown and "最终测试区间" in markdown
    csv = pd.read_csv(write_factor_report_csv(exploratory, tmp_path / "factors.csv"))
    assert csv.iloc[0]["sort_by"] == "test_rank_ic_abs"
    assert csv.iloc[0]["test_role"] == "validation"
    assert csv.iloc[0]["evaluation_basis"] == "daily_cross_section_v2"


def test_no_evidence_is_not_stable_and_does_not_win_sorting():
    missing = _factor_score("missing", float("nan"), .9)
    zero = _factor_score("zero", 0, .9)
    positive = _factor_score("valid", .5, .1)
    assert not missing.stable_rank_ic_sign
    assert not zero.stable_rank_ic_sign
    assert positive.stable_rank_ic_sign
    assert sort_factor_scores([missing, zero, positive]) == [positive, zero, missing]


@pytest.mark.parametrize("symbols", [["A"], ["A", "A", "A"], ["A", "B"]])
def test_cross_section_rejects_insufficient_distinct_symbols_before_loading(symbols):
    kwargs = dict(symbols=symbols, start=date(2024, 1, 1), end=date(2024, 2, 1))
    with pytest.raises(ValueError, match="3 个不同标的"):
        run_factor_mining(**kwargs)
    with pytest.raises(ValueError, match="3 个不同标的"):
        run_factor_layering(**kwargs, factor_name="ret_5")
