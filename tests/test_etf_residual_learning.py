import numpy as np
import pytest

from qtrade.backtest.etf_clock_interaction import INITIAL
from qtrade.backtest.etf_residual_learning import dataset, evaluate, ranking, walk_forward
from qtrade.strategies.etf_residual_learning import LASSO, MAIN, RIDGE, design, forecast
from scripts.run_etf_residual_learning import training_data


def test_same_clock_volume_and_no_future_features() -> None:
    rng = np.random.default_rng(74)
    moves = rng.normal(size=(23, 8, 15))
    volumes = rng.integers(1, 100, size=moves.shape)
    rv = rng.random(moves.shape)
    before = dataset(moves, volumes, rv)
    expected = np.log(volumes[20, 4] / np.median(volumes[:20, 4], axis=0))
    np.testing.assert_allclose(before["A"][0, 3], expected)
    np.testing.assert_array_equal(before["Y"][0], moves[20, [1, 2, 3, 5, 6]])
    np.testing.assert_allclose(before["D"][0, 3], moves[20, 4].std())
    for panel in (moves, volumes, rv):
        panel[20, 5:] *= 100
        panel[21:] *= 100
    after = dataset(moves, volumes, rv)
    for k in MAIN:
        np.testing.assert_array_equal(before[k][0, :4], after[k][0, :4])
    assert not np.array_equal(before["Y"][0, 3], after["Y"][0, 3])
    volumes[0, 0, 0] = 0
    with pytest.raises(ValueError, match="half-hour"):
        dataset(moves, volumes, rv)


def test_window_guard_precedes_input_access() -> None:
    with pytest.raises(ValueError, match="first-half"):
        training_data([{}], ("2026-01-05",) * 115 + ("2026-07-01",))


def test_products_centered_on_history_and_known_interaction_recovered() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(40)
    train, today = rng.normal(size=(400, 5)), rng.normal(size=(7, 5))
    x, z = design(train, today)
    np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(x.std(axis=0), 1)
    np.testing.assert_allclose(z[:1], design(train, today[:1])[1])
    y = 0.7 + 2 * train[:, 0] * train[:, 1]
    preds, trace = forecast(train, y, today)
    np.testing.assert_allclose(preds["m2_ols"], 0.7 + 2 * today[:, 0] * today[:, 1])
    assert "SA" not in trace["models"]["without_sa_ridge"]["standardized_slopes"]
    scaled = (y - y.mean()) / y.std()
    ridge = np.linalg.solve(x.T @ x / len(y) + RIDGE * np.eye(8), x.T @ scaled / len(y))
    np.testing.assert_allclose(preds["m2_ridge"], y.mean() + y.std() * (z @ ridge))
    lasso = np.array(list(trace["models"]["m2_lasso"]["standardized_slopes"].values()))
    grad = x.T @ (scaled - x @ lasso) / len(y)
    active = lasso != 0
    np.testing.assert_allclose(grad[active], LASSO * np.sign(lasso[active]), atol=1e-8)
    assert (abs(grad[~active]) <= LASSO + 1e-8).all()


def test_expanding_fit_excludes_current_day_and_future() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(15)
    days = tuple(f"d{i:03}" for i in range(INITIAL + 2))
    data = {k: rng.normal(size=(len(days), 5, 10)) for k in (*MAIN, "Y")}
    before, trace = walk_forward(data, days)
    assert trace[0]["trained_through"] == days[INITIAL - 1]
    assert trace[1]["train_rows"] == (INITIAL + 1) * 50
    data["Y"][INITIAL:] += 1000
    data["S"][INITIAL, 1:] += 100
    data["A"][INITIAL + 1] += 100
    after, _ = walk_forward(data, days)
    for k, values in before.items():
        np.testing.assert_allclose(values[0, 0], after[k][0, 0])
    with pytest.raises(ValueError, match="alignment"):
        walk_forward(data, days[::-1])


def test_ties_share_quintile_boundaries_and_constant_scores_abstain() -> None:
    y = np.arange(10, dtype=float).reshape(1, 1, 10)
    score = y.copy()
    score[..., :3] = 0
    stats, _ = ranking(score, y)
    assert stats["quintiles_bp"] == pytest.approx([1, 2, 4.5, 6.5, 8.5])
    stats, ic = ranking(y * 0, y)
    assert ic is None and stats["invalid_cross_sections"] == 1
    assert stats["quintiles_bp"] == pytest.approx([4.5] * 5)


def test_primary_gate_requires_gain_even_if_ols_is_perfect() -> None:
    days = tuple(f"d{i:03}" for i in range(30))
    y = np.random.default_rng(6).normal(size=(30, 5, 10))
    preds = {"zero": y * 0, "mean": y * 0, "m0_ols": y / 3, "without_sa_ridge": y / 2}
    for model in ("ols", "ridge", "lasso"):
        preds["m1_" + model] = y / 2
        preds["m2_" + model] = y.copy()
    good = evaluate(y, y, preds, days)
    assert good["candidate"] and good["primary_gain"]["value"] == pytest.approx(1)
    assert good["metrics"]["m2_ridge"]["positive_up_rate"] == 1
    preds["m2_ridge"] = preds["m1_ridge"].copy()
    preds["m2_ridge"][0] = y[0]
    bad = evaluate(y, y, preds, days)
    assert not bad["candidate"] and not bad["checks"]["without_peak"]
    assert bad["gain_excluding_peak"] == 0
