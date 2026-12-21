import numpy as np
import pytest

from qtrade.backtest.etf_noise_breadth import INITIAL, LOOKBACK, breadth, evaluate, forecast


def test_threshold_is_prior_absolute_moves_with_strict_boundary() -> None:
    am = np.tile([-1.0, 2.0, -3.0], (LOOKBACK + 2, 1))
    am[-2] = [1.0, 4.0, 0]
    am[-1] = [0.0, 2.1, 3.0]
    np.testing.assert_allclose(breadth(am), [[2 / 3, 1 / 3], [2 / 3, 1 / 3]])
    np.testing.assert_allclose(breadth(am, ["a", "a", "b"]), [[0.5, 0.25], [0.75, 0.5]])
    am[-1] *= 1000
    np.testing.assert_allclose(breadth(am)[0], [2 / 3, 1 / 3])


def test_expanding_forecast_never_sees_current_label() -> None:
    x = np.arange(INITIAL + 5.0)
    y = 1.2 * x + 5
    design = np.column_stack((np.ones_like(x), x))
    original = forecast(design, y)
    np.testing.assert_allclose(original, y[INITIAL:])
    y[INITIAL + 1 :] += 500
    np.testing.assert_allclose(forecast(design, y)[:2], original[:2])


def test_known_breadth_signal_and_balanced_classes() -> None:
    am = np.random.default_rng(123).normal(size=(116, 8))
    pm = np.zeros_like(am)
    pm[LOOKBACK:] = (100 * breadth(am)[:, 1] - 30)[:, None]
    result = evaluate(am, pm, ["a", "b"] * 4)
    assert result["days"] == 62
    assert result["scores"]["abnormal"]["rmse_bp"] < 1e-10
    assert result["gain_over"]["class_ordinary"]["value"] == pytest.approx(1)
    assert result["passed"]


def test_reject_bad_inputs() -> None:
    am = np.ones((80, 2))
    with pytest.raises(ValueError, match="aligned"):
        breadth(am, ["a"])
    with pytest.raises(ValueError, match="Rank"):
        forecast(am, np.arange(len(am)))
    am[1, 1] = np.nan
    with pytest.raises(ValueError):
        breadth(am)
