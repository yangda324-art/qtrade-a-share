import numpy as np
import pytest

from qtrade.backtest.etf_residual import Panel, evaluate, project
from qtrade.strategies.etf_residual import SIGNALS, fit
from scripts import run_etf_residual as runner


def test_matches_peer_svd_and_targets_excluded() -> None:
    rng = np.random.default_rng(123)
    data = rng.normal(size=(20, 8, 12))
    current = rng.normal(size=(5, 12))
    model = fit(data)
    assert not model.weights.diagonal().any()
    z = (data.reshape(-1, 12) - model.mean) / model.scale
    for j in range(12):
        keep = np.arange(12) != j
        _, _, vt = np.linalg.svd(z[:, keep], full_matrices=False)
        scores = z[:, keep] @ vt[:3].T
        slope = np.linalg.lstsq(scores, z[:, j], rcond=None)[0]
        peers = ((current - model.mean) / model.scale)[:, keep]
        expected = (peers @ vt[:3].T @ slope) * model.scale[j]
        np.testing.assert_allclose(model.common(current)[:, j], expected, atol=1e-10)
        changed = current.copy()
        changed[:, j] += 1000
        np.testing.assert_allclose(model.common(changed)[:, j], model.common(current)[:, j])


def test_no_forward_labels_in_fit_or_signals() -> None:
    data = np.random.default_rng(42).normal(size=(23, 8, 15))
    before = project(data)
    assert SIGNALS == (0, 1, 2, 4, 5)
    np.testing.assert_array_equal(before.target, data[20:, [1, 2, 3, 5, 6], :])
    np.testing.assert_allclose(before.mean[1, 0], data[1:21].mean(axis=(0, 1)))
    data[20, 1:] += 200
    data[21:] *= -1
    after = project(data)
    np.testing.assert_array_equal(before.common[0, 0], after.common[0, 0])
    np.testing.assert_array_equal(before.mean[0], after.mean[0])
    assert not np.array_equal(before.target[0, 0], after.target[0, 0])


def test_flat_history_and_missing_data_rejected() -> None:
    with pytest.raises(ValueError, match="variation"):
        fit(np.ones((20, 8, 16)))
    with pytest.raises(ValueError, match="Incomplete"):
        project(np.full((21, 8, 35), np.nan))
    with pytest.raises(ValueError, match="Rank deficient"):
        fit(np.tile(np.arange(160).reshape(20, 8, 1), (1, 1, 12)))


def test_pairing_zero_calls_and_true_price_target() -> None:
    y = np.tile(np.arange(-7, 8, dtype=float), (30, 5, 1))
    y[1::2] *= -1
    y[:, :, 7] = y[:, :, 6]
    raw = y.copy()
    raw[::2, 0, 0] = 0
    mu = np.zeros((len(y), 1, 15))
    p = Panel(raw, mu, mu + 1, raw + y, y)
    result = evaluate(p, "train")
    assert result["passed"]
    assert result["metrics"]["residual"]["ba"]["value"] == 1
    assert result["metrics"]["raw"]["ba_by_etf"][0] == pytest.approx(0.05)
    assert result["metrics"]["residual"]["ic"]["value"] == pytest.approx(1)
    assert result["differences"]["raw"]["better_funds"] == 15
    assert result == evaluate(p, "train")
    # No incremental benefit when the common component vanishes.
    identical = evaluate(Panel(-y, mu, mu + 1, y * 0, y), "validation")
    assert not identical["passed"]
    assert identical["differences"]["raw"]["ba"]["ci95"] == [0, 0]


def test_missing_target_class_does_not_silently_drop_fund() -> None:
    data = np.random.default_rng(23).normal(size=(30, 8, 16))
    panel = project(data)
    panel.target[:, :, 0] = 0
    with pytest.raises(ValueError, match="lacks"):
        evaluate(panel, "train")


@pytest.mark.parametrize("stop", ["train", "validation", "review"])
def test_sequential_gates(tmp_path, monkeypatch, stop: str) -> None:
    seen = []

    def stub(out, entries, calendar, window):
        seen.append(window.name)
        return {"passed": window.name != stop}

    monkeypatch.setattr(runner, "run_stage", stub)
    runner.sequential(tmp_path, [], ())
    assert seen[-1] == stop
