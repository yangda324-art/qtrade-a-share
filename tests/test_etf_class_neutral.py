from __future__ import annotations

import numpy as np
import pytest

from qtrade.backtest.etf_class_neutral import CLASSES, SCORES, evaluate, group_samples
from qtrade.strategies.etf_peer_momentum import PEERS
from scripts import run_etf_class_neutral as runner


def _panel() -> tuple[dict, np.ndarray, list, list, list]:
    names = [s for members in PEERS.values() for s in members]
    names += [f"other{i}" for i in range(35 - len(names))]
    groups = [k for k, count in CLASSES.items() for _ in range(count)]
    days = [f"d{i:02}" for i in range(20)]
    y = np.random.default_rng(42).normal(size=(len(days), 5, 35))
    return {"m1_ridge": y, "fixed_s": -y, "m2_ridge": -y}, y, names, groups, days


def test_shifts_and_joint_permutations_do_not_affect_within_group_tests() -> None:
    scores, y, names, groups, days = _panel()
    a = evaluate(scores, y, names, groups, days)
    offset = np.repeat([0, 500, 1000], list(CLASSES.values()))
    shifted = {k: (v - offset)[..., ::-1] for k, v in scores.items()}
    b = evaluate(shifted, (y + offset)[..., ::-1], names[::-1], groups[::-1], days)
    assert b["results"]["pool"]["m1_ridge"]["ic"]["value"] < 0.2
    assert all(a["evidence"].values()) and all(b["evidence"].values())
    for group in ("neutral", "equal_class", "equal_theme"):
        result = b["results"][group]
        assert result["m1_ridge"]["ic"]["value"] == pytest.approx(1)
        assert result["m1_minus_s_ic"]["value"] == pytest.approx(2)
        for key in ("spread_bp", "excess_bp"):
            expected = a["results"][group]["m1_ridge"][key]
            assert result["m1_ridge"][key]["ci95"] == pytest.approx(expected["ci95"])


def test_category_only_scores_cannot_pass_despite_pooled_correlation() -> None:
    _, y, names, groups, days = _panel()
    offsets = np.repeat([0, 500, 1000], list(CLASSES.values()))
    scores = {k: np.broadcast_to(offsets, y.shape) for k in SCORES}
    result = evaluate(scores, y + offsets, names, groups, days)
    assert result["results"]["pool"]["m1_ridge"]["ic"]["value"] > 0.5
    assert not any(result["evidence"].values())
    assert result["results"]["neutral"]["m1_ridge"]["ic"]["value"] is None
    assert result["results"]["neutral"]["m1_ridge"]["spread_bp"]["value"] == 0


def test_fixed_weights_not_implicit_equal_or_pair_weighting() -> None:
    scores, y, names, groups, days = _panel()
    scores["m1_ridge"] = y * np.repeat([1, -1, -1], list(CLASSES.values()))
    result = evaluate(scores, y, names, groups, days)["results"]
    assert result["neutral"]["m1_ridge"]["ic"]["value"] == pytest.approx(21 / 35)
    assert result["equal_class"]["m1_ridge"]["ic"]["value"] == pytest.approx(-1 / 3)


def test_ties_paired_valid_denominators_and_retaining_flat_slices() -> None:
    y = np.array([[[1, 3, 6]], [[4, 4, 4]], [[6, 3, 1]]], dtype=float)
    scores = {k: np.tile([0.0, 0.0, 1.0], (3, 1, 1)) for k in SCORES}
    scores["fixed_s"][2] = 1
    draws = np.array([[1, 2, 2], [0, 0, 1]])
    coverage, samples = group_samples(scores, y, draws)
    assert coverage["valid"] == 1
    assert coverage["constant"]["target"] == 1
    assert coverage["constant"]["fixed_s"] == 1
    values = samples["m1_ridge"]
    np.testing.assert_allclose(values["ic"], [np.sqrt(0.75), np.nan, np.sqrt(0.75)])
    assert values["spread_bp"][0] == pytest.approx((4 + 0 - 3.5) / 3)


def test_bad_dates_wrong_class_unknown_data_and_tampering_stop(tmp_path, monkeypatch) -> None:
    scores, y, names, groups, days = _panel()
    with pytest.raises(ValueError, match="misaligned"):
        evaluate(scores, y, names, groups, days[::-1])
    with pytest.raises(ValueError, match="peer group"):
        evaluate(scores, y, names, groups[::-1], days)
    y[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="misaligned"):
        evaluate(scores, y, names, groups, days)
    monkeypatch.setattr(runner, "PRIOR", tmp_path)
    (tmp_path / "protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed input"):
        runner.frozen()
