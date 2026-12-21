import numpy as np
import pandas as pd
import pytest

from qtrade.strategies.research_w036_a import responses
from scripts.study_w036 import partial
from scripts.study_w036_a import annual, diagnostics, gap_bounds, reaction


def test_alignment_ratio_and_both_standardizations():
    rng = np.random.default_rng(3601)
    o, c, v = [rng.uniform(2, 10, size=(36, 4)) for _ in range(3)]
    idx = pd.Index(list("abcd"))
    f = responses(o, c, v, idx)
    for j in range(4):
        raw = v[20:35, j]
        rel = np.array([v[i, j] / np.mean(v[i - 20 : i, j]) for i in range(20, 35)])
        np.testing.assert_allclose(f.relative[:, j], rel)
        for k, x in enumerate((raw, rel)):
            for m, y in enumerate((c[-15:, j] - o[-15:, j], c[-15:, j] / o[-15:, j] - 1)):
                assert f.scores.iloc[j][f"A{k}{m}"] == pytest.approx(-np.corrcoef(x, y)[0, 1])
    for k in ("A00", "A11"):
        np.testing.assert_allclose(f.scores[k], f.scores[k + "_high"] + f.scores[k + "_low"])
    v[-1] *= 1000
    pd.testing.assert_frame_equal(responses(o, c, v, idx).scores, f.scores)
    np.testing.assert_allclose(responses(o * 2, c * 2, v * 3, idx).scores, f.scores, atol=1e-12)
    with pytest.raises(ValueError):
        responses(o, c, np.ones_like(v), idx)


@pytest.mark.parametrize("b", [0.003, -0.005])
def test_piecewise_slopes_and_day_and_stock_controls(b):
    rng = np.random.default_rng(2)
    d = rng.uniform(-0.8, 0.8, (15, 20))
    d[0, 0] = 0
    ret = (
        0.003 * d.clip(min=0)
        + b * d.clip(max=0)
        + rng.normal(size=(15, 1))
        + rng.normal(size=(1, 20))
    )
    result = reaction(1 + d, ret)
    assert result["up10_bp"] == pytest.approx(3.0)
    assert result["down10_bp"] == pytest.approx(-b * 1000)
    assert result["asymmetry_bp"] == pytest.approx(3.0 - b * 1000, abs=1e-9)
    assert result["flat_n"] == 1
    with pytest.raises(ValueError):
        reaction(np.ones_like(d), ret)


def test_conditional_ranks_and_attribution():
    rng = np.random.default_rng(4)
    idx = pd.RangeIndex(120)
    o, c, v = [rng.uniform(2, 10, size=(36, 120)) for _ in range(3)]
    features = responses(o, c, v, idx)
    x = features.scores
    z = pd.DataFrame(rng.normal(size=(120, 6)))
    parts = pd.DataFrame(rng.normal(size=(120, 5)), columns=list("ABCDE"))
    parts.A = (-x.A00).rank(pct=True) * 2.21
    y = pd.Series(rng.normal(size=120))
    ref = pd.Series(
        dict(
            n=120,
            single=partial(-parts.A, y, z),
            unique_ic=partial(-parts.A, y, pd.concat([z, parts.drop(columns="A")], axis=1)),
        )
    )
    rows, _ = diagnostics(x, parts, z, y, set(range(60)), ref)
    for row in (rows[0], rows[3]):
        assert row["ic"] == pytest.approx(row["high_contribution"] + row["low_contribution"])
    with pytest.raises(ValueError):
        diagnostics(x, -parts, z, y, set(range(60)), ref)


def test_yearly_rules_do_not_use_each_others_data():
    frame = pd.DataFrame(
        [
            dict(
                year=y,
                day=f"{y}-{m:02}-01",
                variant=k,
                ic=float(y == "2021") * 0.1 + delta,
                single=0.01,
                rank_agreement=0.95,
                high_only=0.04,
                low_only=0.01,
                high_contribution=0.03,
                low_contribution=0.01,
            )
            for y in ("2021", "2022")
            for m in range(1, 12)
            for k, delta in (("A00", 0), ("A10", 0.02), ("A01", -0.01), ("A11", 0))
        ]
    )
    summary = annual(frame[frame.year == "2021"])
    assert summary.at["A10", "holm"] == pytest.approx(3 / 64)
    assert summary.eligible.sum() == 1
    assert not annual(frame[frame.year == "2022"]).eligible.any()
    assert gap_bounds(frame) == pytest.approx((-0.1, -0.1))
    with pytest.raises(ValueError):
        annual(frame)
