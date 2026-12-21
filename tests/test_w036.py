import numpy as np
import pandas as pd
import pytest

from qtrade.strategies.research_w036 import components
from scripts.study_w036 import attribute, partial, summarize


def test_delays_and_daily_average_amount():
    rng = np.random.default_rng(36)
    o, c, v, p, r, a = [rng.uniform(1, 10, size=(240, 30)) for _ in range(6)]
    table = components(o, c, v, p, r, a)
    volume = v.copy()
    volume[-1] *= 9
    ret = r.copy()
    ret[-6:] *= -1
    pd.testing.assert_frame_equal(table, components(o, c, volume, p, ret, a))
    expected = []
    for j in range(30):
        body = c[:, j] - o[:, j]
        daily = pd.Series(a[:, j]).rolling(20).mean()
        expected.append(
            [
                np.corrcoef(body[-15:], v[-16:-1, j])[0, 1],
                -body[-1],
                pd.Series(-r[-11:-6, j]).rank().iloc[-1],
                abs(np.corrcoef(daily.iloc[-6:], p[-6:, j])[0, 1]),
                (c[-200:, j].mean() - o[-1, j]) * body[-1],
            ]
        )
    np.testing.assert_allclose(
        table, pd.DataFrame(expected).rank(pct=True) * [2.21, 0.7, 0.73, 1.0, 0.6]
    )


def test_keep_original_rows_and_negative_orientation():
    rng = np.random.default_rng(36)
    parts = pd.DataFrame(rng.normal(size=(130, 5)), columns=list("ABCDE"))
    z = pd.DataFrame(rng.normal(size=(130, 6)))
    y = -parts.A + rng.normal(size=130) * 0.2
    parts.loc[0, "D"] = np.nan
    ref = {"n": 129, "partial": partial(parts.iloc[1:].sum(axis=1), y[1:], z.iloc[1:])}
    rows = attribute(parts, z, y, ref)
    assert all(row["n"] == 129 for row in rows)
    assert rows[0]["unique_ic"] > 0.8 and rows[0]["delta"] > 0
    with pytest.raises(ValueError):
        attribute(parts, z, y, dict(ref, partial=-ref["partial"]))
    with pytest.raises(ValueError):
        partial(parts.A, y[::-1], z)


def test_holm_five_one_sided_tests_and_annual_stability():
    frame = pd.DataFrame(
        [
            dict(
                day=f"2021-{m:02}-01",
                term=k,
                full=0.04,
                single=0.03,
                unique_ic=0.05 if k == "A" else -0.02,
                omitted=0.01,
                delta=0.03,
            )
            for m in range(1, 12)
            for k in "ABCDE"
        ]
    )
    stats = summarize(frame)
    assert stats.at["A", "holm"] == pytest.approx(5 / 64)
    assert stats.passed.sum() == 1
    assert stats.at["B", "p"] == 1
    with pytest.raises(ValueError):
        summarize(frame.iloc[1:])
