import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtrade.data.research_regularization import END, FIELDS, START, prices
from qtrade.strategies.research_regularization import (
    COLUMNS,
    GRID,
    fit,
    folds,
    sensitivity,
    top,
    tune,
)
from scripts import study_baseline_regularization as study


def test_dates_gate_precedes_decoding(tmp_path: Path):
    f = tmp_path / "fixture.gz"
    code = "sh.600000"
    header = json.dumps(dict(kind="daily", code=code, fields=FIELDS.split(","), rows=[]))
    row = json.dumps([START, code, "1", "2", "1", "2", "2", "100", "120", "3", "1", "0"])
    # Dummy malformed rows around the permitted slice must never reach JSON decoding.
    payload = header.replace("[]", '[["2020-12-31",invalid],' + row + ',["2024-01-01",invalid]]')
    f.write_bytes(gzip.compress(payload.encode()))
    assert prices(f, code, START)[0]["close"] == 2
    with pytest.raises(ValueError):
        prices(f, code, "2024-01-01")
    with pytest.raises(ValueError):
        prices(f, code, END)


def sample(n, seed):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, len(COLUMNS))), columns=COLUMNS)
    y = study.target(x.total + 0.4 * x.body + rng.normal(size=n))
    return x, y


def dates():
    d = pd.bdate_range("2022-01-04", periods=222).strftime("%Y-%m-%d").tolist()
    return {d[i]: d[i + 21] for i in range(0, 201, 20)}


def test_embargo_cannot_use_next_open_label():
    exits = dates()
    splits = folds(exits)
    assert list(map(len, splits.values())) == [5, 6, 7, 8, 9]
    assert all(exits[t] < d for d, train in splits.items() for t in train)
    exits[list(exits)[5]] = list(exits)[6]
    assert list(exits)[5] not in folds(exits)[list(exits)[6]]
    exits[list(exits)[5]] = list(exits)[5]
    with pytest.raises(ValueError):
        folds(exits)


def test_equal_date_weight_and_objective():
    pytest.importorskip("sklearn")
    train = {"2022-01-04": sample(91, 1), "2022-02-24": sample(41, 2)}
    gram = sum(x.T @ x / len(x) for x, y in train.values()) / 2
    rhs = sum(x.T @ y / len(x) for x, y in train.values()) / 2
    for grid in GRID.values():
        a, b = grid[0]
        w = fit(train, (a, b))
        g = gram @ w + b * w - rhs
        assert np.all(np.abs(g[w == 0]) <= a + 1e-8)
        assert np.allclose(g[w != 0], -a * np.sign(w[w != 0]), atol=1e-8, rtol=0)
    with pytest.raises(ValueError):
        fit({"2023-01-02": sample(43, 4)}, (0, 0))


def test_temporal_grid_and_deletion_stability():
    pytest.importorskip("sklearn")
    exits = dates()
    train = {d: sample(55, i) for i, d in enumerate(exits)}
    selected, cv = tune(train, exits)
    assert (cv.last_exit < cv.day).all() and len(cv) == 50
    test = {"2023-01-03": sample(60, 33)[0]}
    for name, penalty in selected.items():
        means = cv[cv.model == name].groupby(["a", "b"]).ic.mean()
        assert means.loc[penalty] == pytest.approx(means.max())
        w = fit(train, penalty)
        stats, table, periods = sensitivity(train, test, w, penalty)
        assert len(periods) == 11 and len(table) == 18 and 0 <= stats["retention"] <= 1


def test_repeated_scores_rank_by_code_and_constant_fails():
    f = pd.Series([2.0] + [1.0] * 21, index=list(range(21, -1, -1)))
    assert top(f) == [21, *range(19)]
    with pytest.raises(ValueError):
        top(f * 0)


def test_no_account_without_prediction_record(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        study.accounts(
            ([], {}, {}, {}, {}, {}, set()), ({}, {}, {}, {}, {}, "absent"), {}, tmp_path
        )
    assert not list(tmp_path.glob("*.started.json"))
