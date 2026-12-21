from __future__ import annotations

import gzip
import json
from hashlib import sha256

import numpy as np
import pytest

from qtrade.backtest.etf_class_neutral import CLASSES
from qtrade.backtest.etf_class_transfer import ARMS, decision, fit, predict
from qtrade.data.research_etf_minutes import FIELDS
from qtrade.data.research_etf_prefix import read_sessions_prefix
from qtrade.strategies.etf_peer_momentum import PEERS
from qtrade.strategies.etf_residual_learning import RIDGE, design
from scripts import run_etf_class_transfer as runner


@pytest.mark.parametrize("separators", [None, (",", ":")])
def test_decoder_stops_before_next_session(tmp_path, separators) -> None:
    header = {
        "schema": "baostock_etf_5min_bars_v1",
        "provider": "BaoStock",
        "symbol": "x",
        "frequency": "5min",
        "adjustflag": "3",
        "market_timezone": "Asia/Shanghai",
        "fields": FIELDS,
        "rows": [[str(i)] * 10 for i in range(48 * 5)],
    }
    # The suffix cannot be JSON decoded. The allowed dates must still be readable.
    raw = json.dumps(header, separators=separators)[:-2] + ",INVALID]}"
    path = tmp_path / "prefix.gz"
    blob = gzip.compress(raw.encode())
    path.write_bytes(blob)
    entry = {"symbol": "x", "bytes": len(blob), "sha256": sha256(blob).hexdigest(), "bars": 288}
    assert read_sessions_prefix(path, entry, 5) == header["rows"]
    with pytest.raises(ValueError):
        read_sessions_prefix(path, entry, 6)
    with pytest.raises(ValueError, match="hash"):
        read_sessions_prefix(path, dict(entry, sha256="wrong"), 1)


def test_frozen_ridge_uses_training_only_and_matches_augmented_least_squares() -> None:
    rng = np.random.default_rng(21)
    train, y = rng.normal(size=(300, 5)), rng.normal(size=300)
    now = rng.normal(size=(2, 5, 35, 5))
    model = fit(train, y)
    predictions = predict(train, model, now)
    np.testing.assert_array_equal(predictions["fixed_s"], now[..., 0])
    x, z = design(train, now.reshape(-1, 5))
    for key, n in ARMS.items():
        augmented = np.vstack((x[:, :n], np.eye(n) * np.sqrt(RIDGE * len(x))))
        beta = np.linalg.lstsq(augmented, np.r_[y - y.mean(), np.zeros(n)], rcond=None)[0]
        np.testing.assert_allclose(predictions[key].ravel(), y.mean() + z[:, :n] @ beta)
    now[1] += 10000
    now[0, 1:] -= 1000
    other = predict(train, model, now)
    for key, value in predictions.items():
        np.testing.assert_allclose(value[0, 0], other[key][0, 0])


def _study() -> dict:
    def arm() -> dict:
        return {
            "ic": {"value": 0.1, "ci95": [0.01, 0.2]},
            "top_bp": {"value": 5.1},
            "excess_bp": {"value": 1},
            "spread_bp": {"value": 2},
        }

    return {
        "coverage": {g: {"valid": 90, "total": 100} for g in (*CLASSES, *PEERS)},
        "results": {
            k: {
                "fixed_s": arm(),
                "m1_ridge": arm(),
                "m1_minus_s_ic": {"value": -0.05, "ci95": [-0.1, -0.01]},
            }
            for k in (*PEERS, "neutral", "equal_theme")
        },
    }


def test_both_themes_and_coverage_required() -> None:
    s = _study()
    assert decision(s, "review", 5)["s_rank"]
    s["results"]["tech"]["fixed_s"]["ic"]["value"] = 0
    gates = decision(s, "validation", 5)
    assert not gates["s_rank"] and gates["m1_rank"]
    s["coverage"]["commodity"]["valid"] = 89
    assert not decision(s, "validation", 5)["m1_rank"]


def test_validation_review_and_cost_are_distinct() -> None:
    s = _study()
    themes = s["results"]["equal_theme"]
    themes["fixed_s"]["ic"]["ci95"] = None
    themes["fixed_s"]["top_bp"]["value"] = 5
    themes["m1_minus_s_ic"]["ci95"][1] = 0
    validation = decision(s, "validation", 5)
    assert validation["s_rank"] and validation["s_beats_m1"] and not validation["cost_room"]
    review = decision(s, "review", 5)
    assert not review["s_rank"] and not review["s_beats_m1"]


@pytest.mark.parametrize("passed", [True, False])
def test_second_stage_is_conditional_on_s_only(tmp_path, monkeypatch, passed) -> None:
    calls = []

    def stage(out, entries, days, frozen, cost, window):
        calls.append(window.name)
        return {"decision": {"s_rank": passed, "m1_rank": not passed, "cost_room": False}}

    monkeypatch.setattr(runner, "run_stage", stage)
    runner.sequential(tmp_path, [], (), (), 5)
    assert calls == (["validation", "review"] if passed else ["validation"])
    assert (tmp_path / "review.json").is_file() == passed
