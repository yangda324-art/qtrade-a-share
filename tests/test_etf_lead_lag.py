from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D

import numpy as np
import pytest

from qtrade.backtest.etf_lead_lag import DIRECTIONS, INITIAL, evaluate, examples, forecast, predict
from qtrade.data.research_etf_flow import FlowBar
from qtrade.data.research_etf_minutes import BAR_ENDS, SHANGHAI
from qtrade.strategies.etf_lead_lag import SLOTS, activity_groups, source_direction
from scripts import run_etf_lead_lag as runner


def session(i: int, amount: int = 100) -> tuple[FlowBar, ...]:
    day = date(2026, 3, 2) + timedelta(days=i)
    return tuple(
        FlowBar(datetime.combine(day, t, SHANGHAI), D(10), D(11), D(9), D(10), 10, D(amount))
        for t in BAR_ENDS
    )


def test_activity_cutoffs_and_lag(monkeypatch) -> None:
    history = {s: [D(i + 1)] * 20 for i, s in enumerate("abcde")}
    assert activity_groups(history) == (("e", "d"), ("b", "a"))
    for s in ("b", "d"):
        with pytest.raises(ValueError, match="cutoff"):
            activity_groups({**history, s: history["c"]})
    with pytest.raises(ValueError, match="prior"):
        activity_groups({**history, "c": [D(1)] * 19})

    def sessions(s, days):
        return [session(i, 10000 if i == 20 and s == "a" else ord(s)) for i in range(len(days))]

    monkeypatch.setattr(runner, "_sessions", sessions)
    roles, _ = runner.theme_panel({s: s for s in history}, tuple(history), ("",) * 22)
    assert roles[0]["active"] == ("e", "d")
    assert roles[1]["active"] == ("a", "e")


def test_sign_weights_and_nonshared_target() -> None:
    bars = session(0)
    a = replace(bars[0], open=D(5), close=D("5.5"))
    b = replace(bars[0], close=D(9))
    assert source_direction(a, b) == 0
    assert source_direction(a, replace(b, close=D("9.1"))) == 1
    data = dict.fromkeys("abcd", bars)
    data["a"] = (a, *bars[1:])
    data["c"] = (bars[0], replace(bars[1], open=D(11), close=D("10.5")), *bars[2:])
    rows = examples(data, ("a", "b"), ("c", "d"))
    assert len(rows) == 86
    own, source, following, shared = rows[0]
    assert own == 0 and source == 1 and following < 0 < shared
    assert len(SLOTS) == 43 and 23 not in SLOTS and 24 in SLOTS and 45 not in SLOTS
    with pytest.raises(ValueError, match="disjoint"):
        examples(data, ("a", "b"), ("b", "c"))


def test_smoothing_and_flat_returns() -> None:
    counts = np.zeros((3, 3, 3), dtype=int)
    counts[1, 2] = (1, 2, 4)
    counts[1, 0] = (2, 1, 0)
    scores = predict(counts, np.array([[0, 1], [0, 0], [1, -1]]))
    np.testing.assert_allclose(scores, [[1 / 13, 3 / 10], [1 / 13, 0], [0, 0]])


def test_no_current_labels_and_no_retraining() -> None:
    panel = np.tile([[1, 1, 1, 1], [1, 1, -1, -1]], (INITIAL + 2, 1, 1))
    original, frozen = forecast(panel)
    panel[INITIAL, 1, 2] = 1
    changed, counts = forecast(panel)
    np.testing.assert_array_equal(original[0, :, 4:], changed[0, :, 4:])
    assert changed[1, 0, 5] > original[1, 0, 5]
    test, end = forecast(panel[-2:], frozen)
    assert (test[:, :, 4:] == 0).all()
    np.testing.assert_array_equal(end, frozen)
    assert not np.array_equal(counts, frozen)


def test_increment_and_mirror_must_both_pass() -> None:
    examples = np.tile([[0, 1, 1, 1], [0, -1, -1, -1]], (INITIAL + 20, 1, 1))
    forward, _ = forecast(examples)
    examples[1::2, :, 2] *= -1
    mirror, _ = forecast(examples)
    pair = dict(zip(DIRECTIONS, (forward, mirror), strict=True))
    panels = dict.fromkeys(("health", "tech"), pair)
    report = evaluate(panels, "train")
    assert report["passed"] and report["pooled"]["forward"]["next"]["balanced"]["value"] == 1
    pair[DIRECTIONS[1]] = forward
    result = evaluate(panels, "train")
    assert not result["passed"] and not result["gates"]["asymmetry"]
    assert result["pooled"]["difference"]["ci95"] == [0, 0]


@pytest.mark.parametrize("fail_at", ["train", "validation", "review"])
def test_stage_stop(tmp_path, monkeypatch, fail_at: str) -> None:
    seen = []

    def stub(out, entries, calendar, window, frozen):
        assert (frozen is None) == (window.name == "train")
        seen.append(window.name)
        return {"passed": window.name != fail_at}, {}

    monkeypatch.setattr(runner, "run_stage", stub)
    runner.sequential(tmp_path, {}, ())
    assert seen[-1] == fail_at
