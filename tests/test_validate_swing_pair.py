import pytest

from scripts import validate_swing_pair as study


def test_matched_plan_is_causal_and_honors_eligibility() -> None:
    eligible = [str(i) for i in range(80)]
    pool = {"a": eligible, "b": eligible, "c": []}
    strategy = {"a": eligible[:10], "b": eligible[3:13], "c": []}
    controls, n = study.matched_plan(pool, strategy, 0)
    assert n == 0 and len(set(controls["a"]) & set(controls["b"])) == 7
    assert len(set(controls["b"])) == 10 and controls["c"] == []
    assert study.matched_plan(pool, strategy, 0) == (controls, 0)
    reduced = [s for s in eligible if s not in controls["a"]][:35]
    updated, n = study.matched_plan(
        {"a": eligible, "b": reduced, "c": []}, {"a": eligible[:10], "b": reduced[:10], "c": []}, 0
    )
    assert updated["a"] == controls["a"] and set(updated["b"]) <= set(reduced)
    assert n == len(set(strategy["a"]) & set(reduced[:10]))


def test_incomplete_controls_are_not_filtered_out() -> None:
    a = {"exposure": 0.5, "turnover": 5, "return": 0.09}
    controls = [dict(a, exposure=0.25, **{"return": 0.05})] * 20
    b = study.compare(a, controls)
    assert b["wins"] == 20 and b["median_scaled_gap"] == pytest.approx(-0.005)
    assert not study.compare(a, controls[:-1] + [{"invalid": "unsettled"}])["valid"]


def test_standards_exclude_unit_but_preserve_risk_and_precision() -> None:
    a = {
        "return": 0.11,
        "net": 1,
        "sharpe": 1,
        "drawdown": 0.10,
        "net_bp": 5,
        "cycles": 15,
        "buy_days": 10,
        "daily_net": {"ci95": [1, 2]},
    }
    item = {
        "account": a,
        "matched": {"valid": True, "median_return": 0.03},
        "prediction": {k: {"mean": 0.002, "ci95": [-0.01, 0.02]} for k in ("ic", "top", "lift")},
    }
    data = {
        "arms": {"low_max": item, "baseline": {"account": {"return": 0.10, "net_bp": 300}}},
        "intervals": 24,
        "eligible_min": 31,
    }
    assert all(study.check("validation", data, "low_max").values())
    assert not study.check("review", data, "low_max")["lift_precision"]
    a["drawdown"] = 0.1001
    assert not study.check("validation", data, "low_max")["drawdown"]
    item["matched"]["median_return"] = 0.11
    assert not study.check("validation", data, "low_max")["controls"]


@pytest.mark.parametrize("passed", [[], ["illiquidity"], ["low_max"], list(study.PAIR)])
def test_stage_isolation(monkeypatch, tmp_path, passed) -> None:
    calls = []

    def evaluate(out, protocol, name, candidates):
        calls.append((name, candidates))
        return {"selected": passed if name == "validation" else []}

    monkeypatch.setattr(study, "evaluate", evaluate)
    assert not study.followup(tmp_path, {})["qualified"]
    assert calls == [("validation", list(study.PAIR))] + ([("review", passed)] if passed else [])
    assert (tmp_path / "review.json").exists() == bool(passed)
