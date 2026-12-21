from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import study_baseline_fees as fees


def test_budget_is_ordered_and_nonrepeatable(tmp_path: Path):
    assert fees.CASES == (
        ("2022", "base"),
        ("2022", "simple"),
        ("2023", "base"),
        ("2023", "simple"),
    )
    with pytest.raises(ValueError):
        fees.start_case(tmp_path, "2023", "base")
    for case in fees.CASES:
        fees.start_case(tmp_path, *case)
        with pytest.raises(ValueError):
            fees.start_case(tmp_path, *case)
    assert {p.name for p in tmp_path.glob("*.started.json")} == {
        f"{year}_{model}.started.json" for year, model in fees.CASES
    }


def test_truncated_or_extended_archive_stops_before_scoring():
    for end in ("2023-12-28", "2024-01-02"):
        with pytest.raises(ValueError, match="Development only"):
            fees.freeze(([end], {}, {}, {}, {}, {}, set()), {"base": {}, "simple": {}})


def test_signal_check_rejects_swapped_models_and_dates(monkeypatch):
    day = "2022-01-04"
    frame = pd.DataFrame({"base": [2, 1, 3], "simple": [2, 3, 1]}, index=["a", "b", "c"])
    paired = pd.DataFrame({"full_ic": [1.0], "without_ic": [-1.0]}, index=[day])
    monkeypatch.setattr(fees, "_labels", lambda *args: (frame.base, {}, 0))
    source = ([day], {}, {}, {}, {}, {}, set())
    fees.confirm({day: frame}, paired, source)
    with pytest.raises(ValueError, match="score mismatch"):
        fees.confirm(
            {day: frame.rename(columns={"simple": "base", "base": "simple"})}, paired, source
        )
    with pytest.raises(ValueError, match="signal dates"):
        fees.confirm({}, paired, source)


def test_daily_reconciliation_includes_idle_days_and_initial_loss():
    daily = [-0.1, 0.2, 0.0]
    path = [
        dict(strategy=r, overnight_weight=w) for r, w in zip(daily, [0.0, 0.6, 0.0], strict=True)
    ]
    account = {
        "return": 0.08,
        "drawdown": 0.1,
        "exposure": 0.2,
        "sharpe": np.sqrt(252) * np.mean(daily) / np.std(daily, ddof=1),
    }
    fees.reconcile(account, path)
    for key in account:
        with pytest.raises(ValueError, match=key):
            fees.reconcile(account | {key: account[key] + 0.001}, path)
