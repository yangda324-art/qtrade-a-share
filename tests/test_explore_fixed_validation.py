"""Synthetic ledgers only; no access to market archives."""

from pathlib import Path

import numpy as np
import pytest

from scripts import explore_fixed_validation as follow


def test_drawdown_tracks_peak_including_starting_cash() -> None:
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    marks = [
        {"date": d, "net_assets": follow.START * v}
        for d, v in zip(days, [0.95, 1.20, 1.08, 1.25], strict=True)
    ]
    result = follow.curves(marks, days)
    np.testing.assert_allclose(result.cumulative, [-0.05, 0.20, 0.08, 0.25])
    np.testing.assert_allclose(result.drawdown, [-0.05, 0.0, -0.10, 0.0])
    assert result.drawdown.idxmin() == days[2]
    with pytest.raises(ValueError, match="dates"):
        follow.curves(marks[::-1], days)
    with pytest.raises(ValueError, match="NAV"):
        follow.curves([dict(date=days[0], net_assets=np.nan)], days[:1])


def test_never_replace_original_or_repeat(tmp_path: Path) -> None:
    assert follow.EXTRA == ("ridge", "elastic")
    assert set(follow.ORIGINAL).isdisjoint(follow.EXTRA)
    record = tmp_path / "ridge_start.json"
    digest = follow.save(record, {"original_passed": False})
    with pytest.raises(FileExistsError):
        follow.save(record, {"original_passed": True})
    assert follow.f.raw.fingerprint(record) == digest
