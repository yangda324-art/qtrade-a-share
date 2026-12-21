from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qtrade.backtest.etf_persistence import forecast, fraction, score
from scripts import run_etf_persistence as runner


def test_frozen_risk_excludes_volume_and_target() -> None:
    fit = {"slopes": [0.2, 0.3, 0.5], "intercepts": [-5, 0.1]}
    x = np.array([[[0.0, 1.0, 2.0], [1, 2, 3]]])
    assert forecast(fit, x)[0] == pytest.approx([0.0, 2.4])
    with pytest.raises(ValueError):
        forecast(fit, np.pad(x, ((0, 0), (0, 0), (0, 1))))
    with pytest.raises(ValueError):
        forecast(fit, x[:, :1])


def test_fraction_never_borrows() -> None:
    assert fraction(np.log([2, 3, 4]), np.log([4, 3, 2])) == pytest.approx([0.5, 1, 1])
    with pytest.raises(ValueError):
        fraction(np.array([1]), np.array([np.nan]))


def test_stricter_review_and_degenerate_history() -> None:
    days = tuple(str(i) for i in range(10, 58))
    y = np.zeros((48, 2))
    h = np.full_like(y, 2.0)
    b = np.ones_like(y)
    b[:24] = 2.5
    assert score(y, h, b, days, "validation")["passed"]
    assert not score(y, h, b, days, "review")["passed"]
    assert not score(y, y, y, days, "validation")["passed"]
    assert score(y, h, b / 2, days, "review")["passed"]
    with pytest.raises(ValueError):
        score(y, h, b, days[::-1], "validation")


def test_failed_validation_cannot_open_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(out, entries, days, model, window):
        assert window.name == "validation"
        return {"passed": False, "gain": None}

    monkeypatch.setattr(runner, "evaluate", fake)
    assert list(runner.validate(tmp_path, [], (), {})) == ["validation"]
    source = tmp_path / "fit.json"
    source.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        runner.checked(source, "wrong")
