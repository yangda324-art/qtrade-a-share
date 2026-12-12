from __future__ import annotations

from pathlib import Path

import pytest

from .test_etf_bos_volume import intent


def test_lower_breakout_does_not_require_the_first_step_to_be_decreasing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_etf_bos_breakout_lower_volume import _select_lower_breakout

    prior_increase = intent(volumes=(100_000, 300_000, 200_000))
    prior_tie = intent(volumes=(300_000, 300_000, 200_000))
    decreasing = intent(volumes=(300_000, 200_000, 100_000))
    breakout_tie = intent(volumes=(300_000, 200_000, 200_000))
    breakout_increase = intent(volumes=(300_000, 100_000, 200_000))
    assert _select_lower_breakout(
        (prior_increase, prior_tie, decreasing, breakout_tie, breakout_increase)
    ) == (prior_increase, prior_tie, decreasing)
