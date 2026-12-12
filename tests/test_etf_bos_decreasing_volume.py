from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from .test_etf_bos_volume import intent


def test_decreasing_arm_keeps_only_strict_step_downs_without_changing_intent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_etf_bos_decreasing_volume import _select_decreasing

    increasing = intent(volumes=(100_000, 200_000, 300_000))
    decreasing = replace(increasing, volumes=(300_000, 200_000, 100_000))
    flat_first = replace(increasing, volumes=(300_000, 300_000, 100_000))
    flat_last = replace(increasing, volumes=(300_000, 100_000, 100_000))
    mixed = replace(increasing, volumes=(300_000, 100_000, 200_000))
    (selected,) = _select_decreasing((increasing, decreasing, flat_first, flat_last, mixed))
    assert selected is decreasing
    assert not selected.increasing and increasing.increasing
