from __future__ import annotations

import json

import pytest

from qtrade.core.exceptions import RunAlreadyActiveError
from qtrade.runtime.run_lock import RunProcessLock


def test_run_process_lock_is_exclusive_and_reusable(tmp_path):
    first = RunProcessLock(strategy_id="ma_cross_v1", mode="paper", lock_dir=tmp_path)
    second = RunProcessLock(strategy_id="ma_cross_v1", mode="paper", lock_dir=tmp_path)

    first.acquire()
    metadata = json.loads(first.path.read_text(encoding="utf-8"))
    assert metadata["strategy_id"] == "ma_cross_v1"
    assert metadata["mode"] == "paper"
    assert metadata["active"] is True
    assert first.inspect()["status"] == "ONLINE"

    with pytest.raises(RunAlreadyActiveError):
        second.acquire()

    first.release()
    assert first.inspect()["status"] == "RELEASED"
    second.acquire()
    second.release()


def test_run_process_locks_are_isolated_by_strategy(tmp_path):
    first = RunProcessLock(strategy_id="ma_cross_v1", mode="paper", lock_dir=tmp_path)
    second = RunProcessLock(strategy_id="macd_v1", mode="paper", lock_dir=tmp_path)

    with first, second:
        assert first.path != second.path


def test_run_process_lock_detects_stale_owner(tmp_path):
    lock = RunProcessLock(strategy_id="ma_cross_v1", mode="paper", lock_dir=tmp_path)
    lock.path.parent.mkdir(parents=True, exist_ok=True)
    lock.path.write_text(
        json.dumps(
            {
                "pid": 999_999_999,
                "strategy_id": "ma_cross_v1",
                "mode": "paper",
                "active": True,
                "heartbeat_at": "2026-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    status = lock.inspect()

    assert status["status"] == "OFFLINE"
    assert status["metadata"]["pid"] == 999_999_999
