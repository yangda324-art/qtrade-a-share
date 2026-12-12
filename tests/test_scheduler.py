"""SchedulerService 调度参数测试。"""
from __future__ import annotations

import signal
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from qtrade.runtime.scheduler import SchedulerService


class _DummyRunner:
    def pre_market(self):
        return None

    def post_market(self):
        return None

    def tick(self):
        return None


def test_scheduler_prefers_seconds_interval_label():
    scheduler = SchedulerService(runner=_DummyRunner(), interval_minutes=5, interval_seconds=10)

    scheduler._tick_trigger()

    assert scheduler._tick_label() == "*/10s"


def test_scheduler_rejects_invalid_seconds_interval():
    scheduler = SchedulerService(runner=_DummyRunner(), interval_seconds=60)

    with pytest.raises(ValueError, match="interval_seconds"):
        scheduler._tick_trigger()


def test_scheduler_sigterm_handler_requests_clean_shutdown():
    previous = SchedulerService._install_sigterm_handler()
    try:
        handler = signal.getsignal(signal.SIGTERM)
        with pytest.raises(SystemExit) as exc_info:
            handler(signal.SIGTERM, None)
        assert exc_info.value.code == 0
    finally:
        SchedulerService._restore_sigterm_handler(previous)


@pytest.mark.parametrize(
    ("utc_time", "expected"),
    [
        (datetime(2026, 9, 28, 1, 35), 1),
        (datetime(2026, 9, 28, 4, 0), 0),
        (datetime(2026, 9, 28, 5, 5), 1),
        (datetime(2026, 10, 5, 1, 35), 0),
    ],
)
def test_tick_gate_uses_market_clock_not_host_clock(monkeypatch, utc_time, expected):
    monkeypatch.setattr("qtrade.runtime.scheduler.utcnow", lambda: utc_time)
    runner = Mock()
    runner.tick.return_value = SimpleNamespace(
        quotes_count=1, signals_generated=0, strategy_skipped=0,
        orders_placed=0, risk_rejected=0, errors=[],
    )
    SchedulerService(runner=runner)._wrap_tick()
    assert runner.tick.call_count == expected
