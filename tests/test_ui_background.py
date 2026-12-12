import os
from datetime import date, timedelta
from threading import Event, get_ident
from time import monotonic
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from qtrade.ui.background import LatestTask
from qtrade.ui.main import _scrollable_page
from qtrade.ui.windows.kline import KlineWidget
from qtrade.ui.windows.market_watch import MarketWatchWidget, _chart_start_date


def _wait_for(predicate):
    deadline = monotonic() + 3
    while not predicate() and monotonic() < deadline:
        QTest.qWait(5)
    assert predicate()


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_latest_task_discards_old_results_and_coalesces_pending(app):
    task = LatestTask()
    release = Event()
    entered = Event()
    received = []
    invoked = []
    main_thread = get_ident()
    task.succeeded.connect(lambda key, value: received.append((key, value, get_ident())))

    def slow():
        invoked.append(get_ident())
        entered.set()
        assert release.wait(3)
        return "old"

    try:
        task.submit("first", slow)
        _wait_for(entered.is_set)
        task.submit("middle", lambda: pytest.fail("Superseded work must not run"))
        task.submit("last", lambda: "new")
    finally:
        release.set()
    _wait_for(lambda: not task.busy)
    assert received == [("last", "new", main_thread)]
    assert invoked[0] != main_thread


def test_quote_fetch_does_not_block_ui_or_duplicate_requests(app):
    widget = MarketWatchWidget()
    release = Event()
    entered = Event()
    calls = []
    heartbeats = []
    widget.kline_chart.load_symbol = lambda *args, **kwargs: None

    def slow(symbols):
        calls.append(symbols)
        entered.set()
        assert release.wait(3)
        return {}

    widget._loader = SimpleNamespace(get_quotes=slow)
    try:
        widget.refresh()
        _wait_for(entered.is_set)
        for _ in range(5):
            widget.refresh()
        QTimer.singleShot(0, lambda: heartbeats.append(True))
        _wait_for(lambda: bool(heartbeats))
        assert widget._refreshing
        assert len(calls) == 1
    finally:
        release.set()
        _wait_for(lambda: not widget._quote_task.busy)
        widget.close()
    assert "不可实时成交 3" in widget.lbl_status.text()


def test_kline_loading_is_async_and_reports_non_data_errors(app, monkeypatch):
    from qtrade.ui.windows import kline

    widget = KlineWidget()
    entered = Event()
    release = Event()
    received = []

    def slow(request, windows):
        entered.set()
        assert release.wait(3)
        raise RuntimeError("offline test error")

    monkeypatch.setattr(kline, "_load_with_markers", slow)
    try:
        widget.load()
        _wait_for(entered.is_set)
        QTimer.singleShot(0, lambda: received.append(True))
        _wait_for(lambda: bool(received))
        assert "正在加载" in widget.lbl_status.text()
    finally:
        release.set()
        _wait_for(lambda: not widget._load_task.busy)
        widget.close()
    assert "offline test error" in widget.lbl_status.text()


def test_market_dates_and_compact_layout(app, monkeypatch):
    market_day = date(2026, 9, 28)
    monkeypatch.setattr("qtrade.ui.windows.market_watch.market_today", lambda: market_day)
    monkeypatch.setattr("qtrade.ui.windows.kline.market_today", lambda: market_day)
    widget = MarketWatchWidget()
    assert widget.kline_chart.de_end.date().toPython() == market_day
    assert _chart_start_date("5min") == market_day - timedelta(days=7)
    assert widget.minimumSizeHint().width() < 1050
    widget.close()


def test_hidden_market_watch_ignores_late_result_and_stops_timer(app):
    widget = MarketWatchWidget()
    release = Event()
    entered = Event()

    def slow(_symbols):
        entered.set()
        assert release.wait(3)
        return {}

    widget._loader = SimpleNamespace(get_quotes=slow)
    try:
        widget.show()
        _wait_for(entered.is_set)
        widget.hide()
        assert not widget._timer.isActive()
    finally:
        release.set()
        _wait_for(lambda: not widget._quote_task.busy)
        widget.close()
    assert widget.tbl.rowCount() == 0
    assert not widget.kline_chart._load_task.busy


def test_large_page_stays_scrollable_in_laptop_window(app):
    content = QWidget()
    content.setMinimumSize(1500, 1100)
    page = _scrollable_page(content)
    page.resize(1000, 700)
    page.show()
    QTest.qWait(20)
    assert page.width() == 1000
    assert page.height() == 700
    assert page.horizontalScrollBar().maximum() > 0
    assert page.verticalScrollBar().maximum() > 0
    page.close()


def test_cancelled_task_waiting_in_shared_pool_does_not_fetch(app):
    first = LatestTask()
    second = LatestTask()
    entered = Event()
    release = Event()
    calls = []

    def slow():
        entered.set()
        assert release.wait(3)

    try:
        first.submit(None, slow)
        _wait_for(entered.is_set)
        second.submit(None, lambda: calls.append("unexpected IO"))
        second.cancel()
    finally:
        release.set()
        _wait_for(lambda: not first.busy and not second.busy)
    assert calls == []
