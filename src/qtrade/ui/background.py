"""Bounded, latest-request-only background loading for market views."""
from __future__ import annotations

from collections.abc import Callable
from threading import Event

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot

# Serialize market IO across charts to avoid overlapping cache writes and keep
# network/CPU use bounded on laptops. Widget destruction cannot destroy a thread.
_market_pool = QThreadPool()
_market_pool.setMaxThreadCount(1)


class _Signals(QObject):
    completed = Signal(object, object, object)


class _Task(QRunnable):
    def __init__(self, revision: int, function: Callable[[], object]) -> None:
        super().__init__()
        self.revision = revision
        self.function = function
        self.signals = _Signals()
        self.cancelled = Event()

    def run(self) -> None:
        if self.cancelled.is_set():
            self.signals.completed.emit(self.revision, None, None)
            return
        try:
            result = self.function()
        except Exception as exc:
            self.signals.completed.emit(self.revision, None, f"{type(exc).__name__}: {exc}")
        else:
            self.signals.completed.emit(self.revision, result, None)


class LatestTask(QObject):
    """Run one request at a time, coalescing queued work and discarding old results."""

    succeeded = Signal(object, object)
    failed = Signal(object, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._revision = 0
        self._active: _Task | None = None
        self._context: object = None
        self._pending: tuple[int, object, Callable[[], object]] | None = None

    @property
    def busy(self) -> bool:
        return self._active is not None

    def submit(self, context: object, function: Callable[[], object]) -> None:
        self._revision += 1
        self._pending = (self._revision, context, function)
        if not self.busy:
            self._start_pending()

    def cancel(self) -> None:
        """Discard pending work/results; an in-flight HTTP call finishes normally."""
        self._revision += 1
        self._pending = None
        if self._active is not None:
            self._active.cancelled.set()

    def _start_pending(self) -> None:
        if self._pending is None:
            return
        revision, self._context, function = self._pending
        self._pending = None
        task = _Task(revision, function)
        task.signals.completed.connect(self._completed, Qt.QueuedConnection)
        self._active = task
        _market_pool.start(task)

    @Slot(object, object, object)
    def _completed(self, revision: int, result: object, error: str | None) -> None:
        context = self._context
        self._active = None
        if revision == self._revision:
            if error is None:
                self.succeeded.emit(context, result)
            else:
                self.failed.emit(context, error)
        if not self.busy:
            self._start_pending()
