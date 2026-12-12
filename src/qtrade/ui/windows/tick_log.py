"""运行日志页：展示 LiveRunner 每次 tick 的摘要和每标的状态。"""
from __future__ import annotations

import json

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from qtrade.ui.data_access import recent_tick_logs, tick_log_runs

REFRESH_MS = 3000

_ERROR_COLOR = "#d04949"
_OK_COLOR = "#3aa055"
_WARN_COLOR = "#caa14a"

_MODE_LABELS = {
    "observe": "观察",
    "paper": "模拟",
    "live": "实盘",
}


class TickLogWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._logs: list[dict] = []
        self._updating_run_filter = False
        self._build()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(REFRESH_MS)
        self.refresh()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        topbar = QHBoxLayout()
        topbar.addWidget(QLabel("<h3>运行日志</h3>"))
        topbar.addStretch()
        topbar.addWidget(QLabel("Run"))
        self.cbo_run = QComboBox()
        self.cbo_run.setMinimumWidth(260)
        self.cbo_run.setMaximumWidth(420)
        self.cbo_run.currentIndexChanged.connect(self._on_run_filter_changed)
        topbar.addWidget(self.cbo_run)
        root.addLayout(topbar)

        splitter = QSplitter(Qt.Vertical)

        cols = [
            "时间", "Run", "模式", "策略", "标的", "行情", "Fallback", "跳过",
            "信号", "订单", "风控", "风险事件", "错误", "原因",
        ]
        self.tbl = QTableWidget(0, len(cols))
        self.tbl.setHorizontalHeaderLabels(cols)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(11, QHeaderView.Interactive)
        self.tbl.setColumnWidth(11, 260)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl.itemSelectionChanged.connect(self._show_detail)
        splitter.addWidget(self.tbl)

        self.txt = QTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setPlaceholderText("选中上方 tick 查看每个标的的详细状态")
        splitter.addWidget(self.txt)

        splitter.setSizes([420, 260])
        root.addWidget(splitter, stretch=1)

        self.lbl_status = QLabel("等待 tick 日志…")
        self.lbl_status.setProperty("secondary", "true")
        root.addWidget(self.lbl_status)

    def refresh(self) -> None:
        run_id = self._selected_run_id()
        self._logs = recent_tick_logs(run_id=run_id, limit=100)
        self.tbl.setRowCount(len(self._logs))

        for row, log in enumerate(self._logs):
            symbols = ",".join(log["symbols"][:3])
            if len(log["symbols"]) > 3:
                symbols += f" +{len(log['symbols']) - 3}"
            errors = len(log["errors"])
            risk_events = log.get("risk_events") or []
            event_text = " / ".join(event["summary"] for event in risk_events[:2]) or "-"
            values = [
                log["ts"].strftime("%m-%d %H:%M:%S") if log["ts"] else "-",
                str(log["run_id"] or "-"),
                _MODE_LABELS.get(log.get("mode"), log.get("mode") or "-"),
                log["strategy_id"],
                symbols,
                f"{log['tradeable_quotes']}/{log['quotes_count']}",
                str(log["fallback_quotes"]),
                str(log["strategy_skipped"]),
                str(log["signals_generated"]),
                str(log["orders_placed"]),
                str(log["risk_rejected"]),
                event_text,
                str(log.get("system_error_count", errors)),
                log.get("latest_reason") or "-",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 11 and risk_events:
                    item.setToolTip("\n".join(event["summary"] for event in risk_events))
                if col in {1, 5, 6, 7, 8, 9, 10, 12}:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if col == 5:
                    item.setForeground(QColor(_OK_COLOR if log["tradeable_quotes"] else _WARN_COLOR))
                elif col in {6, 7} and int(value) > 0:
                    item.setForeground(QColor(_WARN_COLOR))
                elif col in {10, 12} and int(value) > 0:
                    item.setForeground(QColor(_ERROR_COLOR))
                elif col == 11 and risk_events:
                    severity = risk_events[0].get("severity")
                    item.setForeground(QColor(
                        _ERROR_COLOR if severity == "error"
                        else _WARN_COLOR if severity == "warning"
                        else _OK_COLOR
                    ))
                elif col == 13 and value != "-":
                    item.setForeground(QColor(_ERROR_COLOR if log["risk_rejected"] or errors else _WARN_COLOR))
                self.tbl.setItem(row, col, item)

        run_note = f" · run #{run_id}" if run_id is not None else " · 全部 run"
        self.lbl_status.setText(f"最近 {len(self._logs)} 条 tick{run_note}")

    def _selected_run_id(self) -> int | None:
        current_id = self.cbo_run.currentData()
        runs = tick_log_runs(limit=50)
        available_ids = {run["run_id"] for run in runs}
        target_id = current_id if current_id in available_ids else None

        self._updating_run_filter = True
        self.cbo_run.blockSignals(True)
        self.cbo_run.clear()
        self.cbo_run.addItem("全部运行", None)
        for run in runs:
            kind = (
                "手动"
                if run.get("kind") == "manual"
                else _MODE_LABELS.get(run.get("mode"), "自动")
            )
            state = (
                "账户"
                if run.get("kind") == "manual" and run.get("ended_at") is None
                else "未结束" if run.get("ended_at") is None
                else "已结束"
            )
            self.cbo_run.addItem(
                f"#{run['run_id']} {run['strategy_id']} · {kind} · {state}",
                run["run_id"],
            )
        target_index = self.cbo_run.findData(target_id)
        self.cbo_run.setCurrentIndex(max(0, target_index))
        self.cbo_run.blockSignals(False)
        self._updating_run_filter = False
        return target_id

    def _on_run_filter_changed(self, _index: int) -> None:
        if not self._updating_run_filter:
            self.refresh()

    def _show_detail(self) -> None:
        rows = self.tbl.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if idx >= len(self._logs):
            return
        log = self._logs[idx]
        chunks = [
            f"# Tick #{log['id']}  Run {log['run_id']}  {log['strategy_id']}\n",
            f"时间：{log['ts']}\n",
            f"模式：{_MODE_LABELS.get(log.get('mode'), log.get('mode') or '-')}\n",
            f"行情：{log['tradeable_quotes']}/{log['quotes_count']} 可交易，fallback {log['fallback_quotes']}\n",
            f"策略：signals={log['signals_generated']} skipped={log['strategy_skipped']} "
            f"orders={log['orders_placed']} risk_rejected={log['risk_rejected']}\n",
        ]
        if log["errors"]:
            chunks.append("\n## Errors\n")
            chunks.append(json.dumps(log["errors"], ensure_ascii=False, indent=2))
            chunks.append("\n")
        if log.get("risk_events"):
            chunks.append("\n## Risk Events\n")
            chunks.append(json.dumps(log["risk_events"], ensure_ascii=False, indent=2, default=str))
            chunks.append("\n")
        chunks.append("\n## Per Symbol\n")
        chunks.append(json.dumps(log["per_symbol"], ensure_ascii=False, indent=2))
        self.txt.setPlainText("".join(chunks))
