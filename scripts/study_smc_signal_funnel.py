#!/usr/bin/env python3
"""Offline diagnostic of existing V2 filters and archived executions, without tuning."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/smc_signal_funnel_v1"
PARENT = ROOT / "research/smc_parameter_search_v1"
FILES = ["src/qtrade/strategies/research_smc_trace.py", "src/qtrade/backtest/smc_signal_funnel.py",
         "scripts/study_smc_signal_funnel.py", "tests/test_smc_signal_funnel.py",
         "research/smc_signal_funnel_v1/PROTOCOL.md"]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def module(name: str, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare_protocol() -> dict:
    from qtrade.backtest.smc_parameter_search import PERIODS
    from qtrade.data.research_smc_inputs import file_hash

    parent = module("funnel_parent", "scripts/run_smc_parameter_search.py")
    frozen = json.loads((PARENT / "protocol.json").read_bytes())
    if parent.prepare_protocol() != frozen:
        raise ValueError("Parent research protocol drifted")
    ph = file_hash(PARENT / "protocol.json")
    lock = parent.selection_lock(PARENT / "run_01", ph)
    if lock != json.loads((PARENT / "run_01/selection_lock.json").read_bytes()) or lock["nominee"] != "d5_b50":
        raise ValueError("Expected unchanged locked baseline")
    inputs = {}
    for stage in PERIODS:
        parent.verify_stage(PARENT / "run_01", stage, ph)
        path = PARENT / "run_01" / stage / "d5_b50.json"
        inputs[str(path.relative_to(ROOT))] = file_hash(path)
    return {"schema": "smc_signal_funnel_v1", "parent_protocol_sha256": ph, "periods": PERIODS,
            "original_result_sha256": inputs, "code_sha256": {p: file_hash(ROOT / p) for p in FILES},
            "budget": {"workers": 1, "numeric_threads": 1, "max_symbols": 100, "max_rows": 150000,
                       "cpu_seconds": 180, "file_mib": 32},
            "strategy_changes": False, "parameter_search": False, "account_backtests": 0,
            "network_calls": 0, "llm_calls": 0, "read_2025_prices": False}


LABELS = {
    "present": "已有日线", "post_delisting_missing": "退市后无行情", "unexplained_missing": "未解释缺行",
    "reset:missing_bar": "缺行重置", "reset:halt_or_unknown_trade_status": "停牌/交易状态重置",
    "reset:st_or_unknown_status": "ST/风险状态重置", "reset:ex_right_structure_reset": "除权除息日结构重置",
    "reset:unexplained_reference_change_reset": "其他参考价变动重置",
    "reset:invalid_price_or_activity": "价格/成交量额无效", "reset:blocked_or_unknown_activity": "成交活动未知",
    "pending_evaluation": "正在等待已有扫低形态确认", "screen_filtered": "未通过趋势/历史/流动性筛选",
    "no_sweep": "通过前置筛选但未形成扫低形态", "sweep_formed": "形成扫低形态",
    "minimum_history_warmup": "累计有效观察少于120日", "daily_trend_warmup": "连续日线窗口不足65日",
    "daily_trend_not_up": "价格/MA60上行条件不满足", "weekly_trend_warmup": "完整周线不足20周",
    "weekly_trend_not_up": "前一完整周收盘不高于MA20周", "activity_warmup": "此前20日成交额窗口不足",
    "insufficient_prior_activity": "此前20日平均成交额不足1亿元",
    "positive_atr": "ATR不为正", "low_below_prior20": "未跌破此前20日低点",
    "close_reclaims_prior20": "收盘未收回此前20日低点上方", "bullish_candle": "不是阳线",
    "sweep_depth_within_atr": "扫低幅度超过1ATR", "initial_dataset_start": "数据集起点（无2019预热）",
    "ex_right_structure_reset": "最近一次重置：除权除息", "halt_or_unknown_trade_status": "最近一次重置：停牌/状态",
    "st_or_unknown_status": "最近一次重置：ST/风险状态", "missing_bar": "最近一次重置：缺行",
    "unexplained_reference_change_reset": "最近一次重置：其他参考价变化",
    "opening_pending": "期初待确认形态", "created": "期内新形态", "cancelled_by_reset": "重置取消",
    "invalidated": "更低低点失效", "expired": "5日确认期限过期", "confirmation_filtered": "突破确认时仍被过滤",
    "confirmed": "通过确认的信号", "closing_pending": "期末仍待确认",
    "benchmark_not_above_ma": "沪深300不高于MA60", "benchmark_warmup": "大盘窗口预热",
    "benchmark_missing_or_invalid": "大盘数据缺失/无效", "invalid_stop_geometry": "止损几何无效",
}
for component, description in {
    "minimum_120_observations": "累计120日有效观察", "close_above_ma60": "收盘高于MA60",
    "ma60_rising": "MA60较5日前上升", "prior_week_above_ma20": "前周收盘高于MA20周",
    "prior_amount_100m": "此前20日平均成交额至少1亿元",
}.items():
    for state, word in (("pass", "满足"), ("fail", "不满足"), ("unknown", "窗口未就绪")):
        LABELS[component + ":" + state] = description + "：" + word


def report_text(funnel: dict, execution: dict, summary: dict) -> str:
    labels = ["train", "validation", "test", "all"]
    lines = ["# SMC V2 交易稀少原因审计", "", "## 口径", "",
             "固定原版5日确认、0.5 ATR缓冲。只重放信号并分析已有账务，不改变规则、不做新参数搜索。",
             "训练2020-2022、验证2023、流程测试2024；这些时期均已被研究，不是独立样本外证据。",
             "以下日数均为‘股票×交易日’，不是自然日。第一失败原因互斥；多原因命中会重叠，不能相加。", ""]

    def table(title, key):
        lines.extend([f"## {title}", "", "| 原因/去向 | 2020–2022 | 2023 | 2024 | 合计 |",
                      "|---|---:|---:|---:|---:|"])
        keys = sorted({k for p in labels for k in funnel[p][key]})
        for k in keys:
            lines.append("| " + LABELS.get(k, k) + " | " + " | ".join(str(funnel[p][key].get(k, 0)) for p in labels) + " |")
        lines.append("")

    table("1. 行情覆盖", "coverage")
    lines.extend(["退市后的缺行不是采集失败，不可用其他股票替换，也不能用补价格方式填造。", ""])
    table("2. 实际逐日流程（互斥）", "daily_destinations")
    table("3. 前置筛选第一失败原因（互斥、按原代码顺序）", "trend_first_failure")
    table("4. 前置筛选全部失败原因（可重叠）", "trend_multiple_failures")
    table("4a. 条件组件满足/失败/未就绪（同一非等待形态日评估多项）", "trend_components")
    table("5. 周线预热不足对应的最近重置（非等待形态日）", "weekly_warmup_latest_reset")
    table("6. 只被历史窗口不足挡住的日数", "warmup_only_latest_reset")
    lines.extend(["重置归因是最近一次重置，不等于解除该规则就能增加相同数量的交易。",
                  "当前代码会在除权除息、停牌、ST及缺行等情况清空日线和周线窗口；累计120日观察计数并不清零。",
                  "因此‘历史不足’既包括数据集起点，也包括已有价格被当前连续性规则重置后的重新预热。", ""])
    table("7. 扫低形态第一失败项（仅统计实际到达该层的日数）", "sweep_first_failure")
    table("8. 扫低形态全部失败项（可重叠）", "sweep_multiple_failures")
    table("9. 形态到确认的收支核对", "sweep_balance")
    lines.extend(["期初待确认 + 新形态 = 失效 + 过期 + 重置取消 + 确认被过滤 + 通过确认 + 期末待确认。",
                  "跨年形态按事件发生日统计，不能用某年新形态数直接除以该年确认数。", ""])
    table("10. 确认被过滤的第一原因", "confirmation_first_failure")
    table("11. 确认被过滤的所有原因（可重叠）", "confirmation_multiple_failures")
    lines.extend(["## 12. 信号到买入成交", "", "| 阶段 | 信号 | 买入成交 | 买入拒绝 | 边界未申报 | 完成交易 | 期末持仓数 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for p, e in execution.items():
        s = e["entry_status"]
        lines.append(f"| {p} | {e['signals']} | {s.get('filled', 0)} | {s.get('rejected', 0)} | {s.get('period_boundary', 0)} | "
                     f"{e['completed_trades']} | {e['open_positions']} |")
    for side in ("buy_rejections", "sell_failures"):
        lines.extend(["", "### " + ("买入拒单" if side == "buy_rejections" else "卖出失败（不计入买入拒单）"), ""])
        for p, e in execution.items():
            lines.append(f"- {p}: `{json.dumps(e[side], ensure_ascii=False)}`")
    lines.extend(["", "### 逐笔买入拒单明细", "", "| 阶段 | 股票 | 申报日 | 原因 | 含滑点开盘到止损距离 |",
                  "|---|---|---|---|---:|"])
    size_notes = []
    for p, e in execution.items():
        for r in e["entry_records"]:
            if r["status"] == "rejected":
                distance = f"{r['stop_fraction']:.3%}" if "stop_fraction" in r else "未知"
                lines.append(f"| {p} | {r['code']} | {r['entry_date']} | {r['reason']} | {distance} |")
                if "sizing" in r:
                    size_notes.append(f"合并数量拒单拆解 `{r['code']}`：`{json.dumps(r['sizing'], ensure_ascii=False)}`")
    lines.extend(["", *size_notes])
    lines.extend(["", "## 13. 解释边界与下一步", "",
                  "- 先看未解释缺行是否存在，再区分已有数据被规则过滤与样本总量不足。不能把停牌或退市当作漏采。",
                  "- 扩大股票池可能增加事件数量，但不会自动修复每次除权后重新预热，或过严的形态交集。",
                  "- 优先核对指标跨除权衔接的研究定义；当前未调整复权、窗口、阈值、止损或其他交易规则。",
                  "- 第一失败项受检查顺序影响，多项命中存在关联；本报告没有做移除过滤条件的收益回测。",
                  "- 买入次数、成交笔数、完成交易次数不同。尚未卖出的持仓不能算完成交易。",
                  "- 无完整PIT基本面/行业/新闻情绪过滤介入本次固定V2信号，不能将其视为缺失行情原因。", "",
                  "## 验证与资源", "",
                  f"{summary['symbols']}只股票、{summary['rows']}条原始日线；原版信号和已有三个分段的意图逐项一致。",
                  f"相关测试：{summary['tests']}。耗时{summary['measurement']['seconds']}秒，峰值RSS {summary['measurement']['peak_rss_mib']} MiB。",
                  "单进程/单数值线程；网络与策略AI调用为0；新账务回测为0；未修改旧文件。",
                  "详细条件组件、逐股统计、逐笔拒单和对账天数见 JSON。"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--protocol", type=Path, default=STUDY / "protocol.json")
    parser.add_argument("--output", type=Path, default=STUDY / "run_01")
    args = parser.parse_args()
    if (args.prepare and args.protocol.exists()) or (not args.prepare and args.output.exists()):
        parser.error("Use new output paths; no overwrite")
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = module("funnel_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = module("funnel_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    before, started = guard.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "stock_prices_decoded": 0}))
        return
    if protocol != json.loads(args.protocol.read_bytes()):
        raise ValueError("Diagnostic protocol drifted")
    with tempfile.TemporaryDirectory(prefix="qtrade-signal-funnel-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "tests/test_smc_signal_funnel.py",
                          "tests/test_research_smc_v2.py", "tests/test_smc_accounting.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError(f"Acceptance failed: {vars(gate)}")
        from qtrade.backtest.smc_parameter_search import PERIODS
        from qtrade.backtest.smc_signal_funnel import Funnel, aggregate, execution_funnel
        from qtrade.data.research_smc_search_inputs import load_prefix
        from qtrade.strategies.research_smc_trace import scan_symbol as trace
        from qtrade.strategies.research_smc_v2 import scan_symbol

        parent = json.loads((PARENT / "protocol.json").read_bytes())
        frames, events, delistings, days, benchmark = load_prefix(ROOT, parent, "test")
        records, scans, by_day = [], [], {}
        for code, frame in sorted(frames.items()):
            rows = frame.to_dict("records")
            for row in rows:
                by_day.setdefault(row["session_date"], {})[code] = row
            kw = {"ex_dates": {e["ex_date"] for e in events if e["code"] == code}, "end": "2024-12-31"}
            observer = Funnel()
            observed = trace(code, rows, days, benchmark, observe=observer.observe, **kw)
            if observed != scan_symbol(code, rows, days, benchmark, **kw):
                raise ValueError("Trace scanner differs from V2")
            records.append(observer.finish(observed, rows, days, delistings.get(code)))
            scans.extend(observed["signals"])
        funnel, execution = aggregate(records), {}
        for label, (start, end) in PERIODS.items():
            saved = json.loads((PARENT / "run_01" / label / "d5_b50.json").read_bytes())
            if [s for s in scans if start <= s["confirmed_on"] <= end] != saved["intents"]:
                raise ValueError("Signals differ from archived chronological baseline")
            execution[label] = execution_funnel(saved, days, by_day, {r["date"]: r for r in benchmark})
        changed = [p for p, h in before.items() if not (ROOT / p).is_file() or guard.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        summary = {"symbols": len(frames), "rows": sum(len(f) for f in frames.values()), "sessions": len(days),
                   "tests": vars(gate), "original_scans_match": True, "archived_intents_match": True,
                   "account_backtests": 0, "network_calls": 0, "llm_calls": 0, "parameter_search": False,
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1, "numeric_threads": 1,
                       "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                           (1024**2 if sys.platform == "darwin" else 1024), 3)}}
        args.output.mkdir(parents=True, exist_ok=False)
        for name, value in {"summary": summary, "funnel": funnel, "execution": execution, "stocks": records}.items():
            writer.write_new(args.output / f"{name}.json", value)
        with (args.output / "REPORT.md").open("x", encoding="utf-8") as f:
            f.write(report_text(funnel, execution, summary))
        print(json.dumps({"summary": summary, "all": funnel["all"], "buy_rejections": dict(Counter(
            r["reason"] for e in execution.values() for r in e["entry_records"] if r["status"] == "rejected"))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
