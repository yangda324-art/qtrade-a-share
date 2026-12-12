#!/usr/bin/env python3
"""Offline original-vs-one-rule comparison; one worker, four bounded runs only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import socket
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

PERIODS = {"development": ["2020-01-01", "2022-12-31"],
           "exploratory_validation": ["2023-01-01", "2024-12-31"]}
VARIANTS = ["original_no_retry", "retry_unselected_exit_next_session"]
ENGINE = "src/qtrade/backtest/cohort_accounting.py"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: object) -> object:
    return json.loads(json.dumps(value, allow_nan=False))


def validate_protocol(protocol: dict) -> None:
    if (protocol["schema"] != "cohort_exit_retry_protocol_v1" or protocol["baseline"] != "accounting_run_v2"
            or protocol["periods"] != PERIODS or protocol["variants"] != VARIANTS
            or protocol["budget"] != {"workers": 1, "numeric_threads": 1, "max_symbols": 100,
                                      "max_rows": 150000, "max_backtests": 4, "cpu_seconds": 120,
                                      "output_file_limit_mib": 32, "network_calls": 0,
                                      "llm_calls": 0, "live_orders": False, "read_2025": False}):
        raise ValueError("unsupported protocol; no silent search or budget changes")


def load_frozen(study: Path, protocol: dict) -> dict:
    expected_names = {"summary.json", "development.json", "exploratory_validation.json",
                      "resolved_events.json", "protocol.json"}
    if set(protocol["baseline_sha256"]) != expected_names:
        raise ValueError("incomplete frozen manifest")
    frozen = {}
    for name, sha in protocol["baseline_sha256"].items():
        path = study / protocol["baseline"] / name
        if digest(path) != sha:
            raise ValueError(f"baseline fingerprint mismatch: {name}")
        frozen[name] = json.loads(path.read_bytes())
    for name, sha in frozen["summary.json"]["code_sha256"].items():
        # Only this engine gained a default-off switch; full baseline parity is
        # mandatory below. All other original model/data code remains pinned.
        if name != ENGINE and digest(Path(name)) != sha:
            raise ValueError(f"unchanged baseline dependency drift: {name}")
    if frozen["protocol.json"]["periods"] != PERIODS:
        raise ValueError("baseline periods mismatch")
    return frozen


def compare_period(original: dict, changed: dict, audits: dict) -> dict:
    def signals(result: dict) -> list:
        return [(d["date"], d["selected"], d["scores"]) for d in result["decisions"]]

    same_signals = canonical(signals(original)) == canonical(signals(changed))
    complete = original["performance"] is not None and changed["performance"] is not None
    if complete and not same_signals:
        raise ValueError("unexpected signal drift in single-rule comparison")
    fields = ("total_return", "annual_return", "max_drawdown", "annual_volatility", "sharpe", "sortino",
              "turnover", "average_exposure", "win_rate", "n_fills", "n_trades", "final_equity")
    metrics = {k: {"original": original["performance"][k], "retry": changed["performance"][k],
                   "difference": changed["performance"][k] - original["performance"][k]}
               for k in fields} if complete else None
    retry_events = changed["exit_retry_events"]
    attempts = [e for e in retry_events if e["kind"] == "attempt"]
    retried = {e["intent_id"] for e in attempts if e["is_retry"]}
    affected = {e["intent_id"] for e in attempts if e["reason"] or e["remaining"]} | retried
    holding = {}
    for name, audit in audits.items():
        if audit is None:
            holding[name] = None
            continue
        cycles = audit["cycles"]
        holding[name] = {}
        for label, chosen in (("closed_at_most_five", [c for c in cycles if c["closed"] and c["holding_sessions"] <= 5]),
                              ("closed_over_five", [c for c in cycles if c["closed"] and c["holding_sessions"] > 5]),
                              ("still_open", [c for c in cycles if not c["closed"]])):
            holding[name][label] = {"count": len(chosen),
                                   "gross_pnl": round(sum(c["gross_pnl"] for c in chosen), 2),
                                   "net_pnl": round(sum(c["net_pnl"] for c in chosen), 2)}
    first_difference = None
    for left, right in zip(original["daily_accounts"], changed["daily_accounts"], strict=True):
        if left != right:
            first_difference = left["date"]
            break
    return {"original_full_result_reproduced": True, "identical_signal_dates_names_scores": same_signals,
            "first_account_difference": first_difference, "metrics": metrics,
            "costs": {name: a["bridge"] if a else None for name, a in audits.items()},
            "annual": {name: a["annual"] if a else None for name, a in audits.items()},
            "reconciliation": {name: a["reconciliation"] if a else "unvalued_account_no_aggregate_attribution"
                               for name, a in audits.items()},
            "holding_groups_retrospective": holding,
            "retry_counts": {"intents_with_retries": len(retried),
                             "extra_attempts": sum(e["is_retry"] for e in attempts),
                             "extra_attempts_with_fills": sum(e["is_retry"] and e["filled"] > 0 for e in attempts),
                             "extra_rejected_attempts": sum(e["is_retry"] and e["reason"] is not None for e in attempts),
                             "reselected_cancellations": sum(e["kind"] == "cancel_reselected" for e in retry_events),
                             "rejection_reasons": dict(Counter(e["reason"] for e in attempts if e["reason"]))},
            "affected_intent_events": [e for e in retry_events if e["intent_id"] in affected],
            "remaining_exits": changed["pending_exits"],
            "unknown_valuation": {"original": original["first_unknown_valuation_date"],
                                  "retry": changed["first_unknown_valuation_date"]}}


def render_report(summary: dict) -> str:
    labels = {"development": "2020–2022 开发段", "exploratory_validation": "2023–2024 探索验证段"}
    lines = ["# 清仓失败后逐日重试：固定单变量对照", "", "## 冻结规则", "",
             "原规则：连续入选则续持/按18%目标调整；落选才清仓。五日调仓不是五日强制卖出。"
             "清仓被拒或部分成交后，原实现丢弃剩余计划，等下一次五日调仓。",
             "本次唯一变化：落选股票保留未完成清仓意图，每个后续市场交易日开盘最多尝试一次。"
             "重新入选时先取消旧意图；仍未入选时沿用原意图。没有新增止损或最长持有期规则。",
             "每次仍检查涨跌停、停牌、T+1、送股上市锁定、整手/零股、前一日1%成交量上限和费用。"
             "不重试买单或仍入选股票的减仓，不增加盘中交易，不将缺失行情或退市持仓变成假成交。",
             "提前回收的现金等待原定调仓日再投入，之后因净资产变化引起的仓位变化属于单规则的后续影响。"
             "这是真正重新运行的策略对照，不是同成交路径费用加回。", "",
             "## 主要结果", "", "| 区间 | 原收益 | 重试收益 | 差值（百分点） | 原最大回撤 | 重试最大回撤 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, r in summary["periods"].items():
        m = r["metrics"]
        if m is None:
            lines.append(f"| {labels[name]} | 估值存在未知，禁止汇总比较 | | | | |")
            continue
        lines.append(f"| {labels[name]} | {m['total_return']['original']:.2%} | {m['total_return']['retry']:.2%} | "
                     f"{100*m['total_return']['difference']:+.2f} | {m['max_drawdown']['original']:.2%} | {m['max_drawdown']['retry']:.2%} |")
    for name, r in summary["periods"].items():
        lines += ["", f"## {labels[name]}", "", f"首次账户差异：{r['first_account_difference']}。",
                  "默认模式完整结果与旧文件逐字段一致，不只比较收益。两组的选股日期、入选名称及分数"
                  f"一致：{r['identical_signal_dates_names_scores']}。",
                  f"重试统计：{json.dumps(r['retry_counts'], ensure_ascii=False)}。",
                  f"期末未完成清仓意图：{len(r['remaining_exits'])}；估值未知：{r['unknown_valuation']}。", "",
                  "| 指标 | 原规则 | 重试规则 |", "|---|---:|---:|"]
        if r["metrics"]:
            for key in ("annual_return", "annual_volatility", "sharpe", "sortino", "turnover", "average_exposure", "win_rate", "n_fills", "n_trades"):
                m = r["metrics"][key]
                percentage = key in {"annual_return", "annual_volatility", "average_exposure", "win_rate"}
                values = [f"{m[k]:.2%}" if percentage else f"{m[k]:.3f}" for k in ("original", "retry")]
                lines.append(f"| {key} | {' | '.join(values)} |")
        lines += ["", "换手为区间双边成交额/平均净资产，不是年化单边换手。", "",
                  "| 金额（元） | 原规则 | 重试规则 |", "|---|---:|---:|"]
        if all(r["costs"].values()):
            for key in ("net_pnl", "gross_pnl", "fees", "slippage", "tax_reserve"):
                lines.append(f"| {key} | {r['costs']['original'][key]:,.2f} | {r['costs']['retry'][key]:,.2f} |")
        lines += ["", "gross为本组实际成交路径的价格与分红盈亏；两组路径可能不同。税项是保守预留，不是实际个人缴税。", "",
                  "| 年份 | 原净盈亏 | 重试净盈亏 | 差值 |", "|---|---:|---:|---:|"]
        if all(r["annual"].values()):
            for year, row in r["annual"]["original"].items():
                a, b = row["net_pnl"], r["annual"]["retry"][year]["net_pnl"]
                lines.append(f"| {year} | {a:,.2f} | {b:,.2f} | {b-a:+,.2f} |")
        lines += ["", "### 持仓延续（事后分组）", "", "| 规则 | 分组 | 轮数 | 毛盈亏 | 净盈亏 |", "|---|---|---:|---:|---:|"]
        for variant, groups in r["holding_groups_retrospective"].items():
            for group, item in (groups or {}).items():
                lines.append(f"| {variant} | {group} | {item['count']} | {item['gross_pnl']:,.2f} | {item['net_pnl']:,.2f} |")
        lines += ["", "### 发生重试或退出受阻的流水", "", "| 日期 | 股票 | 事件 | 本次成交 | 剩余 | 原因 |",
                  "|---|---|---|---:|---:|---|"]
        for event in r["affected_intent_events"]:
            lines.append(f"| {event['date']} | {event['code']} | {event['kind']} | {event.get('filled', '')} | "
                         f"{event.get('remaining', '')} | {event.get('reason') or ''} |")
    lines += ["", "## 限制", "",
              "没有搜索参数，也没有因观察结果更换规则。2023–2024与此前研究重叠，不是全新独立样本外验证。",
              "收益改变不代表选股信号改善；重试能更早退出，也可能错过反弹或造成更多费用。"
              "持仓时长是事后分组，不能据此删除亏损长持仓。",
              "只运行历史研究引擎的默认关闭开关，不改UI、PaperBroker或实盘调度。原证据、分红税、退市回收、"
              "日线撮合和点时数据限制继续适用。没有网络、LLM或真实交易。",
              "原历史归因脚本对旧引擎源码有严格指纹检查，源码演进后会拒绝直接重跑旧版本归因；"
              "本次使用新协议、当前源码指纹以及默认模式完整复现证明，不改写旧指纹或旧报告。", "",
              f"资源：{summary['measurement']['seconds']:.3f}秒，峰值RSS {summary['measurement']['peak_rss_mib']:.1f} MiB；"
              "单进程、单计算线程，2个区间×2种固定规则，共4次回测。", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("research/short_term_reversal_v2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a NEW directory")
    protocol_path = args.study / "exit_retry_protocol_v1.json"
    protocol = json.loads(protocol_path.read_bytes())
    validate_protocol(protocol)
    frozen = load_frozen(args.study, protocol)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    started = time.monotonic()
    with (tempfile.TemporaryDirectory(prefix="qtrade-exit-retry-") as temporary,
          patch.object(socket.socket, "connect", side_effect=RuntimeError("offline experiment: network disabled")),
          patch.object(socket.socket, "connect_ex", side_effect=RuntimeError("offline experiment: network disabled"))):
        tmp = Path(temporary)
        os.environ.update(QTRADE_CONFIG_DIR=str(tmp / "config"), QTRADE_PATHS__DATA_DIR=str(tmp / "data"),
                          QTRADE_PATHS__CACHE_DIR=str(tmp / "cache"), QTRADE_PATHS__LOG_DIR=str(tmp / "logs"),
                          QTRADE_PATHS__DB_PATH=str(tmp / "data/qtrade.sqlite"))
        (tmp / "config").mkdir()
        import pyarrow as pa

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        from qtrade.backtest.cohort_accounting import run_cohort
        from qtrade.backtest.cohort_attribution import attribute_trades, index_bars
        from qtrade.data.research_dataset import load_reviewed_cohort

        frames, events, delistings, audit = load_reviewed_cohort(args.study)
        if audit["input_sha256"] != frozen["summary.json"]["input_sha256"] or events != frozen["resolved_events.json"]:
            raise ValueError("input drift since original run")
        by_day = index_bars(frames)
        candidates, comparisons = {}, {}
        for name, (start, end) in PERIODS.items():
            original = run_cohort(frames, events, delistings, start=start, end=end)
            if canonical(original) != frozen[f"{name}.json"]:
                raise ValueError(f"FULL default-mode baseline parity failed: {name}")
            changed = run_cohort(frames, events, delistings, start=start, end=end, retry_unselected_exits=True)
            audits = {key: attribute_trades(result, by_day, events) if result["performance"] else None
                      for key, result in (("original", original), ("retry", changed))}
            comparisons[name] = compare_period(original, changed, audits)
            candidates[name] = changed
        paths = [Path(__file__), Path(ENGINE), Path("src/qtrade/backtest/exit_retry.py"),
                 Path("src/qtrade/backtest/cohort_attribution.py")]
        divisor = 1024**2 if sys.platform == "darwin" else 1024
        summary = {"schema": "cohort_exit_retry_comparison_v1", "periods": comparisons,
                   "baseline_sha256": protocol["baseline_sha256"], "input_sha256": audit["input_sha256"],
                   "baseline_code_sha256": frozen["summary.json"]["code_sha256"],
                   "current_code_sha256": {str(p): digest(p) for p in paths},
                   "protocol_sha256": digest(protocol_path),
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                                   "numeric_threads": 1, "backtests": 4,
                                   "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor},
                   "parameter_search": False, "network_calls": 0, "llm_calls": 0, "live_orders": False}
        args.output.mkdir(parents=True, exist_ok=False)
        for name, value in {"summary": summary, "protocol": protocol, **candidates}.items():
            with (args.output / f"{name}.json").open("x", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")
        with (args.output / "REPORT.md").open("x", encoding="utf-8") as stream:
            stream.write(render_report(summary))
        print(json.dumps({"measurement": summary["measurement"], "periods": {
            name: {k: r[k] for k in ("original_full_result_reproduced", "identical_signal_dates_names_scores",
                                    "metrics", "costs", "retry_counts", "unknown_valuation")}
            for name, r in comparisons.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
