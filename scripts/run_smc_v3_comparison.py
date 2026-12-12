#!/usr/bin/env python3
"""Exactly one V3 candidate versus frozen V2, three periods, offline and bounded."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import signal
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/smc_confirmation_v3"
BASELINE = ROOT / "research/smc_parameter_search_v1"
FILES = ["src/qtrade/strategies/research_smc_v3.py", "src/qtrade/backtest/smc_v3_comparison.py",
         "scripts/run_smc_v3_comparison.py", "tests/test_research_smc_v3.py",
         "tests/test_smc_v3_comparison.py", "research/smc_confirmation_v3/PROTOCOL.md"]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def module(name: str, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


class RunBudget:
    """Main-thread POSIX watchdog; no workers or unbounded background polling."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.case_deadline: float | None = None
        self.case = "load"

    def begin_case(self, name: str) -> None:
        self.case, self.case_deadline = name, time.monotonic() + 180
        self.check()

    def check(self) -> None:
        now = time.monotonic()
        if peak_rss_mib() > 1024:
            raise RuntimeError("V3 comparison stopped: 1 GiB peak RSS budget exceeded")
        if now - self.started > 300 or (self.case_deadline is not None and now > self.case_deadline):
            raise RuntimeError(f"V3 comparison stopped: wall-time budget exceeded ({self.case})")

    def _alarm(self, signum: int, frame: object) -> None:
        self.check()

    def __enter__(self) -> RunBudget:
        if signal.getitimer(signal.ITIMER_REAL) != (0., 0.):
            raise RuntimeError("Another timer is active; refusing to replace it")
        self.previous_handler = signal.signal(signal.SIGALRM, self._alarm)
        signal.setitimer(signal.ITIMER_REAL, .25, .25)
        return self

    def __exit__(self, *args: object) -> None:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self.previous_handler)


def prepare_protocol() -> dict:
    """Check old evidence, freeze one rule and acceptance gates before computing PnL."""
    from qtrade.backtest.smc_parameter_search import PERIODS
    from qtrade.backtest.smc_v3_comparison import ADOPTION_RULES
    from qtrade.data.research_smc_inputs import file_hash
    from qtrade.strategies.research_smc import RULES
    from qtrade.strategies.research_smc_v3 import CONFIRMATION_RULE
    from qtrade.strategies.smc_holding import HOLDING_RULES

    frozen_path = ROOT / "research/smc_signal_funnel_v1/protocol.json"
    frozen = json.loads(frozen_path.read_bytes())
    parent = module("v3_frozen_inputs", "scripts/study_smc_signal_funnel.py")
    if parent.prepare_protocol() != frozen:
        raise ValueError("Frozen V2/data evidence changed")
    return {"schema": "smc_confirmation_v3", "versions": ["v2", "v3"], "periods": PERIODS,
            "only_policy_change": CONFIRMATION_RULE, "unchanged_signal_thresholds": RULES,
            "unchanged_holding_rules": HOLDING_RULES, "adoption_rules": ADOPTION_RULES,
            "parent_protocol_sha256": file_hash(BASELINE / "protocol.json"),
            "baseline_result_sha256": frozen["original_result_sha256"],
            "frozen_evidence_sha256": file_hash(frozen_path),
            "code_sha256": {p: file_hash(ROOT / p) for p in FILES},
            "budget": {"workers": 1, "numeric_threads": 1, "account_backtests": 6,
                       "max_symbols": 100, "max_rows": 150000, "peak_rss_mib": 1024,
                       "case_wall_seconds": 180, "command_wall_seconds": 300, "command_cpu_seconds": 180,
                       "watchdog_seconds": .25, "max_file_mib": 32},
            "network_calls": 0, "llm_calls": 0, "parameter_search": False,
            "production_switched": False, "independent_out_of_sample": False, "read_2025_prices": False}


def evaluate(budget: RunBudget) -> tuple[dict, dict, dict]:
    """Six serial evaluations. Exact baseline verification precedes publication."""
    from qtrade.backtest.smc_accounting import run_smc_accounting
    from qtrade.backtest.smc_parameter_search import PERIODS
    from qtrade.backtest.smc_v3_comparison import decide, reconcile_cycles, result_row
    from qtrade.data.research_smc_search_inputs import load_prefix
    from qtrade.strategies.research_smc_v2 import scan_symbol as v2
    from qtrade.strategies.research_smc_v3 import scan_symbol as v3

    parent = json.loads((BASELINE / "protocol.json").read_bytes())
    results, rows, timings = {}, {}, {}
    for stage, (start, end) in PERIODS.items():
        budget.begin_case(stage + ":load")
        frames, events, delistings, days, benchmark = load_prefix(ROOT, parent, stage)
        by_day, bars = {}, {}
        for code, frame in frames.items():
            bars[code] = frame.to_dict("records")
            for row in bars[code]:
                by_day.setdefault(row["session_date"], {})[code] = row
        results[stage], rows[stage] = {}, {}
        for version, scan in (("v2", v2), ("v3", v3)):
            budget.begin_case(stage + ":" + version)
            started = time.monotonic()
            intents, events_count, skips = [], Counter(), Counter()
            for code in sorted(frames):
                scanned = scan(code, bars[code], days, benchmark,
                               ex_dates={e["ex_date"] for e in events if e["code"] == code}, end=end)
                intents.extend(s for s in scanned["signals"] if start <= s["confirmed_on"] <= end)
                events_count.update(e["kind"] for e in scanned["events"] if start <= e["date"] <= end)
                skips.update(scanned["skip_reason_counts"])
                budget.check()
            result = run_smc_accounting(frames, events, delistings, intents, days, start=start, end=end)
            budget.check()
            if version == "v2":
                saved = json.loads((BASELINE / "run_01" / stage / "d5_b50.json").read_bytes())
                if intents != saved["intents"] or json.loads(json.dumps(result, default=str)) != saved["accounting"]:
                    raise ValueError(f"Frozen V2 not reproduced: {stage}")
            replay = reconcile_cycles(result, events, days, by_day, delistings)
            rows[stage][version] = result_row(result, replay)
            results[stage][version] = {"intents": intents, "accounting": result,
                                      "period_signal_events": dict(events_count),
                                      "prefix_skip_counts_including_warmup": dict(skips)}
            timings[stage + ":" + version] = {"seconds": round(time.monotonic() - started, 3),
                                               "peak_rss_mib": round(peak_rss_mib(), 3)}
            print(json.dumps({"completed": stage + ":" + version,
                              "intents": len(intents), "buys": rows[stage][version]["buy_fills"],
                              "round_trips": rows[stage][version]["completed_trades"]}), flush=True)
        del frames, bars, by_day
    comparison = {"rows": rows, "adoption": decide(rows), "periods_have_separate_opening_cash": True,
                  "costs_already_in_net_return": True, "new_candidate_count": 1, "account_backtests": 6}
    return results, comparison, timings


def report_text(comparison: dict, summary: dict) -> str:
    """Report all periods, costs and failed gates; never a best-case-only handoff."""
    adoption = comparison["adoption"]
    decision = "采用为研究候选（不切换默认策略）" if adoption["decision"] == "adopt_as_research_candidate" else "不采用 V3"

    def fmt(value, spec=".4%"):
        return "未知" if value is None else format(value, spec)

    lines = ["# V3 收回即确认：固定规则对照", "", "## 结论", "", "**" + decision + "。本轮结束，不追加候选。**", "",
             "只取消多日等待确认，原V2、风险、退出、账务、数据和默认配置保持不变。",
             "确认时点提前会机械改变ATR、入场价、股数与2R/3R绝对价，并可能增加候选事件；没有更改公式和阈值。",
             "所有年份已被研究，本结果不是新的独立样本外证明。", "", "## 同口径结果", "",
             "每段独立初始资金100000元，含成本与期末持仓估值；不能把各段收益直接相乘。",
             "| 时间段 | 版本 | 净收益 | 最大回撤 | 信号/买入/完成 | 期末未完周期 | 费用元 | 滑点元 | 换手倍数 | 平均仓位 | 平均持有交易日 |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for stage, pair in comparison["rows"].items():
        for version, row in pair.items():
            p = row["performance"] or {}
            lines.append(f"| {stage} | {version} | {fmt(p.get('total_return'))} | {fmt(p.get('max_drawdown'))} | "
                         f"{row['signals_due']}/{row['buy_fills']}/{row['completed_trades']} | {row['open_cycles']} | "
                         f"{row['fees_cny']:.2f} | {row['modeled_slippage_cny']:.2f} | {fmt(p.get('turnover'), '.4f')} | "
                         f"{fmt(p.get('average_exposure'))} | {fmt(row['mean_completed_holding_sessions'], '.2f')} |")
    lines += ["", "train=2020-2022；validation=2023；test=2024。test只是历史分段名称，不代表未见数据。",
              "持有交易日包括买入和最后卖出日，仅对已完成周期求均值；期末未平仓/未完权益单列。",
              "费用与滑点已体现在净收益，不再次扣减。", "", "## 补充指标", "",
              "| 时间段 | 版本 | Sharpe | Sortino | 年化波动 | 胜率 | 成交笔数 | 最大仓位 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for stage, pair in comparison["rows"].items():
        for version, row in pair.items():
            p = row["performance"] or {}
            lines.append(f"| {stage} | {version} | {fmt(p.get('sharpe'), '.4f')} | {fmt(p.get('sortino'), '.4f')} | "
                         f"{fmt(p.get('annual_volatility'))} | {fmt(p.get('win_rate'))} | {p.get('n_fills', '未知')} | "
                         f"{fmt(p.get('max_exposure'))} |")
    lines += ["", "## 预先冻结的采用门槛", "", "| 阶段 | 净收益为正 | 净收益高于V2 | 回撤不增加 | 完成交易至少5笔 |",
              "|---|---|---|---|---|"]
    for stage, gates in adoption["gates"].items():
        lines.append("| " + stage + " | " + " | ".join("通过" if v else "未通过" for v in gates.values()) + " |")
    lines += ["", f"2023+2024完成交易合计 {adoption['combined_completed_trades']}，要求至少20。",
              "最低交易数只是工程验收线，不是统计有效性的证明。",
              "未通过项：`" + json.dumps(adoption["failed_gates"], ensure_ascii=False) + "`。", "",
              "## 拒单与估值", ""]
    for stage, pair in comparison["rows"].items():
        for version, row in pair.items():
            lines.append(f"- {stage}/{version}：拒单 `{json.dumps(row['rejections'], ensure_ascii=False)}`；"
                         f"首次未知估值 `{row['unknown_since']}`。")
    lines += ["", "## 边界", "",
              "- 使用原有100股；股票池未认证PIT，部分公司行动原始证据与退市清偿仍有限制。",
              "- 日线成交、排队、滑点、分红税准备金都是既有模型假设，不能等同券商真实执行。",
              "- 可能跨公司行动的持仓仍进入原历史账本；未知估值使该段不通过，绝不填零来产生盈利。",
              "- V3不再等待，可能对连续扫低日发出意图；原账户仍拒绝重复持仓加仓。",
              "- 不将本次对照解释为T+1的因果实验，不改变上一轮核心形态研究结论。",
              "- 不修改默认策略、不交易、不扩大采集、不调用AI、不搜索参数、不追加V4。", "",
              "## 验证与资源", "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--protocol", type=Path, default=STUDY / "protocol.json")
    parser.add_argument("--output", type=Path, default=STUDY / "run_01")
    args = parser.parse_args()
    if (args.prepare and args.protocol.exists()) or (not args.prepare and args.output.exists()):
        parser.error("New output paths required; no overwrite")
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = module("v3_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = module("v3_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    before, started = guard.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "stock_prices_decoded": 0, "new_candidates": 1}))
        return
    if protocol != json.loads(args.protocol.read_bytes()):
        raise ValueError("Frozen protocol drifted; no silent rule changes")
    with tempfile.TemporaryDirectory(prefix="qtrade-v3-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "tests/test_research_smc_v3.py",
                          "tests/test_smc_v3_comparison.py", "tests/test_research_smc_v2.py",
                          "tests/test_smc_accounting.py", "tests/test_cohort_accounting.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError(f"Acceptance tests failed: {vars(gate)}")
        with RunBudget() as budget:
            results, comparison, timings = evaluate(budget)
            changed = [p for p, h in before.items() if not (ROOT / p).is_file() or guard.digest(ROOT / p) != h]
            if changed:
                raise RuntimeError(f"Protected files changed: {changed}")
            summary = {"tests": vars(gate), "symbols": 100, "v2_all_three_archives_reproduced_exactly": True,
                       "account_backtests": 6, "per_case": timings, "decision": comparison["adoption"]["decision"],
                       "network_calls": 0, "llm_calls": 0, "parameter_search": False, "production_switched": False,
                       "protection": {"checked": len(before), "changed": changed},
                       "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                                       "numeric_threads": 1, "peak_rss_mib": round(peak_rss_mib(), 3)}}
            args.output.mkdir(parents=True, exist_ok=False)
            writer.write_new(args.output / "comparison.json", comparison)
            writer.write_new(args.output / "summary.json", summary)
            for stage, pair in results.items():
                for version, result in pair.items():
                    writer.write_new(args.output / f"{stage}_{version}.json", result)
            with (args.output / "REPORT.md").open("x", encoding="utf-8") as stream:
                stream.write(report_text(comparison, summary))
            print(json.dumps({"summary": summary, "adoption": comparison["adoption"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
