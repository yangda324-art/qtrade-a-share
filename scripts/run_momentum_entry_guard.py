#!/usr/bin/env python3
"""Only add close>=MA20 to entry; use archived baseline, at most three new runs."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/momentum_entry_guard_v1"
OLD = ROOT / "research/fixed_momentum_v1"
SNAPSHOTS = {"src/qtrade/strategies/research_momentum.py": "research_momentum.py",
             "src/qtrade/backtest/momentum_accounting.py": "momentum_accounting.py"}
FILES = [*SNAPSHOTS, "scripts/run_momentum_entry_guard.py", "tests/test_momentum_entry_guard.py",
         "tests/test_momentum_entry_guard_runner.py", "research/momentum_entry_guard_v1/PROTOCOL.md"]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


base = module("entry_guard_original_runner", ROOT / "scripts/run_fixed_momentum.py")


class Budget(base.Budget):
    def check(self) -> None:
        super().check()
        if time.monotonic() - self.started > 600:
            raise RuntimeError("Entry guard stopped: 600-second batch budget exceeded")

    def begin(self) -> None:
        if self.count >= 3:
            raise RuntimeError("Three-new-backtest budget exhausted")
        super().begin()


def prepare_protocol() -> dict:
    from qtrade.backtest.momentum_accounting import GATES
    from qtrade.data.research_smc_inputs import SOURCES, file_hash
    from qtrade.strategies.research_momentum import RULES

    old = json.loads((OLD / "protocol.json").read_bytes())
    summary = json.loads((OLD / "run_01/summary.json").read_bytes())
    if old["rules"] != RULES or old["gates"] != GATES or summary["backtests_used"] != 2:
        raise ValueError("Original rules, gates or consumed budget changed")
    for p, h in old["code_sha256"].items():
        actual = STUDY / "baseline" / SNAPSHOTS[p] if p in SNAPSHOTS else ROOT / p
        if file_hash(actual) != h:
            raise ValueError(f"Original code evidence changed: {p}")
    parent_path = ROOT / "research/smc_parameter_search_v1/protocol.json"
    if file_hash(parent_path) != old["input_protocol_sha256"]:
        raise ValueError("Data protocol drifted")
    for key, path in SOURCES.items():
        if file_hash(ROOT / path) != old["input_sha256"][key]:
            raise ValueError("Audited source changed")
    records = json.loads((ROOT / SOURCES["bars"]).read_bytes())["records"]
    if len(records) != 100 or [{"code": r["code"], "sha256": r["file_sha256"]} for r in records] != old["selected"]:
        raise ValueError("Original cohort changed")
    for r in records:
        if r["file"] != f"bars/{r['code']}.parquet" or not 1 <= r["rows"] <= 1500:
            raise ValueError("Unexpected historical bar path/count")
        if file_hash(ROOT / "research/short_term_reversal_v2/normalization_v1" / r["file"]) != r["file_sha256"]:
            raise ValueError("Original bar bytes changed")
    audit = ROOT / "research/smc_confirmation_v2/run_01/event_audit.json"
    if file_hash(audit) != old["event_audit_sha256"] or json.loads(audit.read_bytes())["blockers"]:
        raise ValueError("Corporate-action evidence changed")
    baseline_paths = ["protocol.json", "run_01/summary.json", "run_01/attempts.jsonl",
                      "run_01/development.json", "run_01/exploration.json"]
    return {"schema": "momentum_entry_guard_v1", "only_rule_change": "entry_signal_value_gte_valid_MA20",
            "unchanged_rules": RULES, "unchanged_gates": GATES, "periods": base.PERIODS,
            "input_protocol_sha256": file_hash(parent_path), "input_sha256": old["input_sha256"],
            "selected": old["selected"], "original_code_sha256": old["code_sha256"],
            "baseline_sha256": {p: file_hash(OLD / p) for p in baseline_paths},
            "code_sha256": {p: file_hash(ROOT / p) for p in FILES},
            "budget": {"prior_backtests": 2, "max_new_backtests": 3, "max_cumulative_backtests": 5,
                       "workers": 1, "numeric_threads": 1, "peak_rss_mib": 1024, "case_seconds": 120,
                       "batch_seconds": 600, "max_symbols": 100, "max_rows": 150000},
            "read_2025_prices": False, "llm_calls": 0, "network_calls": 0, "parameter_search": False,
            "independent_out_of_sample": False, "production_changed": False}


def evaluate_stages(run_case: Callable) -> dict:
    from qtrade.backtest.momentum_accounting import acceptance

    results, gates = {}, {}
    results["development"] = run_case("development", "development", 1)
    dev = results["development"]
    if dev["performance"] is None or dev["first_unknown_valuation_date"] is not None:
        return {"status": "stopped_development_unknown", "results": results, "gates": gates}
    results["exploration"] = run_case("exploration", "exploration", 1)
    gates["exploration"] = acceptance(results["exploration"])
    if not gates["exploration"]["passed"]:
        return {"status": "not_adopted_exploration_failed", "results": results, "gates": gates}
    results["exploration_stress"] = run_case("exploration_stress", "exploration", 2)
    gates["exploration_stress"] = acceptance(results["exploration_stress"], stress=True)
    return {"status": "exploratory_candidate_only" if gates["exploration_stress"]["passed"] else "not_adopted_stress_failed",
            "results": results, "gates": gates}


def trade_summary(result: dict) -> dict:
    cycles = result["completed_cycles"]
    early = sum(c["holding_sessions"] == 2 for c in cycles)
    decisions = {d["date"]: d for d in result["decisions"]}
    buys = [a for a in result["attempts"] if a["side"] == "buy" and a["filled"]]
    return {"performance": result["performance"], "completed_trades": len(cycles),
            "buy_fills": len(buys), "next_session_exits": early,
            "next_session_exit_fraction": early / len(cycles) if cycles else None,
            "mean_completed_holding_sessions": sum(c["holding_sessions"] for c in cycles) / len(cycles) if cycles else None,
            "MA_exit_created_on_buy_day": sum(decisions[a["date"]]["pending_exits"].get(a["code"], {}).get("date") == a["date"] for a in buys),
            "fees": result["fees"], "slippage": result["modeled_slippage"], "open_cycles": result["open_cycles"]}


def compare(result: dict, baseline: dict) -> dict:
    """Read existing fills and causal signal telemetry, never rerun the old strategy."""
    checks = result["entry_guard_audit"]
    indexed = {(c["code"], c["date"]): c for c in checks}
    if len(indexed) != len(checks) or any(c["buy"] and c["exit"] for c in checks):
        raise ValueError("Duplicate or conflicting entry audit")
    original_by_fill = {}
    for a in baseline["attempts"]:
        if a["side"] == "buy" and a["filled"]:
            key = (a["code"], a["signal_date"])
            if key not in indexed or abs(indexed[key]["score"] - a["score"]) > 1e-12:
                raise ValueError("Original signal coordinates/score changed")
            original_by_fill[a["code"], a["date"]] = indexed[key]
    new_buys = [a for a in result["attempts"] if a["side"] == "buy" and a["filled"]]
    for a in new_buys:
        c = indexed[a["code"], a["signal_date"]]
        if c["blocked"] or not c["buy"] or c["exit"] or not c["signal_value"] >= c["ma20"]:
            raise ValueError("Actual entry lacks a prior-close MA20 pass")
    early = [c for c in baseline["completed_cycles"] if c["holding_sessions"] == 2]
    conflicting_early = sum(original_by_fill[c["code"], c["opened"]]["blocked"] for c in early)
    return {"baseline": trade_summary(baseline), "corrected": trade_summary(result),
            "entry_guard": {"period_raw_buy_candidates_before_portfolio_checks": len(checks),
                            "blocked_below_ma20": sum(c["blocked"] for c in checks),
                            "remaining_buy_exit_conflicts": 0, "actual_entries_verified": len(new_buys),
                            "baseline_buys_already_below_MA_on_signal_day": sum(c["blocked"] for c in original_by_fill.values()),
                            "baseline_next_session_exits_with_conflicting_signal": conflicting_early,
                            "baseline_next_session_exits_without_conflicting_signal": len(early) - conflicting_early},
            "baseline_read_from_archive_not_rerun": True}


def report(outcome: dict, comparisons: dict, details: dict, summary: dict) -> str:
    def fmt(value, spec=".3%"):
        return "未知" if value is None else format(value, spec)

    lines = ["# 动量买入MA20检查：单项修正对照", "", "结论：`" + outcome["status"] + "`。", "",
             "只增加有效收盘信号值>=MA20的买入条件；退出、仓位、费用、成交与重试不变。",
             "基线读取旧归档，不重跑。2023-2024为连续账户，不能与开发段串接或冒充新样本外。", "",
             "| 阶段 | 版本 | 净收益 | 最大回撤 | 完成交易 | 次日退出/比例 | 持有交易日均值 | 费用/滑点元 |",
             "|---|---|---:|---:|---:|---|---:|---:|"]
    for stage, pair in comparisons.items():
        for version in ("baseline", "corrected"):
            r = pair[version]
            p = r["performance"] or {}
            lines.append(f"| {stage} | {version} | {fmt(p.get('total_return'))} | {fmt(p.get('max_drawdown'))} | "
                         f"{r['completed_trades']} | {r['next_session_exits']}/{fmt(r['next_session_exit_fraction'])} | "
                         f"{fmt(r['mean_completed_holding_sessions'], '.2f')} | {r['fees']:.2f}/{r['slippage']:.2f} |")
    lines += ["", "费用与滑点已计入净收益；持有天数包括首尾交易日，次日退出指两个交易日完成的周期。",
              "exploration_stress若运行，corrected列为双倍成本，baseline仍为旧基础成本，仅作压力参照。",
              "", "## 信号互斥与旧交易分类", "", "```json",
              json.dumps({k: v["entry_guard"] for k, v in comparisons.items()}, ensure_ascii=False, indent=2), "```",
              "", "原始候选计数是持仓/资金/成交过滤之前的股票日，包括已持仓股票，不是拒单数量。",
              "旧交易分类按生成买入信号的前收盘核对，不把买入后新跌破的合法退出算成原有冲突。",
              "", "## 原门槛", "", "```json", json.dumps(outcome["gates"], ensure_ascii=False, indent=2), "```",
              "", "## 补充指标与分年", ""]
    for stage, pair in comparisons.items():
        lines += ["### " + stage, "", "```json",
                  json.dumps({"metrics": {v: pair[v]["performance"] for v in ("baseline", "corrected")},
                              "corrected_diagnostics": details[stage]}, ensure_ascii=False, indent=2, default=str), "```", ""]
    lines += ["## 边界与验证", "", "- 2025未解封、未读取价格、未计算收益；无AI、采集、搜索或新候选。",
              "- 基础探索不通过即停止，不把冲突修复或亏损缩小当成策略获准采用。",
              "- 保留时点股票池未认证、公司行动次级来源、日线模型成交等既有限制。",
              "- 沪深300价格指数仅是未含分红/成本、未匹配仓位的市场参照，不等于可投资Alpha。",
              "- 原研究协议未更新；代码修订后的旧入口拒绝指纹漂移是预期保护，旧代码保存在baseline。",
              "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    frozen, output = STUDY / "protocol.json", STUDY / "run_01"
    if (args.prepare and frozen.exists()) or (not args.prepare and output.exists()):
        parser.error("No overwrite, budget reset, or implicit retry")
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = module("entry_guard_protection", ROOT / "research/smc_data_readiness_v1/audit_inputs.py")
    writer = module("entry_guard_writer", ROOT / "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    before, started = guard.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(frozen, protocol)
        print(json.dumps({"prepared": str(frozen), "prices_decoded": 0, "new_candidate_count": 1}))
        return
    if protocol != json.loads(frozen.read_bytes()):
        raise ValueError("Frozen correction protocol drifted")
    with tempfile.TemporaryDirectory(prefix="qtrade-entry-guard-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        from qtrade.backtest.momentum_accounting import reconcile_momentum, run_momentum
        from qtrade.data.research_smc_search_inputs import load_prefix

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "tests/test_momentum_entry_guard.py",
                          "tests/test_momentum_entry_guard_runner.py", "tests/test_fixed_momentum.py",
                          "tests/test_fixed_momentum_runner.py", "tests/test_cohort_accounting.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Pre-run acceptance tests failed; no real cohort runs started")
        output.mkdir(exist_ok=False)
        timings, comparisons, details = {}, {}, {}
        parent = json.loads((ROOT / "research/smc_parameter_search_v1/protocol.json").read_bytes()) | {"periods": base.PERIODS}
        with Budget() as budget, (output / "attempts.jsonl").open("x", encoding="utf-8") as ledger:
            def run_case(name: str, stage: str, multiplier: int) -> dict:
                if stage not in base.PERIODS or budget.count >= 3:
                    raise ValueError("Unapproved period or exhausted three-run budget")
                slot = budget.count + 1
                ledger.write(json.dumps({"new_slot": slot, "cumulative_slot": 2 + slot, "name": name,
                                         "cost_multiplier": multiplier, "event": "started"}) + "\n")
                ledger.flush()
                try:
                    budget.begin()
                    t = time.monotonic()
                    frames, events, endings, days, benchmark = load_prefix(ROOT, parent, stage)
                    result = run_momentum(frames, events, endings, days, start=base.PERIODS[stage][0],
                                          end=base.PERIODS[stage][1], cost_multiplier=multiplier, check_budget=budget.check)
                    reconciled = reconcile_momentum(result, events, frames, endings)
                    baseline = json.loads((OLD / "run_01" / (stage + ".json")).read_bytes())
                    comparisons[name] = compare(result, baseline)
                    details[name] = base.diagnostics(result, benchmark)
                    budget.check()
                    writer.write_new(output / (name + ".json"), result)
                    timings[name] = {"seconds": round(time.monotonic() - t, 3), "peak_rss_mib": round(base.rss_mib(), 3),
                                     "reconciliation": reconciled}
                    ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "completed"}) + "\n")
                    ledger.flush()
                    print(json.dumps({"completed": name, "new_slot": slot, "performance": result["performance"],
                                      "entry_guard": comparisons[name]["entry_guard"]}), flush=True)
                    budget.deadline = None
                    return result
                except Exception as exc:
                    ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "failed",
                                             "error": str(exc)}) + "\n")
                    ledger.flush()
                    raise

            outcome = evaluate_stages(run_case)
            changed = [p for p, h in before.items() if not (ROOT / p).is_file() or guard.digest(ROOT / p) != h]
            if changed:
                raise RuntimeError(f"Protected files changed: {changed}")
            summary = {"status": outcome["status"], "tests": vars(gate), "new_backtests": budget.count,
                       "max_new_backtests": 3, "previous_backtests": 2, "cumulative_backtests": 2 + budget.count,
                       "baseline_backtests_rerun": 0, "gates": outcome["gates"], "per_case": timings,
                       "entry_conflicts_remaining": 0, "read_2025_prices": False, "network_calls": 0,
                       "llm_calls": 0, "parameter_search": False, "production_changed": False,
                       "protection": {"checked": len(before), "changed": changed},
                       "measurement": {"seconds": round(time.monotonic() - started, 3),
                                       "peak_rss_mib": round(base.rss_mib(), 3), "workers": 1, "numeric_threads": 1}}
            writer.write_new(output / "summary.json", summary)
            writer.write_new(output / "comparison.json", comparisons)
            writer.write_new(output / "diagnostics.json", details)
            with (output / "REPORT.md").open("x", encoding="utf-8") as stream:
                stream.write(report(outcome, comparisons, details, summary))
            print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
