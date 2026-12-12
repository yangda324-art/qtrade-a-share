#!/usr/bin/env python3
"""One fixed recent-return entry filter, at most three new gated evaluations."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/monthly_recent_entry_v1"
PARENT = ROOT / "research/monthly_daily_exit_v1/continuation_01"
FILES = ["scripts/run_monthly_recent_entry.py", "src/qtrade/strategies/research_monthly_recent.py",
         "src/qtrade/backtest/monthly_recent_entry.py", "tests/test_monthly_recent_entry.py",
         "tests/test_monthly_recent_entry_runner.py", "research/monthly_recent_entry_v1/PROTOCOL.md"]
spec = importlib.util.spec_from_file_location("recent_entry_parent", ROOT / "scripts/continue_monthly_daily_exit.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
daily, monthly = prior.daily, prior.monthly
evaluate_stages = daily.evaluate_stages
TESTS = [*daily.TESTS, "tests/test_monthly_recent_entry.py", "tests/test_monthly_recent_entry_runner.py"]


def prepare_protocol() -> dict:
    from qtrade.backtest.monthly_recent_entry import RULES

    parent = json.loads((PARENT / "protocol.json").read_bytes())
    if prior.prepare_protocol() != parent:
        raise ValueError("Frozen parent changed")
    summary = json.loads((PARENT / "run_01/summary.json").read_bytes())
    ledger = [json.loads(line) for line in (PARENT / "run_01/attempts.jsonl").read_text().splitlines()]
    if (summary["status"] != "not_adopted_exploration_failed" or summary["new_backtests_used"] != 3
            or summary["monthly_series_total"] != 6 or summary["protection"]["changed"]
            or summary["protection"]["frozen_sha256_changed"]
            or [r["new_slot"] for r in ledger if r["event"] == "started"] != [2, 3]
            or [r["new_slot"] for r in ledger if r["event"] == "completed"] != [2, 3]
            or len(ledger) != 4):
        raise ValueError("Parent stop/count evidence changed")
    expected = parent["rules"] | {"new_entry_recent_sessions": 21, "new_entry_recent_return_strictly_above": 0.}
    if expected != RULES or parent["gates"] != daily.GATES:
        raise ValueError("Unapproved rules or gates")
    archives = [p for p in PARENT.rglob("*") if p.is_file()]
    frozen = {}
    for field in ("parent_evidence_sha256", "repaired_code_sha256", "code_sha256", "baseline_sha256", "original_code_sha256"):
        frozen.update(parent[field])
    frozen.update({str(p.relative_to(ROOT)): daily.digest(p) for p in archives})
    hashes = {p: daily.digest(ROOT / p) for p in FILES}
    verification = STUDY / "verification/checks.json"
    if verification.exists() and json.loads(verification.read_bytes())["tested_code_sha256"] != hashes:
        raise ValueError("Recent-entry source changed after verification")
    return {"schema": "monthly_recent_entry_v1", "candidate_count": 1,
            "only_rule_change": "original_top_five_new_entries_require_positive_causal_21_session_return",
            "rules": RULES, "gates": parent["gates"], "periods": parent["periods"],
            "input_sha256": parent["input_sha256"], "selected": parent["selected"],
            "event_audit_sha256": parent["event_audit_sha256"], "versions": parent["versions"],
            "baseline_paths": {k: str((PARENT / "run_01" / (k + ".json")).relative_to(ROOT))
                               for k in ("development", "exploration")},
            "stress_daily_exit_baseline_available": False, "baseline_backtests_rerun": 0,
            "parent_sha256": frozen, "code_sha256": hashes,
            "verification_sha256": daily.digest(verification) if verification.exists() else None,
            "budget": parent["budget"] | {"max_backtests": 3, "remaining_backtests": 3},
            "prior_monthly_actual_starts": 6, "new_start_cap": 3, "monthly_series_start_cap": 9,
            "old_unused_budget_carried_forward": False, "read_2025_prices": False,
            "network_calls": 0, "llm_calls": 0, "parameter_search": False,
            "independent_out_of_sample": False, "production_changed": False}


def compare(result: dict, baseline: dict) -> dict:
    if result["period"] != baseline["period"]:
        raise ValueError("Different evaluation windows")
    a, b = result["daily_reviews"], baseline["daily_reviews"]
    if len(a) != len(b):
        raise ValueError("Daily review calendar changed")
    for new, old in zip(a, b, strict=True):
        if (any(new[k] != old[k] for k in ("date", "scores", "eligible_count", "unavailable"))
                or [list(p) for p in new["selected"]] != [list(p) for p in old["selected"]]):
            raise ValueError("Original unfiltered rankings changed")
    if result["cost_multiplier"] != baseline["cost_multiplier"]:
        if result["cost_multiplier"] != 2 or baseline["cost_multiplier"] != 1:
            raise ValueError("Unapproved cost comparison")
        s = monthly.prior.trade_summary(result)
        s["exit_intent_created_on_buy_day"] = s.pop("MA_exit_created_on_buy_day")
        return {"summaries": {"recent_entry": s}, "same_cost_baseline_available": False,
                "daily_unfiltered_rankings_identical": True, "baseline_rerun": False}
    pair = daily.compare(result, baseline)
    rename = {"monthly": "daily_exit", "daily_exit": "recent_entry"}
    pair["summaries"] = {rename[k]: v for k, v in pair["summaries"].items()}
    if pair["contributions"] is not None:
        pair["contributions"] = {c: {rename[k]: v for k, v in values.items()}
                                 for c, values in pair["contributions"].items()}
    fields = {"monthly_closed": "daily_exit_closed", "daily_exit_closed": "recent_entry_closed",
              "monthly_completed_pnl": "daily_exit_completed_pnl", "daily_exit_completed_pnl": "recent_entry_completed_pnl"}
    pair["top_contributor_entry_matches"] = [{fields.get(k, k): v for k, v in row.items()}
                                             for row in pair.get("top_contributor_entry_matches", [])]
    pair.update(same_cost_baseline_available=True, daily_unfiltered_rankings_identical=True)
    return pair


def verify(writer) -> dict:
    import pytest

    directory = STUDY / "verification"
    if directory.exists():
        raise ValueError("Verification already recorded")
    before, started, stream = daily.protected_snapshot(), time.monotonic(), io.StringIO()
    gate = writer.TestGate()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        rc = pytest.main(["-q", "-p", "no:cacheprovider"], plugins=[gate])
    lint = subprocess.run([str(ROOT / ".venv/bin/ruff"), "check", ".", "--no-cache"], cwd=ROOT,
                          capture_output=True, text=True, timeout=120, check=False)
    with tempfile.TemporaryDirectory(prefix="recent-entry-bytecode-") as cache:
        compiled = subprocess.run([sys.executable, "-m", "compileall", "-q", "src/qtrade", "tests", FILES[0]],
                                  cwd=ROOT, env=os.environ | {"PYTHONPYCACHEPREFIX": cache},
                                  capture_output=True, text=True, timeout=120, check=False)
    checks = {"tests": vars(gate), "pytest_exit_code": int(rc), "ruff_exit_code": lint.returncode,
              "compile_exit_code": compiled.returncode,
              "protection": {"checked": len(before), "changed": daily.protection_changes(before), "method": "metadata_only"},
              "tested_code_sha256": prepare_protocol()["code_sha256"],
              "measurement": {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": monthly.base.rss_mib()},
              "real_cohort_backtests_started": 0, "llm_calls": 0, "network_calls": 0,
              "not_run": {"format_mypy": "non_gating", "live_ui": "offline_research_only"}}
    directory.mkdir(exist_ok=False)
    for name, content in (("pytest.log", stream.getvalue()), ("ruff.log", lint.stdout + lint.stderr),
                          ("compile.log", compiled.stdout + compiled.stderr)):
        with (directory / name).open("x", encoding="utf-8") as f:
            f.write(content)
    writer.write_new(directory / "checks.json", checks)
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    return checks


def run_cases(protocol: dict, output: Path, writer) -> tuple:
    from qtrade.backtest.monthly_recent_entry import (
        reconcile_recent_entry,
        run_monthly_recent_entry,
    )
    from qtrade.data.research_smc_search_inputs import load_prefix

    comparisons, timings, details = {}, {}, {}
    output.mkdir(exist_ok=False)
    with daily.Budget() as budget, (output / "attempts.jsonl").open("x", encoding="utf-8") as ledger:
        def run_case(name: str, stage: str, cost: int) -> dict:
            if budget.count >= 3 or (name, stage, cost) != prior.CASES[budget.count]:
                raise ValueError("Unapproved stage or exhausted budget")
            slot = budget.count + 1
            ledger.write(json.dumps({"new_slot": slot, "monthly_series_slot": 6 + slot, "name": name,
                                     "stage": stage, "cost_multiplier": cost, "event": "started"}) + "\n")
            ledger.flush()
            try:
                budget.begin()
                started = time.monotonic()
                frames, events, endings, days, benchmark = load_prefix(ROOT, protocol, stage)
                result = run_monthly_recent_entry(frames, events, endings, days,
                                                 start=protocol["periods"][stage][0], end=protocol["periods"][stage][1],
                                                 cost_multiplier=cost, check_budget=budget.check)
                reconciled = reconcile_recent_entry(result, events, frames, endings)
                baseline = json.loads((ROOT / protocol["baseline_paths"][stage]).read_bytes())
                comparisons[name] = compare(result, baseline)
                details[name] = monthly.base.diagnostics(result, benchmark)
                budget.check()
                writer.write_new(output / (name + ".json"), result)
                timings[name] = {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": monthly.base.rss_mib(),
                                 "reconciliation": reconciled}
                ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "completed"}) + "\n")
                ledger.flush()
                print(json.dumps({"completed": name, "new_slot": slot, "performance": result["performance"]}), flush=True)
                budget.deadline = None
                return result
            except Exception as exc:
                ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "failed",
                                         "error": type(exc).__name__ + ": " + str(exc)}) + "\n")
                ledger.flush()
                raise
        outcome = evaluate_stages(run_case)
    return outcome, comparisons, timings, details, budget.count


def report(outcome: dict, summary: dict, comparisons: dict, details: dict) -> str:
    def fmt(value, spec=".2%"):
        return "未知" if value is None else format(value, spec)
    lines = ["# 原前5名新买入：最近21个交易日收益大于0", "", f"状态：`{outcome['status']}`。", "",
             "唯一变化是新买入过滤，不替补，不改变持仓退出、风险、成交、费用与账务。", "",
             "| 阶段 | 版本 | 累计净收益 | 最大回撤 | 买入/完成 | 次日退出 | 费用/滑点元 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, _, _ in prior.CASES:
        if name not in comparisons:
            lines.append(f"| {name} | 未运行/未成功产出 | - | - | - | - | - |")
            continue
        for version, s in comparisons[name]["summaries"].items():
            p = s["performance"] or {}
            lines.append(f"| {name} | {version} | {fmt(p.get('total_return'))} | {fmt(p.get('max_drawdown'))} | "
                         f"{s['buy_fills']}/{s['completed_trades']} | {s['next_session_exits']} | {s['fees']:.2f}/{s['slippage']:.2f} |")
    lines += ["", "前两段须净收益>0、回撤<=25%、完成交易>=20、无未知估值；压力段须净收益>0且无未知估值。",
              "任一失败或异常即停止，不放宽门槛、不使用未消耗次数追加候选。", "",
              "daily_exit为每日退出复核旧归档；recent_entry为本次新买入过滤。旧基线不重跑。",
              "压力场景无原每日退出的同成本归档，只报告本候选压力结果，不冒充同成本对照。"]
    for name, r in outcome["results"].items():
        lines += ["", "## " + name, "", "```json", json.dumps(
            {"performance": r["performance"], "counts": r["counts"], "diagnostics": details[name],
             "gate": outcome["gates"].get(name), "open_cycles": r["open_cycles"],
             "all_filter_checks": r["entry_checks"],
             "baseline_top_three": comparisons[name].get("baseline_top_three_positive_symbols"),
             "entry_matches": comparisons[name].get("top_contributor_entry_matches")}, ensure_ascii=False, indent=2), "```"]
    lines += ["", "## 边界与审计", "",
              "- 过滤数量是月末买入计划数，不是实际成交数；期末未成交计划也保留检查记录。",
              "- 每段独立初始10万元，不拼接净值；两段均为已使用的探索数据，不是独立样本外。",
              "- 费用与滑点已计入净收益；期末持仓按原账务估值，未伪造成已平仓利润。",
              "- 全部股票贡献保留于comparison.json；同日入场可能股数不同，差额不代表纯因果贡献。",
              "- 股票池时点性、公司行动来源和日线成交模型限制保留；不据此声称未来盈利。",
              "- 不调用AI、不读取2025价格、不采集、不搜索参数、不部署生产。",
              "- 未做非强制format/mypy及实机UI验收；图表只检查数据/结构，未做浏览器视觉验收。",
              "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```"]
    if outcome.get("error"):
        lines += ["", "工程异常：" + outcome["error"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    frozen, output = STUDY / "protocol.json", STUDY / "run_01"
    if (args.prepare and frozen.exists()) or (not args.prepare and not args.verify and output.exists()):
        parser.error("No overwrite, budget reset or automatic retry")
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = monthly.module("recent_entry_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = monthly.module("recent_entry_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    with tempfile.TemporaryDirectory(prefix="qtrade-recent-entry-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        if args.verify:
            sys.exit(0 if monthly.checks_passed(verify(writer)) else 1)
        if not monthly.checks_passed(json.loads((STUDY / "verification/checks.json").read_bytes())):
            raise ValueError("Pre-freeze verification did not pass")
        protocol = prepare_protocol()
        if args.prepare:
            writer.write_new(frozen, protocol)
            print(json.dumps({"prepared": str(frozen), "prices_decoded": 0, "new_start_cap": 3}))
            return
        if protocol != json.loads(frozen.read_bytes()):
            raise ValueError("Frozen recent-entry protocol drifted")
        before, started = daily.protected_snapshot(), time.monotonic()
        import pytest
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *TESTS], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Pre-run tests failed; no cohort backtests started")
        outcome, comparisons, timings, details, count = run_cases(protocol, output, writer)
        chart = monthly.chart(outcome["results"], output / "EQUITY.html") if outcome["results"] else None
        changed = daily.protection_changes(before)
        drifted = [p for p, h in (protocol["parent_sha256"] | protocol["code_sha256"]).items()
                   if daily.digest(ROOT / p) != h]
        summary = {"status": outcome["status"], "new_backtests_used": count, "new_backtests_max": 3,
                   "prior_monthly_actual_starts": 6, "monthly_series_total": 6 + count,
                   "tests": vars(gate), "gates": outcome["gates"], "per_case": timings,
                   "baseline_backtests_rerun": 0, "read_2025_prices": False, "llm_calls": 0, "network_calls": 0,
                   "parameter_search": False, "production_changed": False,
                   "protection": {"checked": len(before), "changed": changed, "frozen_sha256_changed": drifted,
                                  "other_data_check": "stat_only_no_sealed_price_reads"},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": monthly.base.rss_mib(),
                                   "workers": 1, "numeric_threads": 1}, "chart": chart}
        for name, value in (("summary.json", summary), ("comparison.json", comparisons), ("diagnostics.json", details)):
            writer.write_new(output / name, value)
        with (output / "REPORT.md").open("x", encoding="utf-8") as f:
            f.write(report(outcome, summary, comparisons, details))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if changed or drifted or outcome["status"] == "stopped_execution_error":
            sys.exit(1)


if __name__ == "__main__":
    main()
