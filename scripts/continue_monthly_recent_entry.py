#!/usr/bin/env python3
"""Authorized 19-trade development exception; gated original slots two and three."""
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
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "research/monthly_recent_entry_v1"
STUDY = PARENT / "continuation_01"
FILES = ["scripts/continue_monthly_recent_entry.py", "tests/test_monthly_recent_entry_continuation.py",
         "research/monthly_recent_entry_v1/continuation_01/AMENDMENT.md"]
CASES = (("exploration", 1), ("exploration_stress", 2))
spec = importlib.util.spec_from_file_location("continued_recent_origin", ROOT / "scripts/run_monthly_recent_entry.py")
recent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recent)
daily, monthly = recent.daily, recent.monthly


class Budget(daily.Budget):
    def __init__(self) -> None:
        super().__init__()
        self.count = 1  # The archived development run remains consumed.


def validate_origin(summary: dict, ledger: list[dict], development: dict) -> None:
    expected = [{"new_slot": 1, "monthly_series_slot": 7, "name": "development", "stage": "development",
                 "cost_multiplier": 1, "event": "started"},
                {"new_slot": 1, "name": "development", "event": "completed"}]
    gate = daily.acceptance(development)
    if (ledger != expected or summary["status"] != "not_adopted_development_failed"
            or summary["new_backtests_used"] != 1 or summary["new_backtests_max"] != 3
            or summary["monthly_series_total"] != 7 or summary["gates"] != {"development": gate}
            or gate["failed"] != ["completed_trades_at_least_20"]
            or development["counts"]["round_trips"] != 19
            or development["period"] != monthly.PERIODS["development"] or development["cost_multiplier"] != 1
            or summary["protection"]["changed"] or summary["protection"]["frozen_sha256_changed"]):
        raise ValueError("Origin is not the authorized 19-trade-only development stop")


def prepare_protocol() -> dict:
    parent = json.loads((PARENT / "protocol.json").read_bytes())
    if recent.prepare_protocol() != parent:
        raise ValueError("Frozen strategy, input or parent evidence changed")
    old = PARENT / "run_01"
    summary = json.loads((old / "summary.json").read_bytes())
    ledger = [json.loads(line) for line in (old / "attempts.jsonl").read_text().splitlines()]
    development = json.loads((old / "development.json").read_bytes())
    validate_origin(summary, ledger, development)
    if development["rules"] != parent["rules"]:
        raise ValueError("Development strategy evidence changed")
    evidence = [PARENT / name for name in ("PROTOCOL.md", "protocol.json", "FINDINGS.md")]
    for folder in ("verification", "run_01"):
        evidence.extend(p for p in (PARENT / folder).rglob("*") if p.is_file())
    old_hashes = parent["parent_sha256"] | parent["code_sha256"]
    old_hashes.update({str(p.relative_to(ROOT)): daily.digest(p) for p in evidence})
    hashes = {p: daily.digest(ROOT / p) for p in FILES}
    verification = STUDY / "verification/checks.json"
    if verification.exists() and json.loads(verification.read_bytes())["tested_code_sha256"] != hashes:
        raise ValueError("Continuation source changed after verification")
    return {"schema": "monthly_recent_entry_continuation_v1",
            "authorization": "accept_only_observed_development_19_completed_trades_continue_remaining_two_slots",
            "post_result_exception": True, "development_original_gate": summary["gates"]["development"],
            "accepted_development_completed_trades": 19, "global_minimum_completed_trades": 20,
            "rules": parent["rules"], "gates": parent["gates"], "periods": parent["periods"],
            "input_sha256": parent["input_sha256"], "selected": parent["selected"],
            "event_audit_sha256": parent["event_audit_sha256"], "baseline_paths": parent["baseline_paths"],
            "versions": parent["versions"], "strategy_changed": False,
            "parent_sha256": old_hashes, "code_sha256": hashes,
            "verification_sha256": daily.digest(verification) if verification.exists() else None,
            "previous_completed_starts": 1, "remaining_actual_slots": [2, 3], "actual_start_cap": 3,
            "prior_monthly_actual_starts": 6, "monthly_series_start_cap": 9,
            "budget": parent["budget"] | {"remaining_backtests": 2},
            "stop_on_failed_gate_or_exception": True, "read_2025_prices": False,
            "network_calls": 0, "llm_calls": 0, "parameter_search": False, "production_changed": False,
            "independent_out_of_sample": False}


def evaluate_stages(run_case: Callable) -> dict:
    results, gates = {}, {}
    for name, cost in CASES:
        try:
            results[name] = run_case(name, cost)
        except Exception as exc:
            return {"status": "stopped_execution_error", "failed_stage": name,
                    "error": type(exc).__name__ + ": " + str(exc), "results": results, "gates": gates}
        gates[name] = daily.acceptance(results[name], stress=cost == 2)
        if not gates[name]["passed"]:
            return {"status": "not_adopted_" + name + "_failed", "results": results, "gates": gates}
    return {"status": "authorized_continuation_passed_historical_only", "results": results, "gates": gates}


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
    with tempfile.TemporaryDirectory(prefix="recent-continue-bytecode-") as cache:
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
    with Budget() as budget, (output / "attempts.jsonl").open("x", encoding="utf-8") as ledger:
        def run_case(name: str, cost: int) -> dict:
            if not 1 <= budget.count < 3 or (name, cost) != CASES[budget.count - 1]:
                raise ValueError("Unapproved continuation slot or exhausted budget")
            slot = budget.count + 1
            ledger.write(json.dumps({"new_slot": slot, "monthly_series_slot": 6 + slot, "name": name,
                                     "stage": "exploration", "cost_multiplier": cost, "event": "started"}) + "\n")
            ledger.flush()
            try:
                budget.begin()
                started = time.monotonic()
                frames, events, endings, days, benchmark = load_prefix(ROOT, protocol, "exploration")
                result = run_monthly_recent_entry(frames, events, endings, days,
                                                 start=protocol["periods"]["exploration"][0],
                                                 end=protocol["periods"]["exploration"][1],
                                                 cost_multiplier=cost, check_budget=budget.check)
                reconciled = reconcile_recent_entry(result, events, frames, endings)
                baseline = json.loads((ROOT / protocol["baseline_paths"]["exploration"]).read_bytes())
                comparisons[name] = recent.compare(result, baseline)
                details[name] = monthly.base.diagnostics(result, benchmark)
                budget.check()
                writer.write_new(output / (name + ".json"), result)
                timings[name] = {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": monthly.base.rss_mib(),
                                 "reconciliation": reconciled}
                ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "completed"}) + "\n")
                ledger.flush()
                print(json.dumps({"completed": name, "actual_slot": slot, "performance": result["performance"]}), flush=True)
                budget.deadline = None
                return result
            except Exception as exc:
                ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "failed",
                                         "error": type(exc).__name__ + ": " + str(exc)}) + "\n")
                ledger.flush()
                raise
        outcome = evaluate_stages(run_case)
    return outcome, comparisons, timings, details, budget.count


def report(outcome: dict, summary: dict, comparisons: dict, details: dict, development: dict) -> str:
    def fmt(value, spec=".2%"):
        return "未知" if value is None else format(value, spec)
    p = development["performance"]
    lines = ["# 最近21日入场过滤：用户授权剩余两段", "", f"状态：`{outcome['status']}`。", "",
             "首段仅19笔完成周期，不满足原20笔门槛；用户事后接受这一次不足并授权继续。",
             "旧记录不改，不能称为原三段门槛全部通过；后段最低完成周期仍为20笔。", "",
             "| 阶段 | 版本 | 累计净收益 | 最大回撤 | 买入/完成 | 费用/滑点元 |",
             "| --- | --- | ---: | ---: | ---: | ---: |",
             f"| 2021-2022（仅读归档，例外接受） | recent_entry | {fmt(p['total_return'])} | {fmt(p['max_drawdown'])} | "
             f"{development['counts']['buy_fills']}/{development['counts']['round_trips']} | {development['fees']:.2f}/{development['modeled_slippage']:.2f} |"]
    for name, _ in CASES:
        if name not in comparisons:
            lines.append(f"| {name} | 未启动/未成功产出 | - | - | - | - |")
            continue
        for version, s in comparisons[name]["summaries"].items():
            p = s["performance"] or {}
            lines.append(f"| {name} | {version} | {fmt(p.get('total_return'))} | {fmt(p.get('max_drawdown'))} | "
                         f"{s['buy_fills']}/{s['completed_trades']} | {s['fees']:.2f}/{s['slippage']:.2f} |")
    lines += ["", "2023-2024基础成本须净收益>0、回撤<=25%、完成周期>=20、无未知估值；",
              "通过后才运行双倍费用、10bp滑点压力场景，压力段须净收益>0且无未知估值。任何失败/异常即停止。",
              "两段独立初始10万元，不承接首段账户。daily_exit是原每日退出归档，recent_entry是本候选。",
              "原每日退出无同成本压力归档，不额外重跑补齐，不做伪同口径对照。"]
    for name, r in outcome["results"].items():
        lines += ["", "## " + name, "", "```json", json.dumps(
            {"performance": r["performance"], "counts": r["counts"], "diagnostics": details[name],
             "gate": outcome["gates"].get(name), "open_cycles": r["open_cycles"],
             "filter_checks": r["entry_checks"], "entry_matches": comparisons[name].get("top_contributor_entry_matches")},
            ensure_ascii=False, indent=2), "```"]
    lines += ["", "## 边界与执行", "",
              "- 策略、参数、后段门槛、风控及账务不变。旧首段和旧基线均未重新回测。",
              "- 原首段门槛未过的记录永久保留，本次是看到结果后的例外授权，不是预先全部通过。",
              "- 每个账户独立，不拼接净值；2020-2024已反复使用，不是独立样本外证明。",
              "- 费用和模型滑点已入净收益，期末持仓只按原估值，不算完成交易。",
              "- 股票池时点性、公司行动来源和日线执行假设限制保留；不保证未来盈利。",
              "- 不调用AI、不读取2025、不扩大采集、不搜索参数、不切换生产或实盘。",
              "- 非强制format/mypy和实机UI未验收；图表仅检查结构和数据，未做浏览器视觉验收。",
              "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```"]
    if outcome.get("error"):
        lines += ["", "工程异常：" + outcome["error"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    frozen, output = STUDY / "protocol.json", STUDY / "run_01"
    if (args.prepare and frozen.exists()) or (not args.prepare and not args.verify and output.exists()):
        parser.error("No overwrite, budget reset or automatic retry")
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = monthly.module("recent_continue_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = monthly.module("recent_continue_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    with tempfile.TemporaryDirectory(prefix="qtrade-recent-continue-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        if args.verify:
            sys.exit(0 if monthly.checks_passed(verify(writer)) else 1)
        if not monthly.checks_passed(json.loads((STUDY / "verification/checks.json").read_bytes())):
            raise ValueError("Continuation verification did not pass")
        protocol = prepare_protocol()
        if args.prepare:
            writer.write_new(frozen, protocol)
            print(json.dumps({"prepared": str(frozen), "prices_decoded": 0, "remaining_actual_slots": [2, 3]}))
            return
        if protocol != json.loads(frozen.read_bytes()):
            raise ValueError("Frozen continuation changed")
        before, started = daily.protected_snapshot(), time.monotonic()
        import pytest
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *recent.TESTS,
                          "tests/test_monthly_recent_entry_continuation.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Pre-run tests failed; no cohort evaluations started")
        outcome, comparisons, timings, details, used = run_cases(protocol, output, writer)
        chart = monthly.chart(outcome["results"], output / "EQUITY.html") if outcome["results"] else None
        changed = daily.protection_changes(before)
        drifted = [p for p, h in (protocol["parent_sha256"] | protocol["code_sha256"]).items()
                   if daily.digest(ROOT / p) != h]
        summary = {"status": outcome["status"], "continuation_starts": used - 1,
                   "new_backtests_used": used, "new_backtests_max": 3, "monthly_series_total": 6 + used,
                   "development_original_gate": protocol["development_original_gate"], "post_result_exception": True,
                   "accepted_development_completed_trades": 19, "global_minimum_completed_trades": 20,
                   "development_rerun": False, "baseline_backtests_rerun": 0, "strategy_changed": False,
                   "tests": vars(gate), "gates": outcome["gates"], "per_case": timings,
                   "read_2025_prices": False, "llm_calls": 0, "network_calls": 0, "parameter_search": False,
                   "production_changed": False,
                   "protection": {"checked": len(before), "changed": changed, "frozen_sha256_changed": drifted,
                                  "other_data_check": "stat_only_no_sealed_price_reads"},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": monthly.base.rss_mib(),
                                   "workers": 1, "numeric_threads": 1}, "chart": chart}
        for name, value in (("summary.json", summary), ("comparison.json", comparisons), ("diagnostics.json", details)):
            writer.write_new(output / name, value)
        development = json.loads((PARENT / "run_01/development.json").read_bytes())
        with (output / "REPORT.md").open("x", encoding="utf-8") as f:
            f.write(report(outcome, summary, comparisons, details, development))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if changed or drifted or outcome["status"] == "stopped_execution_error":
            sys.exit(1)


if __name__ == "__main__":
    main()
