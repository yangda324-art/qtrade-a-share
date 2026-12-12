#!/usr/bin/env python3
"""User-authorized supplementary monthly observations, slots two and three only."""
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
STUDY = ROOT / "research/monthly_momentum_v1/continuation_01"
FILES = ["scripts/continue_monthly_momentum.py", "tests/test_monthly_momentum_continuation.py",
         "research/monthly_momentum_v1/continuation_01/AMENDMENT.md"]
spec = importlib.util.spec_from_file_location("continued_monthly_origin", ROOT / "scripts/run_monthly_momentum.py")
monthly = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monthly)


class Budget(monthly.Budget):
    def __init__(self) -> None:
        super().__init__()
        self.count = 1  # Persisted development evaluation has already consumed slot one.


def validate_origin(summary: dict, ledger: list[dict]) -> None:
    if (summary["backtests_used"] != 1 or summary["status"] != "not_adopted_development_failed"
            or summary["gates"]["development"]["failed"] != ["drawdown_within_15pct"]
            or ledger != [{"slot": 1, "name": "development", "stage": "development", "cost_multiplier": 1,
                           "event": "started"}, {"slot": 1, "name": "development", "event": "completed"}]):
        raise ValueError("Origin is not the one-run drawdown-only stop authorized by the user")


def prepare_protocol() -> dict:
    from qtrade.data.research_smc_inputs import file_hash

    path = monthly.STUDY / "protocol.json"
    original = json.loads(path.read_bytes())
    if monthly.prepare_protocol() != original:
        raise ValueError("Original frozen monthly strategy/data changed")
    old_run = monthly.STUDY / "run_01"
    summary = json.loads((old_run / "summary.json").read_bytes())
    ledger = [json.loads(s) for s in (old_run / "attempts.jsonl").read_text().splitlines()]
    validate_origin(summary, ledger)
    hashes = {p: file_hash(ROOT / p) for p in FILES}
    verification = STUDY / "verification_02/checks.json"
    if verification.exists() and json.loads(verification.read_bytes())["tested_code_sha256"] != hashes:
        raise ValueError("Continuation code changed after verification")
    return {"schema": "monthly_momentum_continuation_v1", "parent_protocol_sha256": file_hash(path),
            "development_archive_sha256": {p: file_hash(old_run / p) for p in
                                           ("summary.json", "attempts.jsonl", "development.json")},
            "code_sha256": hashes, "verification_sha256": file_hash(verification) if verification.exists() else None,
            "authorization": "user_accepted_observed_development_drawdown_and_requested_remaining_observations",
            "accepted_development_drawdown": .23922113665580844, "new_universal_drawdown_limit": None,
            "strategy_changed": False, "original_gates_preserved": original["gates"],
            "stop_on_unknown_or_execution_error": True, "stop_on_original_financial_gate": False,
            "previous_backtests": 1, "remaining_slots": [2, 3], "cumulative_max_backtests": 3,
            "period": original["periods"]["exploration"], "cost_multipliers": [1, 2],
            "budget": original["budget"], "read_2025_prices": False,
            "network_calls": 0, "llm_calls": 0, "parameter_search": False}


def evaluate_stages(run_case: Callable) -> dict:
    from qtrade.backtest.momentum_accounting import acceptance

    results, gates = {}, {}
    for name, multiplier in (("exploration", 1), ("exploration_stress", 2)):
        try:
            results[name] = run_case(name, multiplier)
        except Exception as exc:
            return {"status": "stopped_execution_error", "error": type(exc).__name__ + ": " + str(exc),
                    "results": results, "gates": gates}
        gates[name] = acceptance(results[name], stress=multiplier == 2)
        if not gates[name]["checks"]["known_valuation"]:
            return {"status": "stopped_unknown_valuation", "results": results, "gates": gates}
    return {"status": "supplementary_observations_completed_not_live_approved", "results": results, "gates": gates}


def report(outcome: dict, summary: dict, details: dict, comparison: dict) -> str:
    lines = ["# 月度动量：用户授权的后续两项验证", "",
             "开发段回撤23.92%原本不满足15%门槛；用户在看到结果后接受该次回撤并要求继续。",
             "旧报告不改，策略和交易风控不改；此授权不是原门槛通过，也没有设定新的统一回撤上限。",
             "基础及压力场景独立初始10万元，均为2023-2024连续账户，不与2021-2022拼接。",
             "状态：`" + outcome["status"] + "`。", "",
             "| 场景 | 净收益 | 最大回撤 | 完成交易 | 费用 / 滑点元 | 期末资产 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in ("exploration", "exploration_stress"):
        r = outcome["results"].get(name)
        if r is None or r["performance"] is None:
            lines.append(f"| {name} | 未运行或估值不明 | - | - | - | - |")
            continue
        p = r["performance"]
        lines.append(f"| {name} | {p['total_return']:.3%} | {p['max_drawdown']:.3%} | {p['n_trades']} | "
                     f"{r['fees']:.2f} / {r['modeled_slippage']:.2f} | {p['final_equity']:.2f} |")
    lines += ["", "费用和滑点已进入净收益；压力场景重新成交，不是事后扣费。未完周期按期末估值，不假造卖出。",
              "", "## 原门槛仍如实记录", "", "```json", json.dumps(outcome["gates"], ensure_ascii=False, indent=2), "```"]
    if outcome.get("error"):
        lines += ["", "执行错误：" + outcome["error"]]
    for name, r in outcome["results"].items():
        p = r["performance"]
        closed = sum(r["completed_trade_pnls"])
        lines += ["", "## " + name, "", "```json",
                  json.dumps({"metrics": p, "diagnostics": details[name], "counts": r["counts"],
                              "closed_net_pnl": closed,
                              "open_cycles_and_related_entitlements_contribution":
                                  p["final_equity"] - 100000 - closed if p else None,
                              "open_cycles": r["open_cycles"], "final_account": r["final_account"]},
                             ensure_ascii=False, indent=2), "```"]
    lines += ["", "## 同区间归档对照", "", "```json", json.dumps(comparison, ensure_ascii=False, indent=2), "```",
              "旧基线仅读取归档，没有重跑；不拿不同区间的累计收益直接比较。",
              "", "## 边界与资源", "",
              "- 只消耗余下编号2、3，不改变策略、仓位、过滤、原门槛或参数；不读2025、不采集、不调用AI。",
              "- 2020-2024已用于研究，本次不是独立样本外；股票池时点性、公司行动来源、日线成交限制保留。",
              "- 指数只是未含分红/成本且未匹配仓位的价格参照，不作为可投资Alpha证明。",
              "- 风险接受是在看到开发结果后提出，不能改写成预先满足原验收；不自动切换生产或实盘。",
              "- 不论结果如何，不追加参数搜索或第4次回测。未知估值/执行错误仍阻断后续。",
              "- 完整流水在同名JSON；EQUITY.html仅画本次两个账户，不拼接开发段。",
              "- 验证详见 ../verification_02/checks.json；首次日志隔离异常保留在verification，不改写。",
              "- 未做非门禁format/mypy和在线UI验收。",
              "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    frozen, output = STUDY / "protocol.json", STUDY / "run_01"
    if (args.prepare and frozen.exists()) or (not args.prepare and output.exists()):
        parser.error("No overwrite, retry or budget reset")
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = monthly.module("continuation_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = monthly.module("continuation_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    with tempfile.TemporaryDirectory(prefix="qtrade-monthly-continue-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        if not monthly.checks_passed(json.loads((STUDY / "verification_02/checks.json").read_bytes())):
            raise ValueError("Continuation verification not passed")
        protocol = prepare_protocol()
        if args.prepare:
            writer.write_new(frozen, protocol)
            print(json.dumps({"prepared": str(frozen), "stock_prices_decoded": 0, "remaining_slots": [2, 3]}))
            return
        if protocol != json.loads(frozen.read_bytes()):
            raise ValueError("Frozen continuation drifted")
        original = json.loads((monthly.STUDY / "protocol.json").read_bytes())
        before, started = guard.protected_files(), time.monotonic()
        import pyarrow as pa
        import pytest

        from qtrade.backtest.monthly_momentum import reconcile_monthly, run_monthly_momentum
        from qtrade.data.research_smc_search_inputs import load_prefix

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *monthly.TESTS,
                          "tests/test_monthly_momentum_continuation.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Pre-run tests failed; no new evaluations started")
        output.mkdir(exist_ok=False)
        timings, details = {}, {}
        with Budget() as budget, (output / "attempts.jsonl").open("x", encoding="utf-8") as ledger:
            def run_case(name: str, multiplier: int) -> dict:
                if budget.count >= 3 or (name, multiplier) != (
                        ("exploration", 1) if budget.count == 1 else ("exploration_stress", 2)):
                    raise ValueError("Unapproved continuation slot")
                slot = budget.count + 1
                ledger.write(json.dumps({"slot": slot, "name": name, "cost_multiplier": multiplier,
                                         "event": "started"}) + "\n")
                ledger.flush()
                try:
                    budget.begin()
                    t = time.monotonic()
                    frames, events, endings, days, benchmark = load_prefix(ROOT, original, "exploration")
                    r = run_monthly_momentum(frames, events, endings, days, start=protocol["period"][0],
                                             end=protocol["period"][1], cost_multiplier=multiplier, check_budget=budget.check)
                    reconciled = reconcile_monthly(r, events, frames, endings)
                    details[name] = monthly.base.diagnostics(r, benchmark)
                    budget.check()
                    writer.write_new(output / (name + ".json"), r)
                    timings[name] = {"seconds": round(time.monotonic() - t, 3),
                                     "peak_rss_mib": round(monthly.base.rss_mib(), 3), "reconciliation": reconciled}
                    ledger.write(json.dumps({"slot": slot, "name": name, "event": "completed"}) + "\n")
                    ledger.flush()
                    print(json.dumps({"completed": name, "slot": slot, "performance": r["performance"]}), flush=True)
                    budget.deadline = None
                    return r
                except Exception as exc:
                    ledger.write(json.dumps({"slot": slot, "name": name, "event": "failed", "error": str(exc)}) + "\n")
                    ledger.flush()
                    raise

            outcome = evaluate_stages(run_case)
        comparison = monthly.comparisons(outcome)
        plotted = monthly.chart(outcome["results"], output / "EQUITY.html") if outcome["results"] else None
        changed = [p for p, h in before.items() if not (ROOT / p).is_file() or guard.digest(ROOT / p) != h]
        summary = {"status": outcome["status"], "tests": vars(gate), "new_backtests": budget.count - 1,
                   "cumulative_backtests": budget.count, "cumulative_max": 3, "development_rerun": False,
                   "original_gates": outcome["gates"], "post_result_continuation_authorization": True,
                   "new_universal_drawdown_limit": None, "per_case": timings, "chart": plotted,
                   "read_2025_prices": False, "network_calls": 0, "llm_calls": 0, "parameter_search": False,
                   "strategy_changed": False, "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3),
                                   "peak_rss_mib": round(monthly.base.rss_mib(), 3), "workers": 1, "numeric_threads": 1}}
        for name, value in (("summary.json", summary), ("diagnostics.json", details), ("comparison.json", comparison)):
            writer.write_new(output / name, value)
        with (output / "REPORT.md").open("x", encoding="utf-8") as stream:
            stream.write(report(outcome, summary, details, comparison))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if changed or outcome["status"] in {"stopped_execution_error", "stopped_unknown_valuation"}:
            sys.exit(1)


if __name__ == "__main__":
    main()
