#!/usr/bin/env python3
"""One daily exit-review candidate; at most three NEW gated offline backtests."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/monthly_daily_exit_v1"
OLD = ROOT / "research/monthly_momentum_v1"
FILES = ["src/qtrade/backtest/monthly_daily_exit.py", "scripts/run_monthly_daily_exit.py",
         "tests/test_monthly_daily_exit.py", "tests/test_monthly_daily_exit_runner.py",
         "research/monthly_daily_exit_v1/PROTOCOL.md"]
TESTS = ["tests/test_monthly_daily_exit.py", "tests/test_monthly_daily_exit_runner.py",
         "tests/test_monthly_momentum.py", "tests/test_fixed_momentum.py", "tests/test_cohort_accounting.py"]
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True


def module(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


monthly = module("daily_exit_original_monthly_runner", ROOT / "scripts/run_monthly_momentum.py")
PERIODS = monthly.PERIODS
Budget = monthly.Budget
GATES = {"net_return_above": 0., "max_drawdown_absolute": .25, "minimum_completed_trades": 20,
         "stress_net_return_above": 0., "unknown_valuation_disqualifies": True}


def digest(path: Path) -> str:
    if path.is_symlink() or path.stat().st_size > 32 * 1024**2:
        raise ValueError("Unexpected fingerprint path/size")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_snapshot() -> dict:
    """Metadata only: do not open sealed market files just to protect them."""
    paths = [ROOT / "AGENTS.md", ROOT / "README.md", ROOT / "pyproject.toml"]
    for directory in ("src", "tests", "scripts", "research", "data", "config", "logs"):
        paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {str(p.relative_to(ROOT)): (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) for p in paths}


def protection_changes(before: dict) -> list[str]:
    after = protected_snapshot()
    return [p for p, stamp in before.items() if after.get(p) != stamp]


def prepare_protocol() -> dict:
    from qtrade.backtest.monthly_daily_exit import RULES

    original = json.loads((OLD / "protocol.json").read_bytes())
    if monthly.prepare_protocol() != original:
        raise ValueError("Original monthly protocol/source/input drifted")
    ledger = []
    for path in (OLD / "run_01/attempts.jsonl", OLD / "continuation_01/run_01/attempts.jsonl"):
        ledger += [json.loads(line) for line in path.read_text().splitlines()]
    for event in ("started", "completed"):
        if [r["slot"] for r in ledger if r["event"] == event] != [1, 2, 3]:
            raise ValueError("Original monthly budget evidence changed")
    baseline = {"development": OLD / "run_01/development.json",
                "exploration": OLD / "continuation_01/run_01/exploration.json",
                "exploration_stress": OLD / "continuation_01/run_01/exploration_stress.json"}
    paths = [OLD / "protocol.json", OLD / "run_01/attempts.jsonl", OLD / "run_01/summary.json",
             OLD / "continuation_01/protocol.json", OLD / "continuation_01/run_01/attempts.jsonl",
             OLD / "continuation_01/run_01/summary.json", *baseline.values()]
    hashes = {p: digest(ROOT / p) for p in FILES}
    verification = STUDY / "verification/checks.json"
    if verification.exists() and json.loads(verification.read_bytes())["tested_code_sha256"] != hashes:
        raise ValueError("New source changed after verification")
    return {"schema": "monthly_daily_exit_v1", "candidate_count": 1,
            "only_strategy_change": "monthly_to_daily_close_exit_rank_review", "rules": RULES, "gates": GATES,
            "periods": PERIODS, "warmup_start": "2020-01-02",
            "input_sha256": original["input_sha256"], "selected": original["selected"],
            "event_audit_sha256": original["event_audit_sha256"],
            "baseline_paths": {k: str(v.relative_to(ROOT)) for k, v in baseline.items()},
            "baseline_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
            "code_sha256": hashes, "original_code_sha256": original["code_sha256"],
            "verification_sha256": digest(verification) if verification.exists() else None,
            "prior_monthly_backtests": 3, "new_backtests_max": 3, "monthly_series_cumulative_max": 6,
            "budget": original["budget"], "versions": original["versions"],
            "read_2025_prices": False, "network_calls": 0, "llm_calls": 0, "parameter_search": False,
            "independent_out_of_sample": False, "production_changed": False}


def acceptance(result: dict, *, stress: bool = False) -> dict:
    p = result.get("performance")
    known = (result.get("first_unknown_valuation_date") is None and isinstance(p, dict)
             and all(isinstance(p.get(k), (int, float)) and math.isfinite(p[k])
                     for k in ("total_return", "max_drawdown")))
    checks = {"known_valuation": known, "positive_net_return": known and p["total_return"] > 1e-12}
    if not stress:
        checks.update(drawdown_within_25pct=known and abs(p["max_drawdown"]) <= .25 + 1e-12,
                      completed_trades_at_least_20=result["counts"]["round_trips"] >= 20)
    return {"passed": all(checks.values()), "checks": checks, "failed": [k for k, v in checks.items() if not v]}


def evaluate_stages(run_case: Callable) -> dict:
    results, gates = {}, {}
    for name, stage, cost in (("development", "development", 1), ("exploration", "exploration", 1),
                              ("exploration_stress", "exploration", 2)):
        try:
            results[name] = run_case(name, stage, cost)
        except Exception as exc:
            return {"status": "stopped_execution_error", "failed_stage": name,
                    "error": type(exc).__name__ + ": " + str(exc), "results": results, "gates": gates}
        gates[name] = acceptance(results[name], stress=cost == 2)
        if not gates[name]["passed"]:
            return {"status": "not_adopted_" + name + "_failed", "results": results, "gates": gates}
    return {"status": "historical_candidate_only_not_live_or_holdout_approved", "results": results, "gates": gates}


def stock_contributions(r: dict) -> dict:
    """Bookkeeping of frozen fills/marks, not a simulated alternative portfolio."""
    amounts = defaultdict(lambda: D(0))
    closed = defaultdict(lambda: D(0))
    for j in r["journal"]:
        if j["kind"] == "fill":
            amounts[j["code"]] += (-D(j["notional"]) if j["side"] == "buy" else D(j["notional"])) - D(j["fee"])
        elif j["kind"] == "ex_entitlement":
            amounts[j["code"]] += D(j["cash_receivable"]) - D(j["tax_reserve"])
    for p in r["final_account"]["positions"]:
        if p["value"] is None:
            raise ValueError("Unknown final mark")
        amounts[p["code"]] += D(str(p["value"]))
    for c in r["completed_cycles"]:
        closed[c["code"]] += D(c["sells"]) + D(c["dividends"]) - D(c["buys"]) - D(c["tax_reserve"])
    if abs(sum(amounts.values()) - D(str(r["performance"]["final_equity"])) + D(str(r["performance"]["initial_equity"]))) > D(".000001"):
        raise ValueError("Stock contributions do not reconcile")
    return {c: {"net": float(v), "closed": float(closed[c]), "open": float(v - closed[c])}
            for c, v in amounts.items()}


def compare(result: dict, baseline: dict) -> dict:
    if result["period"] != baseline["period"] or result["cost_multiplier"] != baseline["cost_multiplier"]:
        raise ValueError("Cannot compare different period/cost conventions")
    old_reviews = {r["date"]: r for r in baseline["month_reviews"]}
    if set(old_reviews) != {r["date"] for r in result["month_reviews"]}:
        raise ValueError("Month-end calendar changed")
    for r in result["month_reviews"]:
        archived = old_reviews[r["date"]]
        # JSON stores tuple pairs as lists; preserve values and rank order, not container type.
        if ([list(pair) for pair in r["selected"]] != [list(pair) for pair in archived["selected"]]
                or any(r[k] != archived[k] for k in ("scores", "eligible_count", "unavailable"))):
            raise ValueError("Original monthly signal/selection changed")
    summaries = {"monthly": monthly.prior.trade_summary(baseline), "daily_exit": monthly.prior.trade_summary(result)}
    for s in summaries.values():
        s["exit_intent_created_on_buy_day"] = s.pop("MA_exit_created_on_buy_day")
    if result["performance"] is None or result["first_unknown_valuation_date"]:
        return {"summaries": summaries, "contributions": None, "month_end_signals_identical": True}
    a, b = stock_contributions(baseline), stock_contributions(result)
    top = sorted((c for c in a if a[c]["net"] > 0), key=lambda c: (-a[c]["net"], c))[:3]
    zero = {"net": 0., "closed": 0., "open": 0.}
    contributions = {c: {"monthly": a.get(c, zero), "daily_exit": b.get(c, zero)} for c in sorted(set(a) | set(b))}
    def closed_pnl(c):
        return float(D(c["sells"]) + D(c["dividends"]) - D(c["buys"]) - D(c["tax_reserve"]))
    matches = []
    for old_buy in (j for j in baseline["journal"] if j["kind"] == "fill" and j["side"] == "buy" and j["code"] in top):
        code, opened = old_buy["code"], old_buy["date"]
        old_c = next((c for c in baseline["completed_cycles"] if (c["code"], c["opened"]) == (code, opened)), None)
        new_c = next((c for c in result["completed_cycles"] if (c["code"], c["opened"]) == (code, opened)), None)
        same_entry = any(j["kind"] == "fill" and j["side"] == "buy" and (j["code"], j["date"]) == (code, opened) for j in result["journal"])
        matches.append({"code": code, "opened": opened, "same_entry_date": same_entry,
                        "monthly_closed": old_c["closed"] if old_c else None,
                        "daily_exit_closed": new_c["closed"] if new_c else None,
                        "monthly_completed_pnl": closed_pnl(old_c) if old_c else None,
                        "daily_exit_completed_pnl": closed_pnl(new_c) if new_c else None})
    return {"summaries": summaries, "contributions": contributions, "baseline_top_three_positive_symbols": top,
            "top_contributor_entry_matches": matches, "month_end_signals_identical": True,
            "baseline_rerun": False, "same_entry_not_equal_size_or_counterfactual_pnl": True}


def verify(guard, writer) -> dict:
    import pytest

    directory = STUDY / "verification"
    if directory.exists():
        raise ValueError("Verification already recorded")
    before, start, output = protected_snapshot(), time.monotonic(), io.StringIO()
    gate = writer.TestGate()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        rc = pytest.main(["-q", "-p", "no:cacheprovider"], plugins=[gate])
    lint = subprocess.run([str(ROOT / ".venv/bin/ruff"), "check", ".", "--no-cache"], cwd=ROOT,
                          capture_output=True, text=True, timeout=120, check=False)
    with tempfile.TemporaryDirectory(prefix="daily-exit-bytecode-") as cache:
        compiled = subprocess.run([sys.executable, "-m", "compileall", "-q", "src/qtrade", "tests",
                                   "scripts/run_monthly_daily_exit.py"], cwd=ROOT,
                                  env=os.environ | {"PYTHONPYCACHEPREFIX": cache},
                                  capture_output=True, text=True, timeout=120, check=False)
    checks = {"tests": vars(gate), "pytest_exit_code": int(rc), "ruff_exit_code": lint.returncode,
              "compile_exit_code": compiled.returncode,
              "protection": {"checked": len(before), "changed": protection_changes(before), "method": "metadata_only"},
              "tested_code_sha256": prepare_protocol()["code_sha256"],
              "measurement": {"seconds": round(time.monotonic() - start, 3), "peak_rss_mib": monthly.base.rss_mib()},
              "real_cohort_backtests_started": 0, "llm_calls": 0, "network_calls": 0,
              "not_run": {"format_mypy": "non_gating", "live_ui": "offline_research_only"}}
    directory.mkdir(exist_ok=False)
    for filename, content in (("pytest.log", output.getvalue()), ("ruff.log", lint.stdout + lint.stderr),
                              ("compile.log", compiled.stdout + compiled.stderr)):
        with (directory / filename).open("x", encoding="utf-8") as f:
            f.write(content)
    writer.write_new(directory / "checks.json", checks)
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    return checks


def report(outcome: dict, summary: dict, comparisons: dict, details: dict) -> str:
    def fmt(value, spec=".2%"):
        return "未知" if value is None else format(value, spec)

    lines = ["# 月末买入、每日退出复核：有限实验结果", "", f"状态：`{outcome['status']}`。", "",
             "只改变退出排名复核频率。月末买入、原长动量评分、仓位、风险、成交、费用和重试规则均保留。",
             "原版本仅读归档，不重跑。两段独立初始化，不拼接净值；2020-2024不是全新样本外。", "",
             "| 阶段 | 版本 | 净收益 | 最大回撤 | 买入/完成 | 次日退出 | 平均持有日 | 费用/滑点元 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("development", "exploration", "exploration_stress"):
        if name not in comparisons:
            lines.append(f"| {name} | 未运行/未成功产出 | - | - | - | - | - | - |")
            continue
        for version, s in comparisons[name]["summaries"].items():
            p = s["performance"] or {}
            lines.append(f"| {name} | {version} | {fmt(p.get('total_return'))} | {fmt(p.get('max_drawdown'))} | "
                         f"{s['buy_fills']}/{s['completed_trades']} | {s['next_session_exits']} | "
                         f"{fmt(s['mean_completed_holding_sessions'], '.2f')} | {s['fees']:.2f}/{s['slippage']:.2f} |")
    lines += ["", "门槛：前两段扣费正收益、最大回撤<=25%、至少20笔完成交易、无未知估值。",
              "压力场景须扣费正收益、无未知估值。失败立即停止；不追加候选。",
              "", "## 各阶段门槛", "", "```json", json.dumps(outcome["gates"], ensure_ascii=False, indent=2), "```"]
    for name, result in outcome["results"].items():
        pair = comparisons.get(name, {})
        lines += ["", f"## {name}完整指标与原大赢家", "", "```json",
                  json.dumps({"performance": result["performance"], "counts": result["counts"], "diagnostics": details.get(name),
                              "baseline_top_three": {c: pair["contributions"][c] for c in pair.get("baseline_top_three_positive_symbols", [])},
                              "entry_matches": pair.get("top_contributor_entry_matches"),
                              "open_cycles": result["open_cycles"], "final_account": result["final_account"]}, ensure_ascii=False, indent=2), "```"]
    lines += ["", "## 边界与交付", "",
              "- comparison.json包含同口径指标、全部股票净贡献与原前三大正贡献股票的入场匹配记录。",
              "- 同日买入不保证股数相同；股数、现金和后续路径可能变化，贡献差不是单笔提前退出的纯因果效应。",
              "- 期末未完周期按原估值保留，不虚构平仓。费用和模型滑点已计入收益，不重复扣减。",
              "- 可能发生买入后次日退出：月末收盘后排名改变，仍按原T+1处理，不暗加最短持有期。",
              "- 未知估值不参与有效绩效；股票池时点性、次级公司行动来源、日线成交假设限制仍保留。",
              "- 原基准价格指数不含分红和成本，未匹配仓位，不据此宣称可投资Alpha。",
              "- 本轮不运行2025、不采集、不调用AI、不搜索、不部署生产或实盘；失败不加跑未启动阶段。",
              "- 非门禁format/mypy及在线UI检查未运行；图表仅核对结构和数据，未做浏览器视觉验收。",
              "", "## 执行记录", "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```"]
    if outcome.get("error"):
        lines += ["", "执行异常：" + outcome["error"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    frozen, output = STUDY / "protocol.json", STUDY / "run_01"
    if (args.prepare and frozen.exists()) or (not args.prepare and not args.verify and output.exists()):
        parser.error("No overwrite, budget reset, or implicit retry")
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = monthly.module("daily_exit_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = monthly.module("daily_exit_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    with tempfile.TemporaryDirectory(prefix="qtrade-daily-exit-") as temp:
        # Isolate BEFORE protocol imports can initialize qtrade logging/settings.
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        if args.verify:
            sys.exit(0 if monthly.checks_passed(verify(guard, writer)) else 1)
        if not monthly.checks_passed(json.loads((STUDY / "verification/checks.json").read_bytes())):
            raise ValueError("Pre-freeze verification did not pass")
        protocol = prepare_protocol()
        if args.prepare:
            writer.write_new(frozen, protocol)
            print(json.dumps({"prepared": str(frozen), "prices_decoded": 0, "max_new_runs": 3}))
            return
        if protocol != json.loads(frozen.read_bytes()):
            raise ValueError("Frozen daily-exit protocol drifted")
        before, started = protected_snapshot(), time.monotonic()
        import pytest

        from qtrade.backtest.monthly_daily_exit import reconcile_daily_exit, run_monthly_daily_exit
        from qtrade.data.research_smc_search_inputs import load_prefix

        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *TESTS], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Pre-run tests failed; no cohort backtests started")
        output.mkdir(exist_ok=False)
        comparisons, timings, details = {}, {}, {}
        with Budget() as budget, (output / "attempts.jsonl").open("x", encoding="utf-8") as ledger:
            def run_case(name: str, stage: str, cost: int) -> dict:
                if stage not in PERIODS or budget.count >= 3:
                    raise ValueError("Unapproved window or exhausted budget")
                slot = budget.count + 1
                ledger.write(json.dumps({"new_slot": slot, "monthly_series_slot": 3 + slot, "name": name,
                                         "stage": stage, "cost_multiplier": cost, "event": "started"}) + "\n")
                ledger.flush()
                try:
                    budget.begin()
                    t = time.monotonic()
                    frames, events, endings, days, benchmark = load_prefix(ROOT, protocol, stage)
                    r = run_monthly_daily_exit(frames, events, endings, days, start=PERIODS[stage][0],
                                               end=PERIODS[stage][1], cost_multiplier=cost, check_budget=budget.check)
                    reconciled = reconcile_daily_exit(r, events, frames, endings)
                    baseline = json.loads((ROOT / protocol["baseline_paths"][name]).read_bytes())
                    comparisons[name] = compare(r, baseline)
                    details[name] = monthly.base.diagnostics(r, benchmark)
                    budget.check()
                    writer.write_new(output / (name + ".json"), r)
                    timings[name] = {"seconds": round(time.monotonic() - t, 3), "peak_rss_mib": monthly.base.rss_mib(),
                                     "reconciliation": reconciled}
                    ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "completed"}) + "\n")
                    ledger.flush()
                    print(json.dumps({"completed": name, "new_slot": slot, "performance": r["performance"]}), flush=True)
                    budget.deadline = None
                    return r
                except Exception as exc:
                    ledger.write(json.dumps({"new_slot": slot, "name": name, "event": "failed",
                                             "error": type(exc).__name__ + ": " + str(exc)}) + "\n")
                    ledger.flush()
                    raise
            outcome = evaluate_stages(run_case)
        chart = monthly.chart(outcome["results"], output / "EQUITY.html") if outcome["results"] else None
        changed = protection_changes(before)
        frozen_changed = [p for p, h in (protocol["baseline_sha256"] | protocol["code_sha256"] | protocol["original_code_sha256"]).items()
                          if digest(ROOT / p) != h]
        summary = {"status": outcome["status"], "new_backtests_used": budget.count, "new_backtests_max": 3,
                   "prior_monthly_backtests": 3, "monthly_series_total": 3 + budget.count,
                   "tests": vars(gate), "gates": outcome["gates"], "per_case": timings,
                   "baseline_backtests_rerun": 0, "read_2025_prices": False, "llm_calls": 0, "network_calls": 0,
                   "parameter_search": False, "production_changed": False,
                   "protection": {"checked": len(before), "changed": changed, "frozen_sha256_changed": frozen_changed,
                                  "other_data_check": "stat_only_no_sealed_price_reads"},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": monthly.base.rss_mib(),
                                   "workers": 1, "numeric_threads": 1}, "chart": chart}
        for filename, value in (("summary.json", summary), ("comparison.json", comparisons), ("diagnostics.json", details)):
            writer.write_new(output / filename, value)
        with (output / "REPORT.md").open("x", encoding="utf-8") as f:
            f.write(report(outcome, summary, comparisons, details))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if changed or frozen_changed or outcome["status"] == "stopped_execution_error":
            sys.exit(1)


if __name__ == "__main__":
    main()
