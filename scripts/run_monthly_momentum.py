#!/usr/bin/env python3
"""One monthly candidate, offline, at most three gated cohort evaluations."""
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
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/monthly_momentum_v1"
PERIODS = {"development": ["2021-01-04", "2022-12-30"],
           "exploration": ["2023-01-03", "2024-12-31"]}
FILES = ["src/qtrade/strategies/research_monthly_momentum.py", "src/qtrade/backtest/monthly_momentum.py",
         "scripts/run_monthly_momentum.py", "tests/test_monthly_momentum.py", "tests/test_monthly_momentum_runner.py",
         "research/monthly_momentum_v1/PROTOCOL.md", "scripts/run_smc_backtest.py",
         "research/smc_data_readiness_v1/audit_inputs.py", "src/qtrade/data/research_smc_probe.py"]
TESTS = ["tests/test_monthly_momentum.py", "tests/test_monthly_momentum_runner.py",
         "tests/test_fixed_momentum.py", "tests/test_cohort_accounting.py", "tests/test_momentum_entry_guard.py"]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True


def module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


prior = module("monthly_prior_runner", "scripts/run_momentum_entry_guard.py")
Budget = prior.Budget
base = prior.base


def prepare_protocol() -> dict:
    from qtrade.backtest.momentum_accounting import GATES
    from qtrade.data.research_smc_inputs import file_hash
    from qtrade.strategies.research_monthly_momentum import RULES

    p = ROOT / "research/momentum_entry_guard_v1/protocol.json"
    old = json.loads(p.read_bytes())
    if prior.prepare_protocol() != old:
        raise ValueError("Prior rules, code, archived results or audited inputs drifted")
    parent = ROOT / "research/smc_parameter_search_v1/protocol.json"
    dataset = json.loads(parent.read_bytes())
    files = sorted(set(FILES) | set(old["code_sha256"]) | set(old["original_code_sha256"]))
    verification = STUDY / "verification/checks.json"
    hashes = {f: file_hash(ROOT / f) for f in files}
    if verification.exists() and json.loads(verification.read_bytes())["tested_code_sha256"] != hashes:
        raise ValueError("Code changed after full verification")
    return {"schema": "monthly_momentum_v1", "candidate_count": 1, "rules": RULES, "gates": GATES,
            "periods": PERIODS, "warmup_start": "2020-01-02", "input_sha256": dataset["input_sha256"],
            "selected": dataset["selected"], "event_audit_sha256": dataset["event_audit_sha256"],
            "input_protocol_sha256": file_hash(parent), "prior_protocol_sha256": file_hash(p),
            "code_sha256": hashes,
            "versions": {"python": sys.version.split()[0],
                         **{name: version(name) for name in ("numpy", "pandas", "pyarrow", "plotly", "pytest")}},
            "verification_sha256": file_hash(verification) if verification.exists() else None,
            "archive_sha256": {str(q.relative_to(ROOT)): file_hash(q) for q in (
                ROOT / "research/fixed_momentum_v1/run_01/exploration.json",
                ROOT / "research/momentum_entry_guard_v1/run_01/exploration.json")},
            "budget": {"max_backtests": 3, "max_symbols": 100, "max_rows": 150000,
                       "workers": 1, "numeric_threads": 1, "peak_rss_mib": 1024,
                       "case_seconds": 120, "batch_seconds": 600},
            "read_2025_prices": False, "independent_out_of_sample": False, "network_calls": 0,
            "llm_calls": 0, "parameter_search": False, "production_changed": False}


def evaluate_stages(run_case: Callable) -> dict:
    from qtrade.backtest.momentum_accounting import acceptance

    results, gates = {}, {}
    for name, stage, multiplier in (("development", "development", 1), ("exploration", "exploration", 1),
                                    ("exploration_stress", "exploration", 2)):
        try:
            results[name] = run_case(name, stage, multiplier)
        except Exception as exc:
            return {"status": "stopped_execution_error", "failed_stage": name,
                    "error": type(exc).__name__ + ": " + str(exc), "results": results, "gates": gates}
        gates[name] = acceptance(results[name], stress=multiplier == 2)
        if not gates[name]["passed"]:
            return {"status": "not_adopted_" + name + "_failed", "results": results, "gates": gates}
    return {"status": "historical_exploratory_candidate_only", "results": results, "gates": gates}


def verify(guard, writer) -> dict:
    """Full offline pre-freeze checks; no stock cohort evaluation."""
    import pytest

    directory = STUDY / "verification"
    if directory.exists():
        raise ValueError("Verification already recorded; no overwrite")
    before, start, output = guard.protected_files(), time.monotonic(), io.StringIO()
    gate = writer.TestGate()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        rc = pytest.main(["-q", "-p", "no:cacheprovider"], plugins=[gate])
    lint = subprocess.run([str(ROOT / ".venv/bin/ruff"), "check", ".", "--no-cache"],
                          cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
    with tempfile.TemporaryDirectory(prefix="monthly-bytecode-") as cache:
        compiled = subprocess.run([sys.executable, "-m", "compileall", "-q", "src/qtrade", "tests",
                                   "scripts/run_monthly_momentum.py"], cwd=ROOT,
                                  env=os.environ | {"PYTHONPYCACHEPREFIX": cache},
                                  capture_output=True, text=True, timeout=120, check=False)
    changed = [p for p, h in before.items() if not (ROOT / p).is_file() or guard.digest(ROOT / p) != h]
    checks = {"tests": vars(gate), "pytest_exit_code": int(rc), "ruff_exit_code": lint.returncode,
              "compile_exit_code": compiled.returncode, "protection": {"checked": len(before), "changed": changed},
              "measurement": {"seconds": round(time.monotonic() - start, 3), "peak_rss_mib": round(base.rss_mib(), 3),
                              "workers": 1, "numeric_threads": 1},
              "real_cohort_backtests_started": 0, "network_calls": 0, "llm_calls": 0,
              "tested_code_sha256": prepare_protocol()["code_sha256"],
              "not_run": {"format_mypy": "non_gating_no_format_or_type_overhaul",
                          "live_ui": "offline_research_no_UI_or_live_changes"}}
    directory.mkdir(exist_ok=False)
    for name, text in (("pytest.log", output.getvalue()), ("lint.log", lint.stdout + lint.stderr),
                       ("compile.log", compiled.stdout + compiled.stderr)):
        with (directory / name).open("x", encoding="utf-8") as stream:
            stream.write(text)
    writer.write_new(directory / "checks.json", checks)
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    return checks


def checks_passed(checks: dict) -> bool:
    return (all(checks[k] == 0 for k in ("pytest_exit_code", "ruff_exit_code", "compile_exit_code"))
            and checks["tests"]["passed"] > 0 and not checks["tests"]["failed"] and not checks["tests"]["skipped"]
            and not checks["protection"]["changed"])


def comparisons(outcome: dict) -> dict:
    if "exploration" not in outcome["results"]:
        return {"status": "not_run_after_prior_gate_failure", "same_period_comparison": None}
    paths = {"old_daily": ROOT / "research/fixed_momentum_v1/run_01/exploration.json",
             "guarded_daily": ROOT / "research/momentum_entry_guard_v1/run_01/exploration.json"}
    result = {name: prior.trade_summary(json.loads(path.read_bytes())) for name, path in paths.items()}
    result["monthly"] = prior.trade_summary(outcome["results"]["exploration"])
    for item in result.values():
        item["exit_intent_created_on_buy_day"] = item.pop("MA_exit_created_on_buy_day")
    return {"status": "same_2023_2024_period_base_costs", "same_period_comparison": result,
            "baseline_backtests_rerun": 0}


def chart(results: dict, output: Path) -> dict:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Net return", "Drawdown"))
    counts = {}
    for name, r in results.items():
        dates, returns, drawdowns, peak = [], [], [], 100000.
        unknown = False
        for s in r["daily_accounts"]:
            dates.append(s["date"])
            v = s["net_assets"]
            unknown |= v is None
            if unknown:
                returns.append(None)
                drawdowns.append(None)
            else:
                peak = max(peak, v)
                returns.append(v / 100000. - 1)
                drawdowns.append(v / peak - 1)
        counts[name] = len(dates)
        fig.add_trace(go.Scatter(x=dates, y=returns, name=name, connectgaps=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=dates, y=drawdowns, name=name, showlegend=False, connectgaps=False), row=2, col=1)
    fig.update_layout(title="Fixed monthly momentum | historical exploration, not independent OOS",
                      height=720, template="plotly_white", margin=dict(l=70, r=30, t=80, b=40))
    fig.update_yaxes(tickformat=".1%")
    html = fig.to_html(full_html=True, include_plotlyjs=True, div_id="monthly-momentum-equity",
                       config={"responsive": True, "displaylogo": False})
    if "<script src=" in html or len(html.encode()) > 32 * 1024**2:
        raise ValueError("Chart must be bounded and offline")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(html)
    return {"points_by_stage": counts, "bytes": output.stat().st_size,
            "external_scripts": False, "visual_browser_check": False,
            "segments_are_separate_accounts_not_stitched": True}


def report(outcome: dict, summary: dict, details: dict, comparison: dict) -> str:
    def fmt(v, spec=".3%"):
        return "未知" if v is None else format(v, spec)

    lines = ["# 固定月度动量：最终报告", "", "状态：`" + outcome["status"] + "`。", "",
             "一个候选，I[t-21]/I[t-252]-1，月末正分前5名，次日开盘执行，续持不加仓，月末落选退出。",
             "日常MA20策略退出移除；原账户、风险门禁、T+1、分红账务、退出每日重试未放宽。",
             "开发2021-2022，2020只预热；历史复核2023-2024。每段独立初始10万元，不拼接两段净值。",
             "2020-2024已研究，不是新的独立样本外验证；2025没有读取。", "",
             "| 阶段 | 净收益 | 最大回撤 | 买入/完成 | 费用 / 滑点元 | 换手 | 平均仓位 | 未完周期 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("development", "exploration", "exploration_stress"):
        if name not in outcome["results"]:
            lines.append(f"| {name} | 未运行或未成功产出 | - | - | - | - | - | - |")
            continue
        r = outcome["results"][name]
        p, n = r["performance"] or {}, r["counts"]
        lines.append(f"| {name} | {fmt(p.get('total_return'))} | {fmt(p.get('max_drawdown'))} | "
                     f"{n['buy_fills']}/{n['round_trips']} | {r['fees']:.2f} / {r['modeled_slippage']:.2f} | "
                     f"{fmt(p.get('turnover'), '.3f')} | {fmt(p.get('average_exposure'))} | {r['open_cycles']} |")
    lines += ["", "费用与滑点已计入净收益，不重复扣减；未完周期按原账务估值，不虚构期末强制成交。",
              "完成交易不足20笔是证据不足，即使正收益也不通过；不延长区间或放宽门槛。",
              "", "## 门槛与停止", "", "```json", json.dumps(outcome["gates"], ensure_ascii=False, indent=2), "```"]
    if outcome.get("error"):
        lines += ["", "执行错误：`" + outcome["error"] + "`；不重试、不把未完成结果当作收益证据。"]
    for name, r in outcome["results"].items():
        lines += ["", "## " + name, "", "```json",
                  json.dumps({"metrics": r["performance"], "diagnostics": details[name], "counts": r["counts"],
                              "final_account": r["final_account"], "month_end_reviews": len(r["month_reviews"]),
                              "first_unknown": r["first_unknown_valuation_date"]}, ensure_ascii=False, indent=2), "```"]
    lines += ["", "## 同口径对照", "", "```json", json.dumps(comparison, ensure_ascii=False, indent=2), "```",
              "开发与旧版开发的起止不同，禁止直接比较；若开发失败则无2023-2024新结果，不为对照额外运行。",
              "", "## 限制与完整产物", "",
              "- 同段.json保存逐日账户、完整成交流水、月末入选/分数、拒单、持仓、未完周期及现金。",
              "- 有成功产出阶段时生成EQUITY.html离线净值/回撤图；未知估值后留空，不画为零。",
              "- 沪深300价格指数仅市场参照，未含分红/费用且仓位不匹配，不是可投资Alpha证明。",
              "- 既有100股股票池非认证时点池；部分公司行动是次级来源；日线成交不是实际成交保证。",
              "- 本候选一次性重建多个策略规则，不声称收益差能归因到某一个改动。",
              "- 检验通过也仅为历史探索候选，不切换默认策略，不宣称稳定盈利。",
              "- 不通过即停止，不追加新候选、搜索、采集或2025评估。",
              "- 规则与复现命令见 ../PROTOCOL.md；原归档不改，原工作区入口拒绝覆写和隐式复跑。",
              "- 全量测试/静态检查见 ../verification/checks.json；未做非门禁format/mypy及在线UI验收。",
              "", "## 执行记录", "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    frozen, output = STUDY / "protocol.json", STUDY / "run_01"
    if (args.prepare and frozen.exists()) or (not args.prepare and not args.verify and output.exists()):
        parser.error("No overwrite, budget reset, or implicit retry")
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = module("monthly_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = module("monthly_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    with tempfile.TemporaryDirectory(prefix="qtrade-monthly-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        if args.verify:
            sys.exit(0 if checks_passed(verify(guard, writer)) else 1)
        if not checks_passed(json.loads((STUDY / "verification/checks.json").read_bytes())):
            raise ValueError("Full pre-freeze checks have not passed")
        protocol = prepare_protocol()
        if args.prepare:
            writer.write_new(frozen, protocol)
            print(json.dumps({"prepared": str(frozen), "prices_decoded": 0, "candidate_count": 1}))
            return
        if protocol != json.loads(frozen.read_bytes()):
            raise ValueError("Frozen monthly protocol drifted")
        before, started = guard.protected_files(), time.monotonic()
        import pytest

        from qtrade.backtest.monthly_momentum import reconcile_monthly, run_monthly_momentum
        from qtrade.data.research_smc_search_inputs import load_prefix

        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", *TESTS], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Pre-run tests failed; no real cohort evaluation started")
        output.mkdir(exist_ok=False)
        timings, details = {}, {}
        with Budget() as budget, (output / "attempts.jsonl").open("x", encoding="utf-8") as ledger:
            def run_case(name: str, stage: str, multiplier: int) -> dict:
                if stage not in PERIODS or budget.count >= 3:
                    raise ValueError("Unapproved period or exhausted three-run budget")
                slot = budget.count + 1
                ledger.write(json.dumps({"slot": slot, "name": name, "stage": stage,
                                         "cost_multiplier": multiplier, "event": "started"}) + "\n")
                ledger.flush()
                try:
                    budget.begin()
                    t = time.monotonic()
                    frames, events, endings, days, benchmark = load_prefix(ROOT, protocol, stage)
                    r = run_monthly_momentum(frames, events, endings, days, start=PERIODS[stage][0],
                                             end=PERIODS[stage][1], cost_multiplier=multiplier, check_budget=budget.check)
                    reconciliation = reconcile_monthly(r, events, frames, endings)
                    details[name] = base.diagnostics(r, benchmark)
                    budget.check()
                    writer.write_new(output / (name + ".json"), r)
                    timings[name] = {"seconds": round(time.monotonic() - t, 3), "peak_rss_mib": round(base.rss_mib(), 3),
                                     "reconciliation": reconciliation}
                    ledger.write(json.dumps({"slot": slot, "name": name, "event": "completed"}) + "\n")
                    ledger.flush()
                    print(json.dumps({"completed": name, "slot": slot, "performance": r["performance"]}), flush=True)
                    budget.deadline = None
                    return r
                except Exception as exc:
                    ledger.write(json.dumps({"slot": slot, "name": name, "event": "failed",
                                             "error": type(exc).__name__ + ": " + str(exc)}) + "\n")
                    ledger.flush()
                    raise

            outcome = evaluate_stages(run_case)
            # Stop the computation timer before producing a failure report after a budget error.
        comparison = comparisons(outcome)
        plotted = chart(outcome["results"], output / "EQUITY.html") if outcome["results"] else None
        changed = [p for p, h in before.items() if not (ROOT / p).is_file() or guard.digest(ROOT / p) != h]
        summary = {"status": outcome["status"], "tests": vars(gate), "backtests_used": budget.count,
                   "backtests_max": 3, "gates": outcome["gates"], "per_case": timings,
                   "read_2025_prices": False, "network_calls": 0, "llm_calls": 0,
                   "parameter_search": False, "production_changed": False,
                   "protection": {"checked": len(before), "changed": changed},
                   "measurement": {"seconds": round(time.monotonic() - started, 3),
                                   "peak_rss_mib": round(base.rss_mib(), 3), "workers": 1, "numeric_threads": 1},
                   "chart": plotted}
        for filename, value in (("summary.json", summary), ("diagnostics.json", details), ("comparison.json", comparison)):
            writer.write_new(output / filename, value)
        with (output / "REPORT.md").open("x", encoding="utf-8") as stream:
            stream.write(report(outcome, summary, details, comparison))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if changed or outcome["status"] == "stopped_execution_error":
            sys.exit(1)


if __name__ == "__main__":
    main()
