#!/usr/bin/env python3
"""One frozen momentum candidate, offline, at most six real cohort evaluations."""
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
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/fixed_momentum_v1"
PERIODS = {"development": ["2020-01-02", "2022-12-30"],
           "exploration": ["2023-01-03", "2024-12-31"]}
FILES = ["src/qtrade/strategies/research_momentum.py", "src/qtrade/execution/historical_costs.py",
         "src/qtrade/risk/research_momentum.py", "src/qtrade/backtest/momentum_accounting.py",
         "scripts/run_fixed_momentum.py", "tests/test_fixed_momentum.py", "tests/test_fixed_momentum_runner.py",
         "research/fixed_momentum_v1/PROTOCOL.md", "src/qtrade/execution/historical_account.py",
         "src/qtrade/risk/research_rules.py", "src/qtrade/backtest/metrics.py",
         "src/qtrade/data/research_smc_search_inputs.py", "src/qtrade/data/research_smc_inputs.py",
         "src/qtrade/strategies/technical/momentum.py", "research/short_term_reversal/plan.json"]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


class Budget:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.deadline: float | None = None
        self.count = 0

    def check(self) -> None:
        now = time.monotonic()
        if rss_mib() > 1024:
            raise RuntimeError("Momentum stopped: 1 GiB peak RSS budget exceeded")
        if now - self.started > 900 or (self.deadline is not None and now > self.deadline):
            raise RuntimeError("Momentum stopped: time budget exceeded")

    def begin(self) -> None:
        if self.count >= 6:
            raise RuntimeError("Six-backtest budget exhausted")
        self.count += 1
        self.deadline = time.monotonic() + 120
        self.check()

    def _alarm(self, signum: int, frame: object) -> None:
        self.check()

    def __enter__(self):
        if signal.getitimer(signal.ITIMER_REAL) != (0., 0.):
            raise RuntimeError("Refusing to replace an active timer")
        self.handler = signal.signal(signal.SIGALRM, self._alarm)
        signal.setitimer(signal.ITIMER_REAL, .25, .25)
        return self

    def __exit__(self, *args: object) -> None:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self.handler)


def holdout_metadata() -> dict:
    """No price decoding or performance inspection; do not substitute the old pool."""
    plan = json.loads((ROOT / "research/short_term_reversal/plan.json").read_bytes())
    return {"ready": False, "price_rows_read": 0, "old_pool_symbols": len(plan["symbols"]),
            "old_adjustment": plan["adjust"], "reserved_period": plan["periods"]["reserved_test"],
            "blockers": ["old_21_stock_qfq_pool_not_current_100_stock_raw_ledger_dataset",
                         "old_reserved_period_only_2025_H2_prior_use_unknown",
                         "audited_100_stock_bars_actions_and_execution_rules_end_2024"],
            "collection_authorized": False}


def prepare_protocol() -> dict:
    from qtrade.backtest.momentum_accounting import GATES
    from qtrade.data.research_smc_inputs import SOURCES, file_hash
    from qtrade.strategies.research_momentum import RULES

    parent_path = ROOT / "research/smc_parameter_search_v1/protocol.json"
    parent = json.loads(parent_path.read_bytes())
    for key, path in SOURCES.items():
        if file_hash(ROOT / path) != parent["input_sha256"][key]:
            raise ValueError("Existing audited input drifted")
    audit = ROOT / "research/smc_confirmation_v2/run_01/event_audit.json"
    if file_hash(audit) != parent["event_audit_sha256"] or json.loads(audit.read_bytes())["blockers"]:
        raise ValueError("Existing event audit unavailable")
    records = json.loads((ROOT / SOURCES["bars"]).read_bytes())["records"]
    if len(records) != 100 or [{"code": r["code"], "sha256": r["file_sha256"]} for r in records] != parent["selected"]:
        raise ValueError("Original 100-stock cohort changed")
    for r in records:
        if r["file"] != f"bars/{r['code']}.parquet" or not 1 <= r["rows"] <= 1500:
            raise ValueError("Invalid cohort path/row count")
        p = ROOT / "research/short_term_reversal_v2/normalization_v1" / r["file"]
        if file_hash(p) != r["file_sha256"]:
            raise ValueError("Original bar bytes changed")
    return {"schema": "fixed_momentum_v1", "rules": RULES, "gates": GATES, "periods": PERIODS,
            "input_protocol_sha256": file_hash(parent_path), "input_sha256": parent["input_sha256"],
            "event_audit_sha256": parent["event_audit_sha256"], "selected": parent["selected"],
            "code_sha256": {p: file_hash(ROOT / p) for p in FILES}, "holdout_metadata": holdout_metadata(),
            "budget": {"max_backtests": 6, "max_symbols": 100, "max_rows": 150000, "peak_rss_mib": 1024,
                       "case_seconds": 120, "batch_seconds": 900, "workers": 1, "numeric_threads": 1},
            "network_calls": 0, "llm_calls": 0, "parameter_search": False, "production_changed": False}


def evaluate_stages(run_case: Callable, check_holdout: Callable) -> dict:
    """Stop at the first failed gate; run_case alone may consume a backtest slot."""
    from qtrade.backtest.momentum_accounting import acceptance

    results, gates = {}, {}
    results["development"] = run_case("development", "development", 1)
    dev = results["development"]
    if dev["performance"] is None or dev["first_unknown_valuation_date"] is not None:
        return {"status": "stopped_development_unknown", "results": results, "gates": gates,
                "holdout_evaluated": False}
    results["exploration"] = run_case("exploration", "exploration", 1)
    gates["exploration"] = acceptance(results["exploration"])
    if not gates["exploration"]["passed"]:
        return {"status": "not_adopted_exploration_failed", "results": results, "gates": gates,
                "holdout_evaluated": False}
    results["exploration_stress"] = run_case("exploration_stress", "exploration", 2)
    gates["exploration_stress"] = acceptance(results["exploration_stress"], stress=True)
    if not gates["exploration_stress"]["passed"]:
        return {"status": "not_adopted_stress_failed", "results": results, "gates": gates,
                "holdout_evaluated": False}
    metadata = check_holdout()
    if not metadata["ready"]:
        return {"status": "exploratory_candidate_holdout_blocked", "results": results, "gates": gates,
                "holdout_evaluated": False, "holdout_blockers": metadata["blockers"]}
    # A future reviewed dataset must be explicitly supported; no implicit fallback.
    for name, multiplier in (("holdout", 1), ("holdout_stress", 2)):
        results[name] = run_case(name, "holdout", multiplier)
        gates[name] = acceptance(results[name], stress=multiplier == 2)
        if not gates[name]["passed"]:
            return {"status": "not_adopted_" + name + "_failed", "results": results, "gates": gates,
                    "holdout_evaluated": True}
    repeat = run_case("reproduction", "holdout", 1)
    if repeat != results["holdout"]:
        raise ValueError("Frozen configuration is not reproducible")
    return {"status": "research_candidate_not_live_approved", "results": results, "gates": gates,
            "holdout_evaluated": True}


def diagnostics(result: dict, benchmark: list[dict]) -> dict:
    """Account/market descriptions only, not additional strategy backtests."""
    years, previous = {}, 100000.
    for s in result["daily_accounts"]:
        year = s["date"][:4]
        group = years.setdefault(year, {"opening_equity": previous, "closing_equity": None, "unknown": False})
        group["closing_equity"] = s["net_assets"]
        group["unknown"] |= s["net_assets"] is None
        previous = s["net_assets"]
    for group in years.values():
        a, b = group["opening_equity"], group["closing_equity"]
        group["return"] = b / a - 1 if a and b is not None and not group["unknown"] else None
    start, end = result["period"]
    ref = {r["date"]: r for r in benchmark}
    reference_return = None
    if start in ref and end in ref and float(ref[start]["open"]) > 0:
        reference_return = float(ref[end]["close"]) / float(ref[start]["open"]) - 1
    positive = sorted((v for v in result["completed_trade_pnls"] if v > 0), reverse=True)
    return {"yearly_continuous_account": years, "csi300_price_open_to_close_reference": reference_return,
            "benchmark_is_not_investable_total_return_or_risk_matched": True,
            "top_three_share_of_positive_closed_pnl": sum(positive[:3]) / sum(positive) if positive else None,
            "positive_closed_pnl_sum": sum(positive), "mean_completed_holding_sessions":
                sum(c["holding_sessions"] for c in result["completed_cycles"]) / len(result["completed_cycles"])
                if result["completed_cycles"] else None}


def report(outcome: dict, summary: dict, details: dict) -> str:
    def fmt(value, spec=".3%"):
        return "未知" if value is None else format(value, spec)

    lines = ["# 固定中期动量：一次有限实验", "", "状态：`" + outcome["status"] + "`。", "",
             "固定100股；开发2020-2022、探索2023-2024连续账户；每段初始100000元。",
             "无新候选、无参数搜索、无采集、无AI、无实盘。不是新独立样本外证明。", "",
             "| 已运行阶段 | 净收益 | 最大回撤 | 买入/完成 | 费用元 | 模型滑点元 | 换手 | 平均仓位 | 未完周期 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in outcome["results"].items():
        p, n = r["performance"] or {}, r["counts"]
        lines.append(f"| {name} | {fmt(p.get('total_return'))} | {fmt(p.get('max_drawdown'))} | "
                     f"{n['buy_fills']}/{n['round_trips']} | {r['fees']:.2f} | {r['modeled_slippage']:.2f} | "
                     f"{fmt(p.get('turnover'), '.3f')} | {fmt(p.get('average_exposure'))} | {r['open_cycles']} |")
    lines += ["", "费用和滑点已进入净收益，不重复扣除。公司行动按原历史账本处理，不能把未完周期当作完成交易。",
              "", "## 门槛与停止", "", "```json", json.dumps(outcome["gates"], ensure_ascii=False, indent=2), "```", "",
              "封存期是否执行：" + str(outcome["holdout_evaluated"]) + "。",
              "2025旧封存档案为21股前复权，当前100股账务数据和规则覆盖截至2024，不能替代。",
              "未通过阶段之后不继续运行，未运行的成本场景不能当作通过，也不归因为成本已经解释全部亏损。",
              "", "## 分年、市场参照与集中度", ""]
    for name, r in outcome["results"].items():
        p = r["performance"] or {}
        lines += ["### " + name, "", "```json", json.dumps(details[name], ensure_ascii=False, indent=2), "```",
                  f"Sharpe {fmt(p.get('sharpe'), '.3f')}；Sortino {fmt(p.get('sortino'), '.3f')}；"
                  f"年化波动 {fmt(p.get('annual_volatility'))}；胜率 {fmt(p.get('win_rate'))}。",
                  "拒单：`" + json.dumps(r["counts"]["rejections"], ensure_ascii=False) + "`。",
                  "首次未知估值：`" + str(r["first_unknown_valuation_date"]) + "`。", ""]
    lines += ["## 限制", "", "- 100股为旧可得性样本，未认证完整PIT股票池，含退市股不等于消除幸存者偏差。",
              "- 部分公司行动原始证据有限；信号使用已生效权益的总回报坐标，账务不提前支付分红。",
              "- 市场参照是沪深300价格指数，不含分红和成本，不可据此宣称可投资超额或Alpha。",
              "- 模型按日线开盘、已知成交限制与前日量估计；无真实队列或成交保证。",
              "- 不切换默认策略。失败即结束，不追加V4或新参数。", "", "## 资源与验证", "", "```json",
              json.dumps(summary, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    protocol_path, output = STUDY / "protocol.json", STUDY / "run_01"
    if (args.prepare and protocol_path.exists()) or (not args.prepare and output.exists()):
        parser.error("Frozen protocol/run already exists; no overwrite or implicit retry")
    resource.setrlimit(resource.RLIMIT_CPU, (900, 900))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = module("momentum_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = module("momentum_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    before, started = guard.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(protocol_path, protocol)
        print(json.dumps({"prepared": str(protocol_path), "stock_prices_decoded": 0, "candidate_count": 1}))
        return
    if protocol != json.loads(protocol_path.read_bytes()):
        raise ValueError("Frozen protocol drifted")
    with tempfile.TemporaryDirectory(prefix="qtrade-fixed-momentum-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        from qtrade.backtest.momentum_accounting import reconcile_momentum, run_momentum
        from qtrade.data.research_smc_search_inputs import load_prefix

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "tests/test_fixed_momentum.py",
                          "tests/test_fixed_momentum_runner.py", "tests/test_cohort_accounting.py",
                          "tests/test_exit_retry.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError("Pre-run synthetic/accounting tests did not pass")
        output.mkdir(exist_ok=False)
        timings, details = {}, {}
        parent = json.loads((ROOT / "research/smc_parameter_search_v1/protocol.json").read_bytes()) | {"periods": PERIODS}
        with Budget() as budget, (output / "attempts.jsonl").open("x", encoding="utf-8") as ledger:
            def run_case(name: str, stage: str, multiplier: int) -> dict:
                if stage not in PERIODS:
                    raise ValueError("No reviewed same-cohort 2025 input/fee/market-rule coverage")
                # Consume the slot and persist it before data load or execution.
                if budget.count >= 6:
                    raise RuntimeError("Six-backtest budget exhausted")
                ledger.write(json.dumps({"slot": budget.count + 1, "name": name, "stage": stage,
                                         "cost_multiplier": multiplier, "event": "started"}) + "\n")
                ledger.flush()
                budget.begin()
                case_started = time.monotonic()
                try:
                    frames, events, endings, days, benchmark = load_prefix(ROOT, parent, stage)
                    result = run_momentum(frames, events, endings, days, start=PERIODS[stage][0],
                                          end=PERIODS[stage][1], cost_multiplier=multiplier, check_budget=budget.check)
                    reconciliation = reconcile_momentum(result, events, frames, endings)
                    budget.check()
                    details[name] = diagnostics(result, benchmark)
                    writer.write_new(output / (name + ".json"), result)
                    timings[name] = {"seconds": round(time.monotonic() - case_started, 3),
                                     "peak_rss_mib": round(rss_mib(), 3), "reconciliation": reconciliation}
                    ledger.write(json.dumps({"slot": budget.count, "name": name, "event": "completed"}) + "\n")
                    ledger.flush()
                    print(json.dumps({"completed": name, "slot": budget.count, "performance": result["performance"],
                                      "completed_trades": result["counts"]["round_trips"]}), flush=True)
                    budget.deadline = None
                    return result
                except Exception as exc:
                    ledger.write(json.dumps({"slot": budget.count, "name": name, "event": "failed",
                                             "error": type(exc).__name__ + ": " + str(exc)}) + "\n")
                    ledger.flush()
                    raise

            outcome = evaluate_stages(run_case, holdout_metadata)
            changed = [p for p, h in before.items() if not (ROOT / p).is_file() or guard.digest(ROOT / p) != h]
            if changed:
                raise RuntimeError(f"Protected files changed: {changed}")
            summary = {"status": outcome["status"], "tests": vars(gate), "symbols": 100,
                       "backtests_used": budget.count, "backtests_max": 6, "stopped_without_retuning": True,
                       "holdout_evaluated": outcome["holdout_evaluated"], "read_2025_prices": False,
                       "gates": outcome["gates"], "per_case": timings,
                       "holdout_metadata": protocol["holdout_metadata"],
                       "protection": {"checked": len(before), "changed": changed},
                       "measurement": {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": round(rss_mib(), 3),
                                       "workers": 1, "numeric_threads": 1},
                       "network_calls": 0, "llm_calls": 0, "parameter_search": False, "production_changed": False}
            writer.write_new(output / "summary.json", summary)
            writer.write_new(output / "diagnostics.json", details)
            with (output / "REPORT.md").open("x", encoding="utf-8") as stream:
                stream.write(report(outcome, summary, details))
            print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
