#!/usr/bin/env python3
"""Bounded offline SMC search: train -> validation/lock -> one test evaluation."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/smc_parameter_search_v1"
FILES = ["src/qtrade/strategies/research_smc_parameters.py", "src/qtrade/backtest/smc_parameter_search.py",
         "src/qtrade/data/research_smc_search_inputs.py", "scripts/run_smc_parameter_search.py",
         "tests/test_smc_parameter_search.py", "research/smc_parameter_search_v1/PROTOCOL.md",
         "research/smc_data_readiness_v1/audit_inputs.py"]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare_protocol() -> dict:
    """Freeze bounded choices without calculating any candidate performance."""
    from qtrade.backtest.smc_parameter_search import MIN_TRADES, PERIODS, SELECTION_RULE
    from qtrade.data.research_smc_inputs import SOURCES, STUDY, file_hash
    from qtrade.data.research_smc_search_inputs import EVENT_AUDIT
    from qtrade.strategies.research_smc_parameters import BASELINE, GRID

    compare = module("smc_frozen_comparison", "scripts/run_smc_confirmation_comparison.py")
    original = compare.prepare_protocol()
    if original != json.loads((ROOT / "research/smc_confirmation_v2/protocol.json").read_bytes()):
        raise ValueError("Original V2 experiment drifted")
    manifest = json.loads((ROOT / SOURCES["bars"]).read_bytes())
    for r in manifest["records"]:
        if r["file"] != f"bars/{r['code']}.parquet":
            raise ValueError("Unexpected input path")
        if file_hash(ROOT / STUDY / "normalization_v1" / r["file"]) != r["file_sha256"]:
            raise ValueError("Frozen bar data changed")
    return {"schema": "smc_parameter_search_v1", "periods": PERIODS,
            "selected": original["selected"], "input_sha256": original["input_sha256"],
            "event_audit_sha256": file_hash(ROOT / EVENT_AUDIT),
            "parent_protocol_sha256": file_hash(ROOT / "research/smc_confirmation_v2/protocol.json"),
            "code_sha256": {p: file_hash(ROOT / p) for p in FILES},
            "grid": {p.key: asdict(p) for p in GRID}, "baseline": BASELINE.key,
            "selection_rule": SELECTION_RULE, "minimum_completed_trades": MIN_TRADES,
            "train_shortlist": 2, "budget": {"workers": 1, "numeric_threads": 1, "max_backtests": 11,
                "max_rows": 150000, "cpu_seconds_per_command": 240, "max_file_mib": 32},
            "independent_out_of_sample": False, "previously_examined_years": [2020, 2021, 2022, 2023, 2024],
            "network_calls": 0, "llm_calls": 0, "read_2025_prices": False,
            "production_strategy_changed": False, "profit_protection_enabled": False}


def verify_stage(output: Path, stage: str, protocol_hash: str) -> dict:
    from qtrade.backtest.smc_parameter_search import PERIODS, summarize
    from qtrade.data.research_smc_inputs import file_hash
    from qtrade.strategies.research_smc_parameters import GRID

    saved = json.loads((output / stage / "stage.json").read_bytes())
    if (saved["stage"] != stage or saved["period"] != PERIODS[stage]
            or saved["protocol_sha256"] != protocol_hash
            or set(saved["rows"]) != set(saved["result_sha256"])):
        raise ValueError("Prior stage metadata mismatch")
    for key, fingerprint in saved["result_sha256"].items():
        params = {p.key: asdict(p) for p in GRID}
        if key not in params:
            raise ValueError("Unregistered candidate path")
        path = output / stage / f"{key}.json"
        if file_hash(path) != fingerprint:
            raise ValueError("Prior result changed")
        result = json.loads(path.read_bytes())
        if (result["parameters"] != params[key] or result["accounting"]["period"] != PERIODS[stage]
                or summarize(result["accounting"], stage) != saved["rows"][key]):
            raise ValueError("Prior summary does not reconcile")
    return saved


def selection_lock(output: Path, protocol_hash: str) -> dict:
    from qtrade.backtest.smc_parameter_search import choose
    from qtrade.data.research_smc_inputs import file_hash

    train = verify_stage(output, "train", protocol_hash)
    val = verify_stage(output, "validation", protocol_hash)
    return {**choose(train["rows"], val["rows"]), "protocol_sha256": protocol_hash,
            "train_sha256": file_hash(output / "train/stage.json"),
            "validation_sha256": file_hash(output / "validation/stage.json"),
            "test_used_for_selection": False}


def stage_candidates(output: Path, stage: str, protocol_hash: str) -> list[str]:
    from qtrade.backtest.smc_parameter_search import shortlist
    from qtrade.strategies.research_smc_parameters import BASELINE, GRID

    if stage == "train":
        return [p.key for p in GRID]
    if stage == "validation":
        train = verify_stage(output, "train", protocol_hash)
        return sorted(set(shortlist(train["rows"])) | {BASELINE.key})
    if stage != "test":
        raise ValueError("Unknown stage")
    expected = selection_lock(output, protocol_hash)
    if json.loads((output / "selection_lock.json").read_bytes()) != expected:
        raise ValueError("Selection lock mismatch: refuse to open test evaluation")
    return sorted({BASELINE.key} | ({expected["nominee"]} if expected["nominee"] else set()))


def write_report(output: Path) -> None:
    """Display all tried cases; never select or retune using test metrics."""
    saved = {s: json.loads((output / s / "stage.json").read_bytes()) for s in ("train", "validation", "test")}
    lock = json.loads((output / "selection_lock.json").read_bytes())

    def fmt(value, spec=".4%"):
        return format(value, spec) if value is not None else "未知"
    lines = ["# SMC V2 参数搜索结果", "", "## 结论边界", "",
             "2024 是已经研究过的流程测试集，不是独立样本外检验。所有结果仅供诊断，不自动替换策略。",
             f"锁定候选：`{lock['nominee']}`；训练/验证最低交易数门槛通过：{lock['train_validation_sample_sufficient']}。",
             "原版基准为 d5_b50。零收益现金账户仅作参考。费用、滑点已经包含在净收益，不能重复扣除。",
             "每段独立本金 100,000 元；段末持仓按市值计入，不强制卖出，各段收益不能直接相乘。", ""]
    for s, name in (("train", "训练集"), ("validation", "验证集"), ("test", "流程测试集")):
        data = saved[s]
        lines.extend([f"## {name} {data['period'][0]} 至 {data['period'][1]}", "",
                      "| 参数 | 净收益 | 最大回撤 | 完成交易 | 期末持仓数 | 费用元 | 模型滑点元 | 换手倍数 | 平均仓位 | 样本门槛 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for key, row in data["rows"].items():
            p = row["performance"]
            def pct(metric, metrics=p):
                return fmt(metrics[metric]) if metrics is not None else "未知"
            turnover = f"{p['turnover']:.4f}" if p else "未知"
            lines.append(f"| {key} | {pct('total_return')} | {pct('max_drawdown')} | {row['counts']['round_trips']} | "
                         f"{row['open_positions']} | {row['fees_cny']:.2f} | {row['modeled_slippage_cny']:.2f} | "
                         f"{turnover} | {pct('average_exposure')} | {row['sample_sufficient']} |")
        lines.extend(["", f"最低完成交易数：{next(iter(data['rows'].values()))['sample_threshold']}。", ""])
    lines.extend(["## 测试集补充指标", "", "| 参数 | Sharpe | Sortino | 年化波动率 | 胜率 | 成交笔数 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for key, row in saved["test"]["rows"].items():
        p = row["performance"]
        if p:
            lines.append(f"| {key} | {fmt(p['sharpe'], '.4f')} | {fmt(p['sortino'], '.4f')} | "
                         f"{fmt(p['annual_volatility'])} | {fmt(p['win_rate'], '.2%')} | {p['n_fills']} |")
    lines.extend(["", "## 限制与资源", "",
                  "- 参数 d 表示确认期限，b25/b50/b75 表示 0.25/0.50/0.75 ATR 初始止损缓冲。",
                  "- 改变止损缓冲会机械改变风险仓位和 2R/3R 的绝对价格；未启用此前 1R 盈利保护方案。",
                  "- 低交易数不能证明稳健；较低回撤也可能只是低仓位。已看过的测试集不能恢复为未见数据。",
                  "- 保留退市股票；历史股票池、部分分红原始证据、退市清偿及日线成交仍有模型限制。",
                  "- 所有失败、费用、资金、成交、未平仓和原始指标保存在各阶段 JSON，可复核。",
                  "- 无新增采集、无 AI 调用、无真实下单、未改生产配置。", ""])
    for s, data in saved.items():
        m = data["measurement"]
        lines.append(f"- {s}：{len(data['rows'])} 次回测，{m['seconds']:.3f} 秒，峰值 RSS {m['peak_rss_mib']:.2f} MiB，单进程/单数值线程。")
    with (output / "REPORT.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--protocol", type=Path, default=STUDY / "protocol.json")
    parser.add_argument("--output", type=Path, default=STUDY / "run_01")
    parser.add_argument("--stage", choices=["train", "validation", "test"])
    args = parser.parse_args()
    if args.prepare == bool(args.stage):
        parser.error("Choose exactly one of --prepare or --stage")
    if (args.prepare and args.protocol.exists()) or (args.stage and (args.output / args.stage).exists()):
        parser.error("Refusing to overwrite an existing protocol or run stage")
    resource.setrlimit(resource.RLIMIT_CPU, (240, 240))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = module("search_protection", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = module("search_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    before, started = guard.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(args.protocol, protocol)
        print(json.dumps({"protocol": str(args.protocol), "cases": 6, "stock_prices_decoded": 0}))
        return
    if protocol != json.loads(args.protocol.read_bytes()):
        raise ValueError("Protocol/code/data changed; do not silently retune")
    from qtrade.data.research_smc_inputs import file_hash

    ph = file_hash(args.protocol)
    candidates = stage_candidates(args.output, args.stage, ph)
    with tempfile.TemporaryDirectory(prefix="qtrade-smc-search-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "tests/test_smc_parameter_search.py",
                          "tests/test_research_smc_v2.py", "tests/test_smc_accounting.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError(f"Acceptance failed: {vars(gate)}")
        from qtrade.backtest.smc_accounting import run_smc_accounting
        from qtrade.backtest.smc_parameter_search import summarize
        from qtrade.data.research_smc_search_inputs import load_prefix
        from qtrade.strategies.research_smc_parameters import BASELINE, GRID, scan_symbol
        from qtrade.strategies.research_smc_v2 import scan_symbol as scan_original

        frames, events, delistings, days, benchmark = load_prefix(ROOT, protocol, args.stage)
        start, end = protocol["periods"][args.stage]
        parameters = {p.key: p for p in GRID}
        folder = args.output / args.stage
        folder.mkdir(parents=True, exist_ok=False)
        rows, hashes = {}, {}
        for key in candidates:
            intents = []
            for code, frame in sorted(frames.items()):
                kw = {"ex_dates": {e["ex_date"] for e in events if e["code"] == code}, "end": end}
                bars = frame.to_dict("records")
                scan = scan_symbol(code, bars, days, benchmark, parameters=parameters[key], **kw)
                if key == BASELINE.key and scan != scan_original(code, bars, days, benchmark, **kw):
                    raise ValueError("Default scanner no longer reproduces V2")
                intents.extend(i for i in scan["signals"] if start <= i["confirmed_on"] <= end)
            result = run_smc_accounting(frames, events, delistings, intents, days, start=start, end=end)
            if key == BASELINE.key and args.stage == "train":
                expected = json.loads((ROOT / "research/smc_confirmation_v2/run_01/v2/development.json").read_bytes())
                # Serialize Decimals exactly like the frozen accounting archive.
                if json.loads(json.dumps(result, default=str)) != expected:
                    raise ValueError("Training baseline no longer exactly reproduces V2 accounting")
            path = folder / f"{key}.json"
            writer.write_new(path, {"parameters": asdict(parameters[key]), "intents": intents, "accounting": result})
            hashes[key] = file_hash(path)
            rows[key] = summarize(result, args.stage)
            print(json.dumps({"stage": args.stage, "case": key, "summary": rows[key]}, ensure_ascii=False), flush=True)
        changed = [p for p, h in before.items() if not (ROOT / p).is_file() or guard.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        stage = {"schema": "smc_search_stage_v1", "stage": args.stage, "period": [start, end],
                 "protocol_sha256": ph, "rows": rows, "result_sha256": hashes, "tests": vars(gate),
                 "data_rows": sum(len(f) for f in frames.values()), "symbols": len(frames),
                 "network_calls": 0, "llm_calls": 0, "read_2025_prices": False,
                 "protection": {"checked": len(before), "changed": changed},
                 "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1, "numeric_threads": 1,
                     "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                         (1024**2 if sys.platform == "darwin" else 1024), 3)}}
        writer.write_new(folder / "stage.json", stage)
        if args.stage == "validation":
            writer.write_new(args.output / "selection_lock.json", selection_lock(args.output, ph))
        if args.stage == "test":
            write_report(args.output)
        print(json.dumps({"stage": args.stage, "measurement": stage["measurement"], "tests": vars(gate)}))


if __name__ == "__main__":
    main()
