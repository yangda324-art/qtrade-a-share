#!/usr/bin/env python3
"""Fixed, offline sweep/reclaim event study; never changes or runs trading policy."""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/smc_event_edge_v1"
PARENT = ROOT / "research/smc_parameter_search_v1"
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

# Existing script loader/writer have no application initialization or data writes.
sys.path.insert(0, str(ROOT / "scripts"))
from study_smc_signal_funnel import module  # noqa: E402

FILES = ["src/qtrade/backtest/smc_event_edge.py", "scripts/study_smc_event_edge.py",
         "tests/test_smc_event_edge.py", "research/smc_event_edge_v1/PROTOCOL.md"]


def prepare_protocol() -> dict:
    """Hash frozen evidence and code without decoding prices or calculating outcomes."""
    from qtrade.backtest.smc_event_edge import BOOTSTRAP_SEED, MATCH_COUNT, METRICS, PRIMARY
    from qtrade.data.research_smc_inputs import file_hash

    parent = module("edge_funnel_parent", "scripts/study_smc_signal_funnel.py")
    if parent.prepare_protocol() != json.loads((ROOT / "research/smc_signal_funnel_v1/protocol.json").read_bytes()):
        raise ValueError("Frozen original study drifted")
    return {"schema": "smc_event_edge_v1", "metrics": json.loads(json.dumps(METRICS)), "primary": PRIMARY,
            "match_count": MATCH_COUNT, "bootstrap": {"seed": BOOTSTRAP_SEED, "blocks": 20, "repeats": 500},
            "code_sha256": {p: file_hash(ROOT / p) for p in FILES},
            "parent_sha256": file_hash(ROOT / "research/smc_signal_funnel_v1/protocol.json"),
            "budget": {"workers": 1, "numeric_threads": 1, "max_symbols": 100, "max_rows": 150000,
                       "cpu_seconds": 180, "file_mib": 32},
            "strategy_changes": False, "parameter_search": False, "account_backtests": 0,
            "network_calls": 0, "llm_calls": 0, "independent_out_of_sample": False}


def run_study() -> tuple[dict, dict, dict]:
    """One pass over the existing cohort, with archived signal/fill reconciliation."""
    from qtrade.backtest.smc_event_edge import (
        attach_peer_labels,
        core_observations,
        first_sell_mark,
        match_peers,
        period_for,
        price_labels,
        summarize,
    )
    from qtrade.backtest.smc_parameter_search import PERIODS
    from qtrade.backtest.smc_signal_funnel import execution_funnel
    from qtrade.data.research_smc_search_inputs import load_prefix
    from qtrade.strategies.research_smc_trace import scan_symbol as traced
    from qtrade.strategies.research_smc_v2 import scan_symbol

    parent = json.loads((PARENT / "protocol.json").read_bytes())
    frames, events, delistings, calendar, benchmark = load_prefix(ROOT, parent, "test")
    days = [d for d in calendar if d <= "2024-12-31"]
    by_day, observations = {}, {}
    action_dates = {(e["code"], e["ex_date"]) for e in events}
    bmap = {r["date"]: r for r in benchmark}
    screened, trend_pass, scans, sweeps = set(), set(), [], []
    for code, frame in sorted(frames.items()):
        rows = frame.to_dict("records")
        for r in rows:
            by_day.setdefault(r["session_date"], {})[code] = r
        ex = {d for c, d in action_dates if c == code}
        for r in core_observations(code, rows, days, ex):
            observations.setdefault(r["date"], {})[code] = r

        def observe(record: dict, code: str = code) -> None:
            if record["phase"] == "sweep":
                screened.add((code, record["date"]))
            if record["phase"] == "trend" and not record["reasons"]:
                trend_pass.add((code, record["date"]))

        scan = traced(code, rows, days, benchmark, ex_dates=ex, observe=observe)
        if scan != scan_symbol(code, rows, days, benchmark, ex_dates=ex):
            raise ValueError("Read-only observer differs from original V2")
        scans.extend(scan["signals"])
        sweeps.extend((code, e["date"]) for e in scan["events"] if e["kind"] == "sweep")
    del frames
    originals, archived_fills, archived_status = {}, {}, {}
    for stage, (start, end) in PERIODS.items():
        saved = json.loads((PARENT / "run_01" / stage / "d5_b50.json").read_bytes())
        if [s for s in scans if start <= s["confirmed_on"] <= end] != saved["intents"]:
            raise ValueError("Intents differ from archived baseline")
        originals[stage] = execution_funnel(saved, days, by_day, bmap)
        attempts = {(a["code"], a["date"]): a for a in saved["accounting"]["attempts"] if a["side"] == "buy"}
        fills = {(f["code"], f["date"]): f for f in saved["accounting"]["journal"]
                 if f["kind"] == "fill" and f["side"] == "buy"}
        for s in saved["intents"]:
            key, due = (s["code"], s["confirmed_on"]), (s["code"], s["earliest_entry_session"])
            archived_status[key] = attempts.get(due, {}).get("status", "boundary")
            if due in fills:
                archived_fills[key] = fills[due]

    core_keys = {(r["code"], d) for d, bucket in observations.items() for r in bucket.values() if r["sweep"]}
    sweep_keys = set(sweeps)
    confirmed = {(s["code"], s["confirmed_on"]) for s in scans}
    if not sweep_keys <= core_keys:
        raise ValueError("Core morphology disagrees with original sweep")
    event_keys = {"core": core_keys, "strategy_sweep": sweep_keys, "confirmed": confirmed}
    labeled, result = {}, {}

    def labels(code: str, day: str) -> dict:
        key = (code, day)
        if key not in labeled:
            labeled[key] = price_labels(code, day, days, by_day, action_dates, delistings, bmap)
        return labeled[key]

    for cohort, keys in event_keys.items():
        records = []
        for code, day in sorted(keys, key=lambda key: (key[1], key[0])):
            obs = observations[day][code]
            pool = list(observations[day].values())
            if cohort == "core":
                pool = [r for r in pool if not r["sweep"]]
            elif cohort == "strategy_sweep":
                pool = [r for r in pool if (r["code"], day) in screened and not r["sweep"]]
            else:
                pool = [r for r in pool if (r["code"], day) in trend_pass and (r["code"], day) not in confirmed]
            match = match_peers(obs, pool)
            peers = {p["code"]: labels(p["code"], day) for p in match["controls"]}
            records.append({"code": code, "date": day, "period": period_for(day), "matching_features": obs["features"],
                            "match": match, "execution_status": archived_status.get((code, day)) if cohort == "confirmed" else None,
                            "labels": attach_peer_labels(labels(code, day), match, peers)})
        result[cohort] = {"summary": summarize(records, days), "records": records,
                         "years": {year: summarize([r for r in records if r["date"].startswith(year)], days, intervals=False)
                                   for year in ("2020", "2021", "2022", "2023", "2024")},
                         "periods": {stage: summarize([r for r in records if r["period"] == stage], days, intervals=False)
                                     for stage in PERIODS}}
    filled_records = [r for r in result["confirmed"]["records"] if r["execution_status"] == "filled"]
    result["confirmed"]["execution_groups"] = {
        status: summarize([r for r in result["confirmed"]["records"] if r["execution_status"] == status], days)
        for status in sorted({r["execution_status"] for r in result["confirmed"]["records"]})}
    marks = [first_sell_mark(archived_fills[(r["code"], r["date"])], r["date"], days, by_day,
                             action_dates, delistings, bmap) for r in filled_records]
    net = [r["net_mark_return"] for r in marks if r["net_mark_return"] is not None]
    shadow = {"records": marks, "summary": {"archived_buys": len(marks), "modeled": len(net),
        "unknown": dict(Counter(r["reason"] for r in marks if r["status"] == "unknown")),
        "mean_net_mark_return": fmean(net) if net else None,
        "net_positive_fraction": fmean(v > 0 for v in net) if net else None,
        "price_path": summarize(filled_records, days), "is_original_strategy_pnl": False},
        "original_reconciliation": originals}
    return result, shadow, {"symbols": 100, "rows": sum(len(rows) for rows in by_day.values()),
        "sessions": len(days), "original_scans_match": True, "archived_intents_match": True,
        "all_original_sweeps_in_core": True, "eligible_core_stock_days": sum(map(len, observations.values())),
        "label_windows_cached": len(labeled)}


def report_text(results: dict, shadow: dict, verification: dict) -> str:
    """No selected 'best horizon'; primary and every prespecified endpoint reported."""
    from qtrade.backtest.smc_event_edge import PRIMARY

    def pct(value):
        return "未知" if value is None else f"{value:.3%}"

    names = {"core": "核心形态（尚未应用趋势/确认过滤，不是买入指令）",
             "strategy_sweep": "原V2实际形成的形态", "confirmed": "原V2最终确认信号"}
    metric_names = {"signal_to_entry_open": "D收盘→D+1开盘", "signal_to_entry_close": "D收盘→D+1收盘",
                    "signal_to_sell_open": "D收盘→D+2开盘", "signal_to_day5_close": "D收盘→D+5收盘",
                    "entry_to_same_day_close": "D+1开盘→当天收盘（不可卖浮盈）",
                    PRIMARY: "D+1开盘→D+2开盘（主指标）", "entry_to_sell_close": "D+1开盘→D+2收盘",
                    "entry_to_day5_close": "D+1开盘→D+5收盘"}
    lines = ["# 扫低收回是否有可保留的上涨优势？", "",
             "本报告是固定口径的观察性事件研究，不是新交易策略、T+0回测或独立样本外验证。",
             "核心形态以形态日为D；确认信号以最终确认日为D。不同时间原点不能直接混为同一笔交易。",
             "主指标预先固定为D+1开盘至D+2开盘。价格标签不是成交承诺，匹配对照均在D收盘选定。", ""]
    for name, group in results.items():
        s = group["summary"]
        lines += ["## " + names[name], "", f"{s['events']}个事件，{s['stocks']}只股票，{s['dates']}个事件日。", "",
                  "| 观察区间 | 有效价格数 | 平均涨跌 | 正收益比例 | 匹配数 | 匹配事件均值 | 对照均值 | 收益差 | 差值95%区间 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for metric, m in s["metrics"].items():
            ci = "样本区块不足" if m["paired_ci95"] is None else " ~ ".join(pct(v) for v in m["paired_ci95"])
            lines.append(f"| {metric_names[metric]} | {m['n']} | {pct(m['mean'])} | {pct(m['positive_fraction'])} | "
                         f"{m['paired_n']} | {pct(m['paired_event_mean'])} | {pct(m['paired_control_mean'])} | "
                         f"{pct(m['paired_excess_mean'])} | {ci} |")
        lines += ["", "### 逐年主指标", "", "| 年 | 事件数 | 有效价格数 | 平均涨跌 | 匹配数 | 匹配收益差 |", "|---|---:|---:|---:|---:|---:|"]
        for year, ys in group["years"].items():
            m = ys["metrics"][PRIMARY]
            lines.append(f"| {year} | {ys['events']} | {m['n']} | {pct(m['mean'])} | {m['paired_n']} | {pct(m['paired_excess_mean'])} |")
        p = s["persistence"]
        lines += ["", f"同一批可比较事件：{p['paired_time_n']}。其中买入日收盘浮盈{p['entry_close_positive']}次，"
                  f"至最早可卖日开盘仍为正{p['still_positive_first_sell_open']}次，变为非正{p['lost_positive_by_first_sell_open']}次。",
                  f"同样本买入日收盘均值{pct(p['same_day_mean'])}，最早可卖日开盘均值{pct(p['sell_open_mean'])}。",
                  "这只是持有期间价格变化，不能解释为T+1制度的因果损失。", "", "### 未知/无法匹配原因", ""]
        for metric, m in s["metrics"].items():
            lines.append(f"- {metric_names[metric]}：价格未知 `{json.dumps(m['unknown'], ensure_ascii=False)}`；"
                         f"未匹配 `{json.dumps(m['unpaired'], ensure_ascii=False)}`。")
    s = shadow["summary"]
    lines += ["", "## 原账户已买入样本：最早可卖机会", "",
              f"原归档买入{s['archived_buys']}次；可计算影子全量退出{s['modeled']}次。未知：`{s['unknown']}`。",
              f"按原成交价/数量/买入费、最早可卖日开盘卖出报价及卖出费，等权平均净标记收益"
              f"{pct(s['mean_net_mark_return'])}；净正收益比例{pct(s['net_positive_fraction'])}。",
              "这没有改写原退出：原止损、MA退出、部分止盈、重试和最终收益全部保留。",
              "不能把这一影子报价与原策略收益比较后自动采用；也不是组合净值或真实成交。", "",
              "## 解释边界", "",
              "- 100股并非全市场或已认证PIT股票池；年份已反复研究，不能包装为新的样本外发现。",
              "- 对照控制同日、板块类型、此前收益/ATR/成交额，不具备历史行业、市值、财报或情绪中性。",
              "- 除权、停牌、退市与缺价窗口逐项记未知，不以零替代；结果是可观察连续窗口的条件性估计。",
              "- 原策略形态/确认是在不同过滤条件下的子群，不能把子群差异当成某个过滤条件的因果贡献。",
              "- 日线无法还原盘中价格先后与真实排队；当天收盘浮盈不是可实现的T+0收益。",
              "- 区间为20交易日历分块500次的探索性估计；跨块重叠、同股票重复和多指标查看仍有限制。",
              "- 不报告组合Sharpe/回撤等：本研究没有新的资金组合，不应把重叠事件收益连乘成净值。", "",
              "## 验证", "", "```json", json.dumps(verification, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--protocol", type=Path, default=STUDY / "protocol.json")
    parser.add_argument("--output", type=Path, default=STUDY / "run_01")
    args = parser.parse_args()
    if (args.prepare and args.protocol.exists()) or (not args.prepare and args.output.exists()):
        parser.error("New paths required; no overwrite")
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    guard = module("edge_guard", "research/smc_data_readiness_v1/audit_inputs.py")
    writer = module("edge_writer", "scripts/run_smc_backtest.py")
    sys.addaudithook(guard.no_network)
    before, started = guard.protected_files(), time.monotonic()
    protocol = prepare_protocol()
    if args.prepare:
        writer.write_new(args.protocol, protocol)
        print(json.dumps({"prepared": str(args.protocol), "stock_prices_decoded": 0}))
        return
    if protocol != json.loads(args.protocol.read_bytes()):
        raise ValueError("Protocol drift; refuse silent changes")
    with tempfile.TemporaryDirectory(prefix="qtrade-event-edge-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        import pytest

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        gate = writer.TestGate()
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "tests/test_smc_event_edge.py",
                          "tests/test_smc_signal_funnel.py", "tests/test_smc_continuation.py"], plugins=[gate])
        if rc or gate.failed or gate.skipped or not gate.passed:
            raise RuntimeError(f"Tests failed: {vars(gate)}")
        results, shadow, summary = run_study()
        changed = [p for p, h in before.items() if not (ROOT / p).is_file() or guard.digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Protected files changed: {changed}")
        summary.update(tests=vars(gate), protection={"checked": len(before), "changed": changed},
                       network_calls=0, llm_calls=0, account_backtests=0, parameter_search=False,
                       measurement={"seconds": round(time.monotonic() - started, 3), "workers": 1,
                                    "numeric_threads": 1, "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                                        (1024**2 if sys.platform == "darwin" else 1024), 3)})
        args.output.mkdir(parents=True, exist_ok=False)
        writer.write_new(args.output / "events.json", results)
        writer.write_new(args.output / "first_sell.json", shadow)
        writer.write_new(args.output / "summary.json", summary)
        with (args.output / "REPORT.md").open("x", encoding="utf-8") as stream:
            stream.write(report_text(results, shadow, summary))
        print(json.dumps({"summary": summary, "cohorts": {k: v["summary"]["events"] for k, v in results.items()},
                          "net_first_sell_mark": shadow["summary"]["mean_net_mark_return"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
