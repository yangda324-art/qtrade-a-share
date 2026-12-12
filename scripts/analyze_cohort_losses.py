#!/usr/bin/env python3
"""Explain frozen losses offline, with one worker and no parameter search."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_json(path: Path, expected: str) -> dict | list:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"frozen input SHA256 mismatch: {path}")
    return json.loads(raw)


def report_text(results: dict, summary: dict) -> str:
    def pct(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.2%}"

    lines = ["# 固定成交路径亏损归因", "", "## 范围与口径", "",
             "只分析 accounting_run_v2：原100只股票、原参数、原成交日期与数量。没有重跑策略、扩大搜索或读取2025年。",
             "费用加回后留在现金，不再投入。因此下表是会计归因，不是降低成本后重新运行策略的收益预测。",
             "所有金额为人民币；gross 包括价格盈亏与分红，尚未扣手续费、模型滑点及保守分红税预留。", "",
             "| 区间 | 原净收益 | 加回手续费 | 再加回滑点 | 再加回税预留（gross） | 原最大回撤 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, data in results.items():
        a = data["attribution"]
        metrics = a["diagnostic_curve_metrics"]
        lines.append(f"| {name} | " + " | ".join(pct(metrics[k]["total_return"]) for k in
                     ("net", "add_fees", "add_fees_slippage", "gross")) + f" | {pct(metrics['net']['max_drawdown'])} |")
    for name, data in results.items():
        a, signal = data["attribution"], data["signal"]
        b, f, p, c = a["bridge"], a["fee_components"], a["original_performance"], a["closed_cycles"]
        lines += ["", f"## {name}", "",
                  f"净盈亏 {b['net_pnl']:,.2f} = 价格与分红盈亏 {b['gross_pnl']:,.2f}"
                  f" - 手续费 {b['fees']:,.2f} - 滑点 {b['slippage']:,.2f} - 税预留 {b['tax_reserve']:,.2f}。",
                  f"这三项占本段净亏损的 {pct(b['cost_share_of_net_loss'])}（会计拆分，不是因果实验）。",
                  f"手续费含佣金 {f.get('commission', 0):,.2f}、印花税 {f.get('stamp', 0):,.2f}、"
                  f"过户费 {f.get('transfer', 0):,.2f}、合并取整差 {f.get('rounding', 0):,.2f}。",
                  f"{a['minimum_commission_fills']} 笔触发最低佣金，比纯3bp多 {f.get('minimum_commission_extra', 0):,.2f}。",
                  f"逐笔开盘参考价比较得到的滑点，比未取整5bp模型差 {a['slippage_tick_rounding_difference']:,.2f}；未重复叠加另一个5bp。",
                  f"双边成交额 {p['raw']['traded_notional']:,.2f}，区间总换手 {p['turnover']:.2f} 倍"
                  "（双边成交额/平均净资产，不是年化单边换手）。",
                  f"成交 {p['n_fills']} 笔，闭合持仓 {c['count']} 轮，中位持仓 {c['median_holding_sessions']} 个交易间隔。",
                  f"相邻调仓平均替换 {pct(a['mean_selected_name_replacement'])} 的入选名称；"
                  f"闭合轮次毛胜率 {pct(c['gross_win_rate'])}，净胜率 {pct(c['net_win_rate'])}，"
                  f"{c['gross_positive_net_negative']} 轮由毛盈利变净亏损。",
                  f"原Sharpe {p['sharpe']:.3f}、Sortino {p['sortino']:.3f}、年化波动 {pct(p['annual_volatility'])}、平均仓位 {pct(p['average_exposure'])}。",
                  "", "### 分年金额拆解", "", "| 年份 | 净盈亏 | 毛盈亏 | 手续费 | 滑点 | 税预留 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for year, r in a["annual"].items():
            lines.append(f"| {year} | " + " | ".join(f"{r[k]:,.2f}" for k in
                         ("net_pnl", "gross_pnl", "fees", "slippage", "tax_reserve")) + " |")
        lines += ["", "### 交易类型", "", "| 类型 | 成交笔数 | 成交额 | 手续费 | 滑点 |",
                  "|---|---:|---:|---:|---:|"]
        for kind, r in a["fill_types"].items():
            lines.append(f"| {kind} | {r['fills']} | {r['notional']:,.2f} | {r['fees']:,.2f} | {r['slippage']:,.2f} |")
        lines += ["", "### 同期选股诊断", "",
                  "每次原信号的五个入选股，对比当时所有合格样本的等权平均。观察次日开盘至第五日收盘，"
                  "含实际登记权益，不扣成本；不是可执行卖出、不是可复利基准，也不是全市场或行业中性比较。",
                  "任一合格股票标签缺失、停牌或退市，就排除整个横截面窗口，不只删除表现未知的个股。",
                  f"窗口覆盖：{json.dumps(signal['summary']['counts'], ensure_ascii=False)}。",
                  "", "| 年份/汇总 | 完整窗口 | 入选五股均值 | 合格样本均值 | 差值 | Rank IC |",
                  "|---|---:|---:|---:|---:|---:|"]
        for year, r in {**signal["annual"], "合计": signal["summary"]}.items():
            ic = "N/A" if r["rank_ic_mean"] is None else f"{r['rank_ic_mean']:.4f}"
            lines.append(f"| {year} | {r['paired_windows']} | {pct(r['selected_mean'])} | {pct(r['eligible_mean'])} | {pct(r['selected_minus_eligible'])} | {ic} |")
        lines += ["", "### 最大亏损贡献（事后描述，不能作为未来剔除名单）", "",
                  "| 股票 | 净贡献 | 毛贡献 |", "|---|---:|---:|"]
        for code, r in sorted(a["symbols"].items(), key=lambda item: item[1]["net_pnl"])[:5]:
            lines.append(f"| {code} | {r['net_pnl']:,.2f} | {r['gross_pnl']:,.2f} |")
    lines += ["", "## 限制与后续", "",
              "2023–2024年与早期研究重叠，不是全新独立样本外验证。完整标签筛选仍可能造成条件样本偏差。",
              "没有做显著性推断，未中性化行业/规模/市场暴露；同日期样本对照不能单独证明或否定市场范围的alpha。",
              "保守税预留不是实际个人税款。原日线撮合、停牌估值、分红证据及退市回收未知等限制仍适用。",
              "不根据亏损贡献排名剔除股票，不寻找最优参数。优先核查五日反转在各年的方向与收益分布，"
              "然后另行冻结一个单变量、固定样本的降换手对照方案；本次没有执行该对照。", "",
              f"运行：单进程、单计算线程；{summary['measurement']['seconds']:.3f}秒，峰值RSS {summary['measurement']['peak_rss_mib']:.1f} MiB。",
              "网络调用0，LLM调用0，实盘订单0。原数据、原报告及原策略未改。逐日账务、闭合轮次与总盈亏均核对通过。", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("research/short_term_reversal_v2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a NEW directory")
    protocol_path = args.study / "loss_attribution_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["schema"] != "cohort_loss_attribution_protocol_v1" or protocol["baseline"] != "accounting_run_v2":
        parser.error("unsupported attribution protocol")
    baseline = args.study / protocol["baseline"]
    frozen = {name: checked_json(baseline / name, sha) for name, sha in protocol["baseline_sha256"].items()}
    original = frozen["summary.json"]
    if protocol["periods"] != frozen["protocol.json"]["periods"]:
        parser.error("periods changed")
    for name, sha in original["code_sha256"].items():
        if digest(Path(name)) != sha:
            parser.error(f"original code changed: {name}; no silent baseline drift")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="qtrade-loss-attribution-") as temporary:
        tmp = Path(temporary)
        os.environ.update(QTRADE_CONFIG_DIR=str(tmp / "config"), QTRADE_PATHS__DATA_DIR=str(tmp / "data"),
                          QTRADE_PATHS__CACHE_DIR=str(tmp / "cache"), QTRADE_PATHS__LOG_DIR=str(tmp / "logs"),
                          QTRADE_PATHS__DB_PATH=str(tmp / "data/qtrade.sqlite"))
        (tmp / "config").mkdir()
        import pyarrow as pa

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        from qtrade.backtest.cohort_attribution import attribute_trades, diagnose_signal, index_bars
        from qtrade.data.research_dataset import load_reviewed_cohort

        frames, events, delistings, audit = load_reviewed_cohort(args.study)
        if audit["input_sha256"] != original["input_sha256"] or events != frozen["resolved_events.json"]:
            raise ValueError("reviewed data no longer matches original run")
        by_day = index_bars(frames)
        del frames
        results = {}
        for name, period in protocol["periods"].items():
            result = frozen[f"{name}.json"]
            if result["period"] != period:
                raise ValueError("baseline period mismatch")
            results[name] = {"attribution": attribute_trades(result, by_day, events),
                             "signal": diagnose_signal(result, by_day, events, delistings)}
        divisor = 1024**2 if sys.platform == "darwin" else 1024
        sources = [Path(__file__), Path("src/qtrade/backtest/cohort_attribution.py")]
        summary = {"schema": "cohort_loss_attribution_v1", "baseline_sha256": protocol["baseline_sha256"],
                   "input_sha256": audit["input_sha256"], "protocol_sha256": digest(protocol_path),
                   "code_sha256": {str(p): digest(p) for p in sources},
                   "periods": {name: {"bridge": r["attribution"]["bridge"], "signal": r["signal"]["summary"]}
                               for name, r in results.items()},
                   "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                                   "numeric_threads": 1, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor},
                   "parameter_search": False, "network_calls": 0, "llm_calls": 0, "live_orders": False}
        args.output.mkdir(parents=True, exist_ok=False)
        for name, value in {"summary": summary, "protocol": protocol, **results}.items():
            with (args.output / f"{name}.json").open("x", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")
        with (args.output / "REPORT.md").open("x", encoding="utf-8") as stream:
            stream.write(report_text(results, summary))
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
