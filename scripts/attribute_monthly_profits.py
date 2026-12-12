#!/usr/bin/env python3
"""Attribute two frozen monthly archives once; no market-data or strategy imports."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import signal
import sys
import time
import types
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/monthly_momentum_v1"
DEST = STUDY / "profit_attribution_01"
OUT = DEST / "result"
SOURCE = ROOT / "src/qtrade/backtest/monthly_attribution.py"
TESTS = ROOT / "tests/test_monthly_attribution.py"
INPUTS = {
    "2021-2022": (STUDY / "run_01/development.json", "e61504179a6de7c0624c8b9cb9a4f3454b62674550cc5be12c5969acfc2a2708"),
    "2023-2024": (STUDY / "continuation_01/run_01/exploration.json", "4caffc51c4290ddfba592e6857aaeed09cb4e92723a576b97ca0254d33561bf3"),
}
GROUPS = {"no_positive": "未观察到正盈利", "positive_below_5pct": "曾盈利但不足5%",
          "positive_at_least_5pct": "曾盈利至少5%", "unobserved": "缺少解锁后有效收盘观察"}
STATUSES = {"closed": "已结束", "pending_at_boundary": "期末待退出", "open_no_exit": "持有未触发退出"}
PARTS = {"peak_to_first_review": "峰值至首次月末复核", "first_review_to_exit_signal": "首次复核至退出信号",
         "exit_signal_to_first_attempt": "信号至首次卖出尝试", "first_attempt_to_close": "首次尝试至平仓",
         "post_close_entitlements": "平仓后权益确认"}


def money(v: object) -> str:
    return "—" if v is None else f"{v:,.2f}"


def percent(v: object) -> str:
    return "—" if v is None else f"{v:.2%}"


def write_new(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


def tables(results: dict) -> dict[str, str]:
    one = ["# 表一：全部成交股票的收益贡献", "", "按每段股票净贡献降序。未成交股票贡献为零，未列入；没有改动100股股票池。",
           "两段分别从10万元起步。未完成贡献包含剩余估值及相关权益，不等于已兑现利润。", "",
           "| 区间 | 股票 | 已完成/未完周期 | 已完成净贡献 | 未完成净贡献 | 总净贡献 |",
           "|---|---|---:|---:|---:|---:|"]
    two = ["# 表二：全部持仓周期的盈利路径", "", "峰值为持股期间解锁后、非停牌指示估值的收盘净贡献，非盘中最高价/保证成交价。",
           "含手续费、已生效分红及税预留；送股按真实归档数量估值，支付分红不重复计入。",
           "峰值比例除以本周期初始含费买入支出。5%只是固定描述分组，不是退出条件。",
           "未平仓结果与已完成交易分开；峰值减终值可以为负，不截零。", "",
           "| 区间 | 股票 | 买入 | 平仓/期末状态 | 最终净贡献 | 有效收盘峰值 | 峰值/初始投入 | 峰值日期 | 全部收盘峰值 | 分组 | 峰值减终值 |",
           "|---|---|---|---|---:|---:|---:|---|---:|---|---:|"]
    three = ["# 表三：全部持仓周期的退出记录与亏损回吐拆分", "",
             "金额拆分仅针对有正有效峰值、最终亏损的已完成周期。空值表示不适用，不能读成零。",
             "各段为带符号差额，负值表示恢复。首次尝试全部成交时为实际净卖款；部分成交时包含当日剩余持仓收盘估值。",
             "首个复核日仍入选，表明原规则决定续持，不证明当时已能知道未来的趋势失效。",
             "期末待退出没有区间内执行机会，不算失败/漏单；峰值回吐不等于可挽回利润。", "",
             "| 区间 | 股票/买入日 | 状态 | 峰值日 | 首个复核 | 其后续持复核数 | 退出信号 | 首次尝试 | 间隔交易日 | 失败/部分成交 | 峰值至复核 | 复核至信号 | 信号至尝试 | 尝试至平仓 | 平仓后权益 | 拆分状态 |",
             "|---|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, r in results.items():
        for s in r["symbols"]:
            one.append(f"| {name} | {s['code']} | {s['closed_cycles']}/{s['open_cycles']} | "
                       + " | ".join(money(s[k]) for k in ("closed_pnl", "open_pnl", "net_pnl")) + " |")
        s = r["summary"]
        one.append(f"| {name} | **合计** | {s['closed_cycles']}/{s['open_cycles']} | "
                   + " | ".join(money(s[k]) for k in ("closed_pnl", "open_pnl", "account_pnl")) + " |")
        for c in r["cycles"]:
            peak, all_peak, e = c["peak"], c["all_marks_peak"], c["exit"]
            two.append(f"| {name} | {c['code']} | {c['opened']} | {c['closed'] or STATUSES[e['status']]} | "
                       f"{money(c['net_pnl'])} | {money(peak['pnl'] if peak else None)} | "
                       f"{percent(c['peak_return_on_initial_cost'])} | {peak['date'] if peak else '—'} | "
                       f"{money(all_peak['pnl'] if all_peak else None)} | {GROUPS[c['profit_group']]} | "
                       f"{money(c['peak_to_end_pnl_change'])} |")
            parts = e["decomposition"] or {}
            three.append(f"| {name} | {c['code']} / {c['opened']} | {STATUSES[e['status']]} | "
                         f"{peak['date'] if peak else '—'} | {e['first_review_after_peak'] or '—'} | "
                         f"{e['retained_reviews_after_peak']} | {e['trigger'] or '—'} | {e['first_attempt'] or '—'} | "
                         f"{e['first_attempt_session_lag'] if e['first_attempt_session_lag'] is not None else '—'} | "
                         f"{e['failed_attempts']}/{e['partial_attempts']} | "
                         + " | ".join(money(parts.get(k)) for k in PARTS) + f" | {e['decomposition_status']} |")
    return {"TABLE_1_CONTRIBUTIONS.md": "\n".join(one), "TABLE_2_PATHS.md": "\n".join(two),
            "TABLE_3_EXITS.md": "\n".join(three)}


def report(results: dict, meta: dict) -> str:
    lines = ["# 月度动量盈利来源与回吐：归档归因摘要", "",
             "本次仅加总既有成交和估值，不重新运行策略，不计算假想止盈/止损收益。", "",
             "完整三表：[收益贡献](TABLE_1_CONTRIBUTIONS.md)、[持仓路径](TABLE_2_PATHS.md)、[退出记录](TABLE_3_EXITS.md)。"]
    for name, r in results.items():
        s = r["summary"]
        lines += ["", f"## {name}", "",
                  f"账户净贡献{money(s['account_pnl'])}元 = 已完成{money(s['closed_pnl'])} + 未完成{money(s['open_pnl'])}。",
                  f"按股票总净贡献计算，前三大正贡献占全部正贡献{percent(s['top_three_positive_symbol_share'])}，"
                  f"全部正贡献合计{money(s['positive_symbol_pnl_sum'])}元。不是占账户净利润的比例。",
                  f"已完成{s['closed_cycles']}个周期，未完成{s['open_cycles']}个周期。",
                  "", "已完成亏损周期的固定分组："]
        for g in s["loss_groups"]:
            lines.append(f"- {GROUPS[g['group']]}：{g['cycles']}笔，合计净贡献{money(g['net_pnl'])}元，"
                         f"各自正峰值合计{money(g['positive_peak_sum'])}元。")
        lines += ["", "曾有正有效收盘峰值、最终亏损周期的带符号拆分："]
        for k, label in PARTS.items():
            lines.append(f"- {label}：{money(s['exit_decomposition'].get(k, Decimal(0)))}元。")
        lines += [f"卖出失败{s['failed_sell_attempts']}次，部分成交{s['partial_sell_attempts']}次。",
                  f"逐日核对{s['daily_reconciliations']}天，已完成周期账务核对{s['closed_reconciliations']}笔。"]
    lines += ["", "## 解释限制", "",
              "峰值是事后描述，不能按该价构造可实现收益。个股峰值发生在不同日期，合计不是组合最大回撤。",
              "收盘净贡献未扣一笔假想卖出费，未平仓估值不是兑现净款；除权应收计一次，支付不再计收益。",
              "没有行业/风格中性化，没有独立市场状态归因；不能据此断言某一年属于某种市场环境。",
              "2020-2024已被研究；股票池时点性、次级公司行动来源和日线成交假设等旧限制仍在。",
              "不能事后剔除亏损股票、拼接两段独立账户或保证修改规则能盈利。", "",
              "## 隔离与资源", "",
              f"分析单进程，{meta['measurement']['seconds']:.3f}秒，峰值RSS {meta['measurement']['peak_rss_mib']:.2f} MiB。",
              "只读两个固定SHA256的结果文件；前后指纹相同。文件访问白名单限制写入到新result目录。",
              "审计钩子禁止网络/子进程；不导入qtrade包、pandas、行情适配器或回测引擎。",
              "回测增加0、AI调用0、2025行情读取0、参数搜索0。详细输入和代码指纹见metadata.json。"]
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) != 1 or OUT.exists():
        raise SystemExit("No arguments or overwrites allowed; this output already exists or arguments were supplied")
    started = time.monotonic()
    sources = [Path(__file__).resolve(), SOURCE, TESTS, DEST / "PROTOCOL.md"]
    allowed = set(sources + [p for p, _ in INPUTS.values()])
    accessed = set()

    def guard(event: str, args: tuple) -> None:
        if event.startswith("socket.") or event in {"subprocess.Popen", "os.system", "os.posix_spawn", "os.fork"}:
            raise PermissionError("Offline attribution: network/process action forbidden")
        if event in {"os.remove", "os.rename", "os.rmdir", "os.truncate"}:
            raise PermissionError("Attribution cannot remove/replace existing files")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            write = bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if write and not p.is_relative_to(OUT):
                raise PermissionError(f"Write outside new output: {p}")
            if p.is_relative_to(ROOT) and p not in allowed and not p.is_relative_to(OUT):
                raise PermissionError(f"Read outside archive/source whitelist: {p}")
            if not write and p in allowed:
                accessed.add(str(p.relative_to(ROOT)))

    sys.addaudithook(guard)
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("120 second budget")))
    signal.alarm(120)

    def check_budget() -> None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
        if rss > 512 or time.monotonic() - started > 120:
            raise RuntimeError("Attribution resource budget exceeded")

    frozen = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    module = types.ModuleType("isolated_archive_attribution")
    exec(compile(SOURCE.read_text(), str(SOURCE), "exec"), module.__dict__)
    results = {}
    for name, (path, sha) in INPUTS.items():
        if path.stat().st_size > 4 * 1024**2:
            raise ValueError("Input byte budget exceeded")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Frozen result changed: {name}")
        frozen[str(path.relative_to(ROOT))] = sha
        results[name] = module.attribute(json.loads(raw), check_budget)
    for rel, sha in frozen.items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != sha:
            raise ValueError("Input/source changed during analysis")
    check_budget()
    meta = {"schema": "monthly_profit_attribution_v1", "sha256": frozen,
            "read_files": sorted(accessed), "input_hashes_unchanged": True,
            "backtests_added": 0, "llm_calls": 0, "network_calls": 0,
            "read_2025_prices": False, "parameter_search": False, "strategy_changed": False,
            "measurement": {"seconds": round(time.monotonic() - started, 3), "workers": 1,
                            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                            / (1024**2 if sys.platform == "darwin" else 1024)}}
    rendered = tables(results)
    rendered["REPORT.md"] = report(results, meta)
    OUT.mkdir(exist_ok=False)
    for name, content in rendered.items():
        write_new(OUT / name, content)
    write_new(OUT / "attribution.json", json.dumps(module.json_ready(results), ensure_ascii=False, allow_nan=False, indent=2))
    meta["measurement"]["seconds"] = round(time.monotonic() - started, 3)
    check_budget()
    write_new(OUT / "metadata.json", json.dumps(meta, ensure_ascii=False, indent=2))
    signal.alarm(0)
    print(json.dumps({name: module.json_ready(r["summary"]) for name, r in results.items()}, ensure_ascii=False, indent=2))
    print(json.dumps(meta["measurement"]))


if __name__ == "__main__":
    main()
