#!/usr/bin/env python3
"""Frozen, one-pass stock-selection assessment; no account backtests or network."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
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
STUDY = ROOT / "research/monthly_selection_v1"
PARENT = ROOT / "research/monthly_recent_entry_v1/continuation_01/protocol.json"
FILES = ["src/qtrade/backtest/monthly_selection.py", "scripts/study_monthly_selection.py",
         "tests/test_monthly_selection.py", "tests/test_monthly_selection_runner.py",
         "research/monthly_selection_v1/PROTOCOL.md"]


def digest(path: Path) -> str:
    if path.is_symlink() or path.stat().st_size > 32 * 1024**2:
        raise ValueError("Unexpected fingerprint path/size")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new(path: Path, value: dict | str) -> None:
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if len(content.encode()) > 32 * 1024**2:
        raise ValueError("Output size limit")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def protected_snapshot() -> dict:
    paths = [ROOT / p for p in ("AGENTS.md", "README.md", "pyproject.toml")]
    for folder in ("src", "tests", "scripts", "research", "data", "config", "logs"):
        paths.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {str(p.relative_to(ROOT)): (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) for p in paths}


def changed_files(before: dict) -> list[str]:
    after = protected_snapshot()
    return [p for p, stamp in before.items() if after.get(p) != stamp]


def no_network(event: str, args: tuple) -> None:
    if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg"}:
        raise RuntimeError("Network forbidden in offline research")


def forbid_execution(frame, event, arg):
    if event != "call":
        return
    filename, name = frame.f_code.co_filename, frame.f_code.co_name
    if ("/qtrade/backtest/" in filename and name.startswith("run_")) or (
        filename.endswith("/qtrade/execution/historical_account.py") and name in {"__init__", "trade", "begin_day"}
    ):
        raise RuntimeError("Account/strategy execution forbidden in score study")


def prepare_protocol() -> dict:
    from qtrade.backtest.monthly_selection import METHOD, PERIODS
    from qtrade.data.research_smc_inputs import SOURCES
    from qtrade.data.research_smc_inputs import STUDY as DATA
    from qtrade.data.research_smc_search_inputs import EVENT_AUDIT

    parent = json.loads(PARENT.read_bytes())
    source_hashes = {str(PARENT.relative_to(ROOT)): digest(PARENT)}
    for name, expected in parent["parent_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("Archived research changed: " + name)
    for name, expected in parent["input_sha256"].items():
        path = ROOT / SOURCES[name]
        if digest(path) != expected:
            raise ValueError("Frozen input changed: " + name)
        source_hashes[SOURCES[name]] = expected
    if digest(ROOT / EVENT_AUDIT) != parent["event_audit_sha256"]:
        raise ValueError("Reviewed events changed")
    source_hashes[EVENT_AUDIT] = parent["event_audit_sha256"]
    manifest = json.loads((ROOT / SOURCES["bars"]).read_bytes())
    if ([{"code": r["code"], "sha256": r["file_sha256"]} for r in manifest["records"]] != parent["selected"]
            or len(parent["selected"]) != 100):
        raise ValueError("Frozen universe changed")
    for record in manifest["records"]:
        if (record["file"] != f"bars/{record['code']}.parquet" or not 1 <= record["rows"] <= 1500
                or not "2020-01-02" <= record["first"] <= record["last"] <= "2024-12-31"):
            raise ValueError("Input outside permitted dates/path/size")
        name = f"{DATA}/normalization_v1/{record['file']}"
        if digest(ROOT / name) != record["file_sha256"]:
            raise ValueError("Bar fingerprint drift")
        source_hashes[name] = record["file_sha256"]
    for name in parent["baseline_paths"].values():
        source_hashes[name] = digest(ROOT / name)
    source_hashes.update(parent["parent_sha256"])
    hashes = {name: digest(ROOT / name) for name in FILES}
    verification = STUDY / "verification/checks.json"
    if verification.exists() and json.loads(verification.read_bytes())["tested_code_sha256"] != hashes:
        raise ValueError("Source changed after verification")
    return {"schema": "monthly_selection_v1", "method": METHOD, "periods": PERIODS,
            "baseline_paths": parent["baseline_paths"], "input_sha256": parent["input_sha256"],
            "selected": parent["selected"], "event_audit_sha256": parent["event_audit_sha256"],
            "source_sha256": source_hashes, "code_sha256": hashes,
            "verification_sha256": digest(verification) if verification.exists() else None,
            "budget": {"workers": 1, "numeric_threads": 1, "symbols": 100, "rows": 150000,
                       "seconds": 120, "rss_mib": 1024, "file_mib": 32},
            "account_backtests": 0, "strategy_changed": False, "parameter_search": False,
            "read_2025_prices": False, "llm_calls": 0, "network_calls": 0,
            "independent_out_of_sample": False}


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def verify() -> dict:
    import pytest

    class Gate:
        def __init__(self):
            self.passed = self.failed = self.skipped = 0

        def pytest_runtest_logreport(self, report):
            if report.failed:
                self.failed += 1
            elif report.skipped:
                self.skipped += 1
            elif report.when == "call" and report.passed:
                self.passed += 1

    directory = STUDY / "verification"
    if directory.exists():
        raise ValueError("Verification already exists")
    before, started, stream, gate = protected_snapshot(), time.monotonic(), io.StringIO(), Gate()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        code = pytest.main(["-q", "-p", "no:cacheprovider"], plugins=[gate])
    lint = subprocess.run([str(ROOT / ".venv/bin/ruff"), "check", ".", "--no-cache"], cwd=ROOT,
                          capture_output=True, text=True, timeout=120, check=False)
    with tempfile.TemporaryDirectory(prefix="selection-compile-") as cache:
        compiled = subprocess.run([sys.executable, "-m", "compileall", "-q", "src/qtrade", "tests", FILES[1]],
                                  cwd=ROOT, env=os.environ | {"PYTHONPYCACHEPREFIX": cache},
                                  capture_output=True, text=True, timeout=120, check=False)
    result = {"tests": vars(gate), "pytest_exit_code": int(code), "ruff_exit_code": lint.returncode,
              "compile_exit_code": compiled.returncode,
              "tested_code_sha256": {p: digest(ROOT / p) for p in FILES},
              "protected": {"checked": len(before), "changed": changed_files(before), "method": "metadata_only"},
              "measurement": {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": rss_mib()},
              "account_backtests": 0, "real_cohort_evaluations": 0, "network_calls": 0, "llm_calls": 0,
              "not_run": ["non_gating_format_mypy", "live_UI", "2025", "new_account_backtest"]}
    directory.mkdir(exist_ok=False)
    for name, content in (("pytest.log", stream.getvalue()), ("ruff.log", lint.stdout + lint.stderr),
                          ("compile.log", compiled.stdout + compiled.stderr)):
        write_new(directory / name, content)
    write_new(directory / "checks.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def tables(result: dict) -> dict[str, str]:
    def pct(value):
        return "不可算" if value is None else f"{value:.3%}"

    def num(value):
        return "不可算" if value is None else f"{value:.4f}"

    def ci(value, percent=False):
        return "不可算" if value is None else " ~ ".join((pct if percent else num)(v) for v in value)

    ic = ["# 表一：原动量评分的Rank IC", "", "| 区间 | 归档月/完整月 | 均值 | 标准差 | 正IC占比 | 均值95%区间 |",
          "| --- | ---: | ---: | ---: | ---: | --- |"]
    groups = ["# 表二：固定分组的月度经济收益", "",
              "税前、未扣交易费用/滑点的月度算术均值，不是组合累计收益。仅完整月，五组从低分到高分。", "",
              "| 区间 | Q1 | Q2 | Q3 | Q4 | Q5 | Q5-Q1 | 差值95%区间 | 原前5 | 合格截面 | 前5超额 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    concentration = ["# 表三：前5名相对合格截面的集中度", "",
                     "贡献为月均收益百分点，非账户元利润；扣除最大贡献不重配、不替补，不是新策略。", "",
                     "| 区间 | 前5超额均值 | 最大贡献股 | 其贡献 | 前三/所有正贡献 | 扣除最大后的差额 |",
                     "| --- | ---: | --- | ---: | ---: | ---: |"]
    for stage, p in result["periods"].items():
        s, label = p["summary"], "2021-2022" if stage == "development" else "2023-2024"
        m = s["means"]
        ic.append(f"| {label} | {s['calendar_months']}/{s['complete_months']} | {num(m.get('ic'))} | {num(s['ic_std'])} | "
                  f"{pct(s['positive_ic_fraction'])} | {ci(s['ci95'].get('ic'))} |")
        groups.append("| " + label + " | " + " | ".join(pct(m.get("Q" + str(g))) for g in range(1, 6))
                      + f" | {pct(m.get('spread'))} | {ci(s['ci95'].get('spread'), True)} | {pct(m.get('top5'))} | "
                      f"{pct(m.get('universe'))} | {pct(m.get('top5_excess'))} |")
        top = s["largest_excess_contributor"]
        concentration.append(f"| {label} | {pct(m.get('top5_excess'))} | {top[0] if top else '-'} | "
                             f"{pct(top[1] if top else None)} | {pct(s['top3_positive_contribution_share'])} | {pct(s['without_largest_excess'])} |")
    ic += ["", "## 逐月（未知未删除）", "", "| 期末 | 合格/已知 | 主IC | 已知子集IC（仅诊断） | 未纳入主表原因 |",
           "| --- | ---: | ---: | ---: | --- |"]
    for p in result["periods"].values():
        for m in p["months"]:
            ic.append(f"| {m['date']} | {m['eligible']}/{m['known']} | {num((m['metrics'] or {}).get('ic'))} | "
                      f"{num(m['known_subset_ic_diagnostic'])} | {m['primary_reason'] or '-'} |")
    for p in result["periods"].values():
        groups += ["", "## 覆盖与执行限制 " + "至".join(p["period"]), "", "```json",
                   json.dumps({k: p["summary"][k] for k in ("eligible_observations", "known_observations", "unknown_labels", "execution_flags")},
                              ensure_ascii=False, indent=2), "```",
                   "逐月各组人数、未知标签、完整资格名单见result.json；缺失月份不填零、不重新分组。"]
        concentration += ["", "## 逐股贡献 " + "至".join(p["period"]), "",
                          "| 股票 | 前5相对截面贡献 | 前5绝对收益贡献 |", "| --- | ---: | ---: |"]
        s = p["summary"]
        for code, value in s["excess_contributions"].items():
            concentration.append(f"| {code} | {pct(value)} | {pct(s['top5_absolute_contributions'].get(code, 0))} |")
    return {name: "\n".join(lines) + "\n" for name, lines in (
        ("TABLE_1_RANK_IC.md", ic), ("TABLE_2_GROUP_RETURNS.md", groups), ("TABLE_3_CONCENTRATION.md", concentration))}


def report(result: dict, metadata: dict) -> str:
    decision = ("值得提出一个后续组合实现方案，但尚未证明可交易净盈利。" if result["decision"].startswith("eligible_")
                else "证据不足，停止本轮动量改造；不再追加过滤、版本或回测。")
    lines = ["# 原动量选股能力：一次性结论", "", "## " + decision, "",
             "不是资金账户回测，没有新策略收益/成交/Sharpe/最大回撤；没有打开2025。",
             "完整月指原资格截面>=20股、所有经济标签可计算且排名有变化；未知月份保留在附录。",
             "经济标签并非实际可买卖收益，未扣费用/滑点/税，包含未到账/未上市权益估值。", ""]
    for p in result["periods"].values():
        lines += ["## " + "至".join(p["period"]), "", "```json", json.dumps(p["summary"], ensure_ascii=False, indent=2), "```"]
        lines += ["### 逐年描述（不单独筛选通过年份）", "", "```json",
                  json.dumps(p["years"], ensure_ascii=False, indent=2), "```"]
    lines += ["", "## 交付", "",
              "- [Rank IC](TABLE_1_RANK_IC.md)", "- [分组收益](TABLE_2_GROUP_RETURNS.md)",
              "- [集中度](TABLE_3_CONCENTRATION.md)", "- [完整逐月逐股记录](result.json)", "",
              "## 解释边界", "",
              "- 两段都已反复研究；区块bootstrap只是条件于现有样本的探索性区间，不是新的样本外或多次试验校正。",
              "- 不完整月整体排除主表，保留未知与覆盖率；完整月结果仍存在缺失选择限制。",
              "- 这是100股原合格正动量子截面，不是全市场、行业中性或已认证PIT股票池。",
              "- 高低组差是诊断，不是可卖空的A股多空组合。税前分组正收益不能当成扣费账户正收益。",
              "- 最大单股贡献也可能来自基准中下跌股，须同时查看前5绝对贡献，不能全部称为抓中赢家。",
              "- 保留原账务的登记/除权/支付/上市时序；份额为理论单位、无整数股限制和税准备金，明确区别于真实账务。",
              "- 本轮未改旧策略、账户、UI、缓存或配置；没有压力测试、新采集、AI调用或参数搜索。", "",
              "## 复现与验证", "",
              "固定口径在../PROTOCOL.md，源码/输入指纹在../protocol.json。run_01不允许覆盖或自动重跑。",
              "当前工作区直接阅读结果即可；复现需同指纹独立副本和另行授权，不新增本轮评估。", "",
              "```json", json.dumps(metadata, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def run(protocol: dict) -> dict:
    from qtrade.backtest.monthly_selection import evaluate
    from qtrade.data.research_smc_search_inputs import load_prefix

    output = STUDY / "run_01"
    output.mkdir(exist_ok=False)
    write_new(output / "STARTED.json", {"evaluations_started": 1, "account_backtests": 0})
    before, started = protected_snapshot(), time.monotonic()

    def check():
        if time.monotonic() - started > 120 or rss_mib() > 1024:
            raise RuntimeError("Research resource budget exceeded")

    try:
        sys.setprofile(forbid_execution)
        frames, events, endings, sessions, _ = load_prefix(ROOT, protocol, "exploration")
        check()
        archives = {s: json.loads((ROOT / p).read_bytes()) for s, p in protocol["baseline_paths"].items()}
        result = evaluate(archives, frames, events, endings, sessions, check_budget=check)
        del frames, archives
        check()
        sys.setprofile(None)
        changes = changed_files(before)
        drift = [p for p, h in (protocol["source_sha256"] | protocol["code_sha256"]).items() if digest(ROOT / p) != h]
        if changes or drift:
            raise ValueError("Protected evidence changed")
        metadata = {"decision": result["decision"], "evaluations_started": 1, "account_backtests": 0,
                    "archive_eligibility_and_top5_match": True, "contributions_reconcile": True,
                    "read_2025_prices": False, "network_calls": 0, "llm_calls": 0, "parameter_search": False,
                    "strategy_changed": False, "protected": {"checked": len(before), "changed": changes, "sha256_changed": drift},
                    "measurement": {"seconds": round(time.monotonic() - started, 3), "peak_rss_mib": rss_mib(),
                                    "workers": 1, "numeric_threads": 1},
                    "verification": json.loads((STUDY / "verification/checks.json").read_bytes()),
                    "not_run": ["new_backtest", "2025", "live_UI", "non_gating_format_mypy"]}
        write_new(output / "result.json", result)
        for name, content in tables(result).items():
            write_new(output / name, content)
        write_new(output / "REPORT.md", report(result, metadata))
        write_new(output / "metadata.json", metadata)
        return metadata
    except Exception as exc:
        sys.setprofile(None)
        write_new(output / "FAILED.json", {"error": type(exc).__name__ + ": " + str(exc),
                  "evaluations_started": 1, "account_backtests": 0, "automatic_retry": False,
                  "protected_changes": changed_files(before)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if (args.prepare and (STUDY / "protocol.json").exists()) or (not args.prepare and not args.verify and (STUDY / "run_01").exists()):
        parser.error("Existing evidence: no overwrite, rerun or automatic retry")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    sys.dont_write_bytecode = True
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600) if args.verify else (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    sys.addaudithook(no_network)
    with tempfile.TemporaryDirectory(prefix="qtrade-selection-") as temp:
        os.environ.update(QTRADE_CONFIG_DIR=temp, QTRADE_PATHS__DATA_DIR=temp, QTRADE_PATHS__CACHE_DIR=temp,
                          QTRADE_PATHS__LOG_DIR=temp, QTRADE_PATHS__DB_PATH=temp + "/test.sqlite", QT_QPA_PLATFORM="offscreen")
        import pyarrow as pa
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        if args.verify:
            checks = verify()
            if (checks["pytest_exit_code"] or checks["ruff_exit_code"] or checks["compile_exit_code"]
                    or checks["tests"]["skipped"] or not checks["tests"]["passed"] or checks["protected"]["changed"]):
                raise RuntimeError("Verification failed; do not freeze or evaluate")
            return
        checks = json.loads((STUDY / "verification/checks.json").read_bytes())
        if (checks["pytest_exit_code"] or checks["ruff_exit_code"] or checks["compile_exit_code"]
                or checks["tests"]["skipped"] or not checks["tests"]["passed"] or checks["protected"]["changed"]):
            raise RuntimeError("No valid pre-evaluation verification")
        protocol = prepare_protocol()
        if args.prepare:
            write_new(STUDY / "protocol.json", protocol)
            print(json.dumps({"prepared": str(STUDY / "protocol.json"), "stock_prices_decoded": 0}))
            return
        if protocol != json.loads((STUDY / "protocol.json").read_bytes()):
            raise ValueError("Protocol drift")
        print(json.dumps(run(protocol), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
