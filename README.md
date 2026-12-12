# qtrade — A 股 LLM 多 Agent 量化交易平台

基于 DeepSeek 和 LangGraph 的多 Agent 决策框架，目标市场为 A 股，决策频率为日级。

> **状态**：Phase 0 / 早期开发中。**严禁直接用真实资金运行**。先通过回测和模拟盘验证至少 1–3 个月。

## 设计要点

- **多 Agent 协作**：技术分析师、舆情分析师、多空研究员辩论、决策合成。
- **硬风控**：风控规则可否决任意 Agent 决策，硬编码上限不可被 LLM 绕过。
- **三段式工作流**：回测 → 模拟盘 → 小额实盘，每段需独立通过验收标准。
- **可观测性**：每次 Agent 决策、每笔订单都进 SQLite 审计日志，可完整复盘。

## 目录结构

```
src/qtrade/
├── core/         # 配置 / 日志 / 交易日历 / 异常
├── data/         # 数据适配器 + Parquet 缓存
├── persistence/  # SQLAlchemy 模型 + DB 初始化
├── strategies/   # 策略库（technical / ml / llm）
├── llm/          # DeepSeek 客户端 + 缓存 + 重试
├── execution/    # OMS / 持仓 / 资金 / Broker 适配
├── risk/         # 风控引擎（pre/in/post trade）
├── backtest/     # 回测引擎 + 指标
├── monitoring/   # 告警 + 审计日志
├── ui/           # PySide6 桌面应用
└── cli.py        # 命令行入口
scripts/          # 一次性脚本（init_db / download / demo）
config/           # YAML 配置
tests/            # 单元 / 集成测试
```

## 快速开始

```bash
# 1. 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. 安装
pip install -e ".[dev]"

# 3. 配置环境变量
cp .env.example .env
# 填入 DEEPSEEK_API_KEY 等

# 4. 初始化数据库
python scripts/init_db.py

# 5. 下载历史数据（默认沪深 300 成分股近 2 年日线）
python scripts/download_history.py --symbols 600519 000001 --start 2023-01-01

# 6. 跑一个回测 demo（双均线策略，不依赖 LLM）
python scripts/run_backtest_demo.py

# 7. 做一次因子组合时间留出验证（固定参数，不依赖 LLM）
qtrade factor-portfolio-validate --factor ret_20 \
  --symbol 000001 --symbol 600519 \
  --start 2024-01-01 --split-date 2025-01-01 --end 2026-04-30 \
  --window 20 --select-count 1 --rebalance-days 5

# 8. 做固定参数滚动样本外验证（连续账户结果 + 独立折稳定性，不依赖 LLM）
qtrade factor-portfolio-walk-forward --factor ret_20 \
  --symbol 000001 --symbol 600519 \
  --start 2024-01-01 --end 2026-04-30 \
  --train-days 365 --test-days 120 --step-days 120 \
  --window 20 --select-count 1 --rebalance-days 5

# 9. 固定评估区间，检查全部调仓起始偏移（不从结果中挑最佳偏移）
qtrade factor-portfolio-offset-stress --factor ret_20 \
  --symbol 000001 --symbol 600519 \
  --start 2024-01-01 --evaluation-start 2025-01-01 --end 2026-04-30 \
  --window 20 --select-count 1 --rebalance-days 5

# 10. 固定参数与全部调仓相位，测试多档滑点成本
qtrade factor-portfolio-cost-stress --factor ret_20 \
  --symbol 000001 --symbol 600519 \
  --start 2024-01-01 --evaluation-start 2025-01-01 --end 2026-04-30 \
  --window 20 --select-count 1 --rebalance-days 5 \
  --fee-bps 3 --slippage-bps 1 --slippage-bps 5 \
  --slippage-bps 10 --slippage-bps 20

# 11. 打开桌面 UI（可选）
qtrade ui
```

参数网格、因子挖掘/分层/回测、walk-forward 和因子组合命令，默认按 16GB
内存的单机环境设置保守护栏：最多 30 个标的、
预计 100,000 行历史样本、预计 2,000,000 行重复扫描。命令启动时会显示工作量、
内存粗估和本地日线缓存覆盖情况。当前技术策略、因子策略和回测引擎采用
固定窗口或增量计算，因此按实际 K 线访问次数线性估算；超限时会在联网或
回测前停止。只有确认机器
可承受时，才应显式调高 `--max-symbols`、`--max-estimated-rows` 或
`--max-row-visits`。

### 横截面因子研究口径

`factor-mine` 需要至少 3 个不同标的；`factor-layer` 需要至少
`max(3, groups)` 个不同标的。单只股票的历史策略测试使用 `factor-backtest`，
不要把单股时间序列相关性当成横截面 IC。

- IC / Rank IC 在每天的股票截面内计算，再按日期等权平均；无效日期不当作 0。
- 分组也在每天独立完成，同值不强行拆分；组数不足的日期跳过。报告显示有效
  IC/分组天数，`nan` 表示不可计算。默认 Top-Bottom 需要每日完整 5 组。
- 不同候选因子共用日期切分边界；训练标签的结束日期必须严格早于验证开始日，
  跨界标签会剔除，因此实际训练样本数不一定正好占 `train_ratio`。
- 默认按 `train_rank_ic_abs` 排序。保留的 `test_*` 字段代表验证集；显式按它们
  排序仅用于探索。根据验证结果修改因子、方向、窗口或股票池后，必须另留未查看的
  最终测试区间，不能把这份验证报告称为独立样本外结论。
- 当前标签为未来 N 根可用日线的收盘到收盘收益，缺失交易日可能使实际跨度更长。
  它不是下单后的成交收益；Top-Bottom 未扣成本、未计涨跌停/停牌等可交易性。
  Top 成员变化率是相邻有效日股票集合变化的诊断值，不是实际成交换手率。

新报告标记 `daily_cross_section_v2`，不能直接与旧版跨日期混合排名的数值比较。
以上命令不调用 LLM、不提交订单；正式研究还需固定历史股票池、检查数据覆盖与复权，
并在独立区间验证包含交易成本的组合表现。

当前的小规模研究方案及只读数据审计见
[A 股短期反转研究 V1](research/short_term_reversal/README.md)。
可用 `.venv/bin/python scripts/audit_research_data.py` 重查本地数据；不会联网补缓存，
也不会修改数据库或调用付费 AI。
固定方案的训练/验证诊断可运行 `.venv/bin/python scripts/run_reversal_research.py --markdown`。
输入指纹变化时会中止，不自动刷新缓存；不会计算保留测试段，报告也不代表可成交的策略收益。
固定组合费用对照可运行 `.venv/bin/python scripts/run_reversal_portfolio.py --markdown`。
它只读离线数据，对比同池等权与 0/10/30bp 成本情景；复权及真实可成交性仍未完全核验。
训练/验证段另有 21 只股票的[原始价格与公司行动证据复核](research/short_term_reversal/evidence_review_2026-11-05.md)。
可运行 `.venv/bin/python scripts/audit_reversal_evidence.py --bundle research/short_term_reversal/evidence_2026-11-05`
离线重查；日线完整不表示所有公司行动或历史可成交性已通过核验。

## 前向观察技术策略信号

在接入模拟成交前，可以只观察技术策略的实时信号：

```bash
# 交易时段持续观察，默认每 5 分钟决策一次
qtrade observe --strategy ma_cross --symbol 000001

# 调试一次；参数只能给单值，不能在观察命令里跑网格
qtrade observe --strategy bollinger --symbol 000001 \
  --param window=20 --param num_std=2.0 --once
```

`observe` 只支持本地技术策略，不调用 DeepSeek，不创建 OMS 或限价单管理器，
也不会提交模拟或真实订单。初始资金只用于计算策略建议数量。每次信号、行情来源、
跳过原因都会写入 SQLite tick 审计记录，并可在 UI「运行日志」中选择标记为“观察”的
run 查看；观察 run 不会出现在账户、持仓或绩效页面。

## 用 LLM 多 Agent 决策

1. 注册 + 充值（最少 1 元）：https://platform.deepseek.com
2. 拿到 API key 填进 `.env`：
   ```
   DEEPSEEK_API_KEY=sk-xxxxx
   ```
3. 跑一次决策（不下单，纯调试 / 看 token 成本）：
   ```bash
   qtrade decide 600519 --lookback-days 120
   ```
4. 在桌面 UI 的「Agent 决策」tab 里点任意一行可看 5 个 Agent 的完整 trace。
5. 让 LLM 直接驱动模拟盘：
   ```bash
   qtrade run-paper --strategy llm --symbol 600519 --once
   qtrade run-paper --strategy llm --symbol 600519 --interval-seconds 10 --decision-interval-minutes 15
   ```

启动 `llm` 模拟盘前，CLI 会检查 `DEEPSEEK_API_KEY`、prompt 版本、辩论轮数和仓位参数。
LLM 只输出交易意图，真实执行前仍会经过行情新鲜度、价格偏离保护、现金/持仓/T+1 和硬风控检查。

**成本预估**：单次完整 5-Agent 决策约 ¥0.05–0.20。日级策略 10 只票一天 ¥0.5–2，月成本约 ¥10–60。

## 路线图

| Phase | 内容 | 状态 |
|-------|------|------|
| 0 | 工程基础（配置/日志/数据库/CLI） | ✅ 完成 |
| 1 | 实时盯盘 LiveRunner + Scheduler + UI 实时联动 | ✅ 完成 |
| 2 | K 线 / 回测 UI 表单化 + LLM 多 Agent 跑通 + 测试 | ✅ 完成 |
| 3 | 多策略并行（独立账户） + 业绩对比 + 告警 + 后台守护 | ✅ 完成 |
| 4 | LLM Agent 深度优化（research 数据 + 多轮辩论 + Prompt A/B） | ✅ 完成 |
| 5 | 接入真实券商 + 小额实盘 | ⚪ 待开始 |
| 6 | ML 因子 / 舆情深度抽取 | ⚪ 待开始 |

## 重要警告

1. 量化策略历史回测好不等于未来赚钱，**不要依赖回测结果做投资决策**。
2. LLM Agent 可能产生幻觉，**所有"事实"必须来自工具调用，不能信赖模型内部记忆**。
3. A 股 T+1、涨跌停、停牌、退市规则已在回测中建模，但实盘仍可能与回测有偏差。
4. 本项目不构成任何投资建议，作者不对使用本项目造成的任何损失负责。
