# qtrade | A 股多因子研究与统计建模

**低成交额股票的收益优势有多稳定？** 从 677 列量价特征出发，我在沪深 A 股动态股票池上分别检验股票排序、风格暴露和扣费后的组合表现。研究发现：低成交额因子 G150 的排序能力跨年为正，但匹配市值和上市板块后，组合并未表现出稳定的独立超额收益。

[研究方法与结果](docs/g150/README.md) · [前向选择](scripts/study_base_forward.py) · [风险归因](scripts/attribute_g150_common.py) · [组合配置](src/qtrade/strategies/research_sleeve_mpt.py) · [快速开始](#快速开始)

## 从选股到组合

- **筛选与建模**：先在 200 股样本中分离滞后输入、检查覆盖率，对 318 列核心候选做 Spearman 秩相关分析与层次聚类，得到 163 个代表因子。再加入两种市值、G150 与 Amihud，在扩展股票池的 2020–2023 年 **683,474 条股票×日期观测**上检验增量信息。Ridge 前向选择的五条路径均未通过预设标准，后续单独复核基准因子。
- **跨年预测**：2024 年 1 月至 2026 年 9 月 24 日，低 G150 对未来 20 个交易日含权收益的平均 **Rank IC 为 0.1121**，非年化 **ICIR 为 0.5812**，120 期中 86 期为正（71.67%）。每 5 个交易日采样，预测窗口重叠，正 IC 比例并非交易胜率。
- **组合风险**：将部分初始资金分配给高成交额股票中的低波动策略，比较减小回撤需要放弃多少收益。每组 100 万元独立起步，按账户可用现金模拟成交。两个子账户此后不互相划款，权重随净值漂移。

### 历史复核：2024-01-02 至 2026-09-24

| 组合 | 初始资金 G150 / 低波动 | 扣费后复合年化 | 最大回撤 | 年化夏普 | 平均股票仓位 |
|:---|---:|---:|---:|---:|---:|
| 单独 G150 | 100% / 0% | 25.71% | 29.91% | 1.055 | 72.17% |
| 等权 | 50% / 50% | 19.13% | 12.91% | 1.269 | 72.28% |
| **逆波动率** | **42.59% / 57.41%** | **17.87%** | **10.33%** | **1.271** | **72.40%** |
| 最小方差 | 22.98% / 77.02% | 15.04% | 7.28% | 1.233 | 72.65% |
| 受限最大夏普 | 80% / 20% | 23.50% | 23.22% | 1.154 | 71.42% |

![G150 与逆波动率组合的扣费后月末累计收益，以及按每日净值计算的各月最深回撤](docs/g150/comparison.svg)

**如何解读**：逆波动率组合比等权组合少了 2.58 个百分点的最大回撤，也少了 1.26 个百分点的年化收益，夏普几乎持平。权重由 2020–2023 年数据估计；研究按原标准保留等权，逆波动率是用于展示风险取舍的对照，非事前胜出方案。历史区间曾被多轮研究使用，2026 年不是完整年度。这些数字来自模拟，不是实盘业绩或全新盲测。

只需 Python 3.10+ 标准库即可从[公开汇总表](docs/g150/README.md#复算方法)复算前述 IC、年化收益、回撤和夏普，无需账户、联网或原始行情：

```bash
python3 scripts/check_g150_summary.py
```

## 早期研究：200 只股票的正则化对照

<details>
<summary>OLS 与 Elastic Net：2025 年样本外对照（不同股票池、账户和交易规则）</summary>

**对同一组量价特征做正则化，能否改善选股？** 在 200 只 A 股的固定历史样本中，我用 OLS 作对照，把模型的排序能力、组合扣费收益和实际持仓金额分开检验。

[原始验收决定](research/ashare_elastic_decision_v1/REPORT.md) · [2025 样本外分析](docs/elastic-holdout-2025.md)

两套模型均使用 2022 年拟合并冻结的系数。每个历史模拟账户从 **350 万元** 独立起步，按全年总本金计算收益，未使用杠杆。2025 年各回放一次，没有重新选参。

| 指标 | OLS | Elastic Net |
|:---|---:|---:|
| 非零系数 | 18 | 11 |
| 扣费后年度收益率 | 8.99% | **19.94%** |
| 最大回撤（收盘净值） | 7.45% | **3.93%** |
| 年化夏普比率 | 0.91 | **2.21** |
| 年化波动率 | 10.41% | 8.70% |
| 平均持仓比例 | 42.73% | 44.55% |
| 平均 Rank IC | 0.0699 | 0.0855 |
| 控制总市值、流通市值后的偏 Rank IC | 0.0610 | 0.0792 |

![2025 年两账户月末累计净收益：Elastic Net 19.94%，OLS 8.99%。回撤按日计算。](docs/elastic-holdout-2025.svg)

**收益差不等于选股收益。** Elastic Net 比 OLS 多赚 38.31 万元。将每天隔夜和日内的持股金额分别匹配后，共同金额部分的净差只有 **11.89 万元（31%）**，其余来自仓位差异。图中只展示月末，不能用图上的折线估算日度回撤。

> **研究结论：保留结果，不晋级。** 2024 年验证未通过，模型已封版。2025 年是封版后另做的一次描述性样本外对照，四项标准通过三项。11 期中剔除 Rank IC 最高的两期后，均值只剩 0.00007。结果不足以证明稳定的独立选股优势，也不是实盘业绩。

### 研究方法

1. **因子库与去重。** 参考 Qlib Alpha158、Alpha360、WorldQuant Alpha101、国泰君安 Alpha191 和券商公开研究等，构建 677 列特征。其中 350 列是新增滞后输入，另有 9 列未达覆盖标准。对其余 318 列按逐期 Spearman 相关系数绝对值的均值做层次聚类，选出 163 个代表列。代表列按组内相似度选择，不使用未来收益。[建库方案](research/ashare_factor_atlas_v1/PLAN.md) · [聚类实现](src/qtrade/backtest/factor_clustering.py)
2. **从单因子到统计模型。** 单因子复核没有产生达标候选。进一步拆解 W036 的量价关系和均线位置，研究其中的基准模型。最终比较使用同一组 **18 个输入**，包括市值、20/120 日涨跌、波动率、成交活跃度、价格形态及二次项，并非直接从 677 列中挑选收益最高的 18 列。[特征构造](src/qtrade/strategies/research_w036_e.py) · [建模代码](src/qtrade/strategies/research_regularization.py)
3. **按时间验证。** 预测次日开盘至第 21 个交易日开盘的含权收益截面排名。2021 年预热，2022 年按信号日等权，以五折扩展窗口比较 OLS、Ridge、Lasso 和 Elastic Net，剔除标签尚未结束的训练期。2023 年开发复核，2024 年跨年验证，2025 年只做冻结对照。[验证设计](research/ashare_baseline_regularization_v1/PLAN.md) · [判定标准](research/ashare_elastic_decision_v1/PLAN.md)
4. **从排序到成交。** 每 20 个交易日收盘排名取前 20 只，次日按未复权开盘价模拟。计入最低佣金、滑点、印花税、过户费和分红税预留，处理 T+1、涨跌停、停牌、前日成交量限制、失败重试和期末清仓。[模拟成交](src/qtrade/backtest/batch_swing.py) · [等金额归因](src/qtrade/backtest/elastic_selection.py)

</details>

公开仓库提供研究代码、方法、汇总结果和构造测试。行情原始响应、股本与分派明细、因子矩阵、逐笔账本、数据库和个人配置不随本次更新发布。部分历史研究笔记引用本地归档，未包含这些输入时不能直接复跑完整研究。

## 平台功能

除离线研究外，项目还提供行情监控、PySide6 桌面界面和 PaperBroker 模拟交易。DeepSeek / LangGraph 是可选模块，**不参与上述因子建模和回测**。默认不连接真实券商。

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
scripts/          # 数据核验、研究实验、账务归因及演示
research/         # 研究协议、历史判定与方法记录
config/           # YAML 配置
tests/            # 单元 / 集成测试
```

## 快速开始

```bash
# 1. 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. 安装开发和统计建模依赖（包括 SciPy、scikit-learn）
pip install -e ".[dev,ml]"

# 3. 离线构造测试，无需行情、数据库或 API 密钥
python -m pytest -q tests/test_base_forward.py tests/test_g150_interaction.py \
  tests/test_g150_frontier.py tests/test_g150_cal.py tests/test_g150_summary.py \
  tests/test_batch_swing.py tests/test_elastic_selection.py
```

这组测试检查标签时间边界、量价交互、组合权重、利率对齐、公开指标、分批成交与等金额归因。依赖本地公告的专项样例在缺档时跳过，构造样例仍执行。完整测试套件还包含读取本地归档的旧版反转与月度动量等历史回归测试，仅克隆公开仓库时会因缺少相应文件而失败。

<details>
<summary>平台演示：初始化、行情下载、回测命令与桌面 UI</summary>

以下是通用平台示例，不会复现上面的冻结研究。下载步骤需要联网，仅在新环境中创建本地配置。

```bash
# 可选：仅在启用 LLM 时填写密钥
cp -n .env.example .env

# 4. 初始化数据库
python scripts/init_db.py

# 5. 下载示例标的的历史数据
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

</details>

参数网格、因子挖掘/分层/回测、walk-forward 和因子组合命令，默认按 16GB
内存的单机环境设置保守护栏：最多 30 个标的、
预计 100,000 行历史样本、预计 2,000,000 行重复扫描。命令启动时会显示工作量、
内存粗估和本地日线缓存覆盖情况。当前技术策略、因子策略和回测引擎采用
固定窗口或增量计算，因此按实际 K 线访问次数线性估算；超限时会在联网或
回测前停止。只有确认机器
可承受时，才应显式调高 `--max-symbols`、`--max-estimated-rows` 或
`--max-row-visits`。

### 通用 CLI 的横截面研究口径

下述规则针对 `factor-*` 通用命令，区别于前述使用开盘到开盘标签的专项研究。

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

1. 仅在需要调用外部模型时启用。请求可能产生费用。
2. 在本地 `.env` 设置 `DEEPSEEK_API_KEY`，不要提交真实密钥。
3. 跑一次决策（不下单，纯调试 / 看 token 成本）：
   ```bash
   qtrade decide 600519 --lookback-days 120
   ```
4. 在桌面 UI 的「Agent 决策」tab 里点任意一行可看 5 个 Agent 的完整 trace。
5. 将交易意图交给规则风控，通过后进入模拟盘：
   ```bash
   qtrade run-paper --strategy llm --symbol 600519 --once
   qtrade run-paper --strategy llm --symbol 600519 --interval-seconds 10 --decision-interval-minutes 15
   ```

启动 `llm` 模拟盘前，CLI 会检查 `DEEPSEEK_API_KEY`、prompt 版本、辩论轮数和仓位参数。
LLM 只输出交易意图，真实执行前仍会经过行情新鲜度、价格偏离保护、现金/持仓/T+1 和硬风控检查。

## 平台路线图

| Phase | 内容 | 状态 |
|-------|------|------|
| 0 | 工程基础（配置/日志/数据库/CLI） | ✅ 完成 |
| 1 | 实时盯盘 LiveRunner + Scheduler + UI 实时联动 | ✅ 完成 |
| 2 | K 线 / 回测 UI 表单化 + LLM 多 Agent 跑通 + 测试 | ✅ 完成 |
| 3 | 多策略并行（独立账户） + 业绩对比 + 告警 + 后台守护 | ✅ 完成 |
| 4 | LLM Agent 深度优化（research 数据 + 多轮辩论 + Prompt A/B） | ✅ 完成 |
| 5 | 接入真实券商 + 小额实盘 | ⚪ 待开始 |
| 6 | 因子聚类、正则化建模与样本外验证 | 已完成本轮研究，未通过晋级标准 |
| 7 | 动态股票池、G150 风格归因与双策略资金配置 | 历史复核完成，保留研究对照 |

## 重要警告

1. 量化策略历史回测好不等于未来赚钱，**不要依赖回测结果做投资决策**。
2. LLM Agent 可能产生幻觉，**所有"事实"必须来自工具调用，不能信赖模型内部记忆**。
3. A 股 T+1、涨跌停、停牌、退市规则已在回测中建模，但实盘仍可能与回测有偏差。
4. 本项目不构成任何投资建议，作者不对使用本项目造成的任何损失负责。
