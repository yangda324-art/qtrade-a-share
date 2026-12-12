# 月末买入、每日退出复核：有限实验结果

状态：`stopped_execution_error`。

只改变退出排名复核频率。月末买入、原长动量评分、仓位、风险、成交、费用和重试规则均保留。
原版本仅读归档，不重跑。两段独立初始化，不拼接净值；2020-2024不是全新样本外。

| 阶段 | 版本 | 净收益 | 最大回撤 | 买入/完成 | 次日退出 | 平均持有日 | 费用/滑点元 |
|---|---|---:|---:|---:|---:|---:|---:|
| development | 未运行/未成功产出 | - | - | - | - | - | - |
| exploration | 未运行/未成功产出 | - | - | - | - | - | - |
| exploration_stress | 未运行/未成功产出 | - | - | - | - | - | - |

门槛：前两段扣费正收益、最大回撤<=25%、至少20笔完成交易、无未知估值。
压力场景须扣费正收益、无未知估值。失败立即停止；不追加候选。

## 各阶段门槛

```json
{}
```

## 边界与交付

- comparison.json包含同口径指标、全部股票净贡献与原前三大正贡献股票的入场匹配记录。
- 同日买入不保证股数相同；股数、现金和后续路径可能变化，贡献差不是单笔提前退出的纯因果效应。
- 期末未完周期按原估值保留，不虚构平仓。费用和模型滑点已计入收益，不重复扣减。
- 可能发生买入后次日退出：月末收盘后排名改变，仍按原T+1处理，不暗加最短持有期。
- 未知估值不参与有效绩效；股票池时点性、次级公司行动来源、日线成交假设限制仍保留。
- 原基准价格指数不含分红和成本，未匹配仓位，不据此宣称可投资Alpha。
- 本轮不运行2025、不采集、不调用AI、不搜索、不部署生产或实盘；失败不加跑未启动阶段。
- 非门禁format/mypy及在线UI检查未运行；图表仅核对结构和数据，未做浏览器视觉验收。

## 执行记录

```json
{
  "status": "stopped_execution_error",
  "new_backtests_used": 1,
  "new_backtests_max": 3,
  "prior_monthly_backtests": 3,
  "monthly_series_total": 4,
  "tests": {
    "passed": 108,
    "failed": 0,
    "skipped": 0
  },
  "gates": {},
  "per_case": {},
  "baseline_backtests_rerun": 0,
  "read_2025_prices": false,
  "llm_calls": 0,
  "network_calls": 0,
  "parameter_search": false,
  "production_changed": false,
  "protection": {
    "checked": 2696,
    "changed": [],
    "frozen_sha256_changed": [],
    "other_data_check": "stat_only_no_sealed_price_reads"
  },
  "measurement": {
    "seconds": 5.22,
    "peak_rss_mib": 292.203125,
    "workers": 1,
    "numeric_threads": 1
  },
  "chart": null
}
```

执行异常：ValueError: Original monthly signal/selection changed
