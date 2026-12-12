# 固定中期动量：一次有限实验

状态：`not_adopted_exploration_failed`。

固定100股；开发2020-2022、探索2023-2024连续账户；每段初始100000元。
无新候选、无参数搜索、无采集、无AI、无实盘。不是新独立样本外证明。

| 已运行阶段 | 净收益 | 最大回撤 | 买入/完成 | 费用元 | 模型滑点元 | 换手 | 平均仓位 | 未完周期 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| development | -57.915% | -67.567% | 574/569 | 11470.36 | 3769.00 | 142.579 | 64.650% | 5 |
| exploration | -62.732% | -69.331% | 521/516 | 8122.84 | 3062.00 | 135.235 | 70.253% | 5 |

费用和滑点已进入净收益，不重复扣除。公司行动按原历史账本处理，不能把未完周期当作完成交易。

## 门槛与停止

```json
{
  "exploration": {
    "passed": false,
    "checks": {
      "known_valuation": true,
      "positive_net_return": false,
      "drawdown_within_15pct": false,
      "completed_trades_at_least_20": true
    },
    "failed": [
      "positive_net_return",
      "drawdown_within_15pct"
    ]
  }
}
```

封存期是否执行：False。
2025旧封存档案为21股前复权，当前100股账务数据和规则覆盖截至2024，不能替代。
未通过阶段之后不继续运行，未运行的成本场景不能当作通过，也不归因为成本已经解释全部亏损。

## 分年、市场参照与集中度

### development

```json
{
  "yearly_continuous_account": {
    "2020": {
      "opening_equity": 100000.0,
      "closing_equity": 87782.59,
      "unknown": false,
      "return": -0.12217410000000006
    },
    "2021": {
      "opening_equity": 87782.59,
      "closing_equity": 81841.28,
      "unknown": false,
      "return": -0.06768209960540006
    },
    "2022": {
      "opening_equity": 81841.28,
      "closing_equity": 42084.51,
      "unknown": false,
      "return": -0.4857789369863228
    }
  },
  "csi300_price_open_to_close_reference": -0.06059179637740064,
  "benchmark_is_not_investable_total_return_or_risk_matched": true,
  "top_three_share_of_positive_closed_pnl": 0.2024730472152846,
  "positive_closed_pnl_sum": 140702.53,
  "mean_completed_holding_sessions": 6.748681898066784
}
```
Sharpe -0.956；Sortino -1.267；年化波动 28.979%；胜率 32.865%。
拒单：`{"cash_weight_lot_or_prior_volume_limit": 184, "opening_price_limit_queue_unknown": 6, "maximum_positions": 17955, "entry_ex_date_expired": 57}`。
首次未知估值：`None`。

### exploration

```json
{
  "yearly_continuous_account": {
    "2023": {
      "opening_equity": 100000.0,
      "closing_equity": 56056.05,
      "unknown": false,
      "return": -0.4394395
    },
    "2024": {
      "opening_equity": 56056.05,
      "closing_equity": 37268.32,
      "unknown": false,
      "return": -0.3351597196020769
    }
  },
  "csi300_price_open_to_close_reference": 0.0181301166413097,
  "benchmark_is_not_investable_total_return_or_risk_matched": true,
  "top_three_share_of_positive_closed_pnl": 0.25461935725626467,
  "positive_closed_pnl_sum": 58656.97,
  "mean_completed_holding_sessions": 5.596899224806202
}
```
Sharpe -1.619；Sortino -2.202；年化波动 30.136%；胜率 31.008%。
拒单：`{"maximum_positions": 12872, "halt_or_ambiguous_activity": 5, "T1_listing_or_prior_volume_limit": 1, "entry_ex_date_expired": 35, "cash_weight_lot_or_prior_volume_limit": 35, "opening_price_limit_queue_unknown": 9}`。
首次未知估值：`None`。

## 限制

- 100股为旧可得性样本，未认证完整PIT股票池，含退市股不等于消除幸存者偏差。
- 部分公司行动原始证据有限；信号使用已生效权益的总回报坐标，账务不提前支付分红。
- 市场参照是沪深300价格指数，不含分红和成本，不可据此宣称可投资超额或Alpha。
- 模型按日线开盘、已知成交限制与前日量估计；无真实队列或成交保证。
- 不切换默认策略。失败即结束，不追加V4或新参数。

## 资源与验证

```json
{
  "status": "not_adopted_exploration_failed",
  "tests": {
    "passed": 72,
    "failed": 0,
    "skipped": 0
  },
  "symbols": 100,
  "backtests_used": 2,
  "backtests_max": 6,
  "stopped_without_retuning": true,
  "holdout_evaluated": false,
  "read_2025_prices": false,
  "gates": {
    "exploration": {
      "passed": false,
      "checks": {
        "known_valuation": true,
        "positive_net_return": false,
        "drawdown_within_15pct": false,
        "completed_trades_at_least_20": true
      },
      "failed": [
        "positive_net_return",
        "drawdown_within_15pct"
      ]
    }
  },
  "per_case": {
    "development": {
      "seconds": 2.701,
      "peak_rss_mib": 301.172,
      "reconciliation": {
        "sessions_reconciled": 728,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    },
    "exploration": {
      "seconds": 2.87,
      "peak_rss_mib": 357.156,
      "reconciliation": {
        "sessions_reconciled": 484,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    }
  },
  "holdout_metadata": {
    "ready": false,
    "price_rows_read": 0,
    "old_pool_symbols": 21,
    "old_adjustment": "qfq",
    "reserved_period": {
      "start": "2025-07-01",
      "end": "2025-12-31"
    },
    "blockers": [
      "old_21_stock_qfq_pool_not_current_100_stock_raw_ledger_dataset",
      "old_reserved_period_only_2025_H2_prior_use_unknown",
      "audited_100_stock_bars_actions_and_execution_rules_end_2024"
    ],
    "collection_authorized": false
  },
  "protection": {
    "checked": 2607,
    "changed": []
  },
  "measurement": {
    "seconds": 8.71,
    "peak_rss_mib": 357.156,
    "workers": 1,
    "numeric_threads": 1
  },
  "network_calls": 0,
  "llm_calls": 0,
  "parameter_search": false,
  "production_changed": false
}
```
