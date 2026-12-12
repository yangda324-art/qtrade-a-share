# 动量买入MA20检查：单项修正对照

结论：`not_adopted_exploration_failed`。

只增加有效收盘信号值>=MA20的买入条件；退出、仓位、费用、成交与重试不变。
基线读取旧归档，不重跑。2023-2024为连续账户，不能与开发段串接或冒充新样本外。

| 阶段 | 版本 | 净收益 | 最大回撤 | 完成交易 | 次日退出/比例 | 持有交易日均值 | 费用/滑点元 |
|---|---|---:|---:|---:|---|---:|---:|
| development | baseline | -57.915% | -67.567% | 569 | 290/50.967% | 6.75 | 11470.36/3769.00 |
| development | corrected | -55.498% | -64.832% | 336 | 42/12.500% | 10.65 | 6784.35/2332.40 |
| exploration | baseline | -62.732% | -69.331% | 516 | 317/61.434% | 5.60 | 8122.84/3062.00 |
| exploration | corrected | -45.888% | -63.626% | 256 | 35/13.672% | 10.12 | 4423.22/1911.00 |

费用与滑点已计入净收益；持有天数包括首尾交易日，次日退出指两个交易日完成的周期。
exploration_stress若运行，corrected列为双倍成本，baseline仍为旧基础成本，仅作压力参照。

## 信号互斥与旧交易分类

```json
{
  "development": {
    "period_raw_buy_candidates_before_portfolio_checks": 21988,
    "blocked_below_ma20": 7572,
    "remaining_buy_exit_conflicts": 0,
    "actual_entries_verified": 341,
    "baseline_buys_already_below_MA_on_signal_day": 311,
    "baseline_next_session_exits_with_conflicting_signal": 261,
    "baseline_next_session_exits_without_conflicting_signal": 29
  },
  "exploration": {
    "period_raw_buy_candidates_before_portfolio_checks": 15752,
    "blocked_below_ma20": 5101,
    "remaining_buy_exit_conflicts": 0,
    "actual_entries_verified": 261,
    "baseline_buys_already_below_MA_on_signal_day": 325,
    "baseline_next_session_exits_with_conflicting_signal": 287,
    "baseline_next_session_exits_without_conflicting_signal": 30
  }
}
```

原始候选计数是持仓/资金/成交过滤之前的股票日，包括已持仓股票，不是拒单数量。
旧交易分类按生成买入信号的前收盘核对，不把买入后新跌破的合法退出算成原有冲突。

## 原门槛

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

## 补充指标与分年

### development

```json
{
  "metrics": {
    "baseline": {
      "total_return": -0.5791549,
      "annual_return": -0.2588800914440027,
      "annual_volatility": 0.28978761769677885,
      "sharpe": -0.9564667608369569,
      "sortino": -1.2665221886390017,
      "calmar": -0.3831429508668418,
      "max_drawdown": -0.675674942885676,
      "max_drawdown_duration_days": 838,
      "win_rate": 0.3286467486818981,
      "profit_loss_ratio": 1.3987490949401924,
      "n_trades": 569,
      "final_equity": 42084.51,
      "initial_equity": 100000.0,
      "raw": {
        "risk_free_rate": 0.02,
        "daily_observations": 728,
        "traded_notional": 11158502.5,
        "average_equity": 78261.9988340192,
        "turnover_definition": "gross_traded_notional/average_equity",
        "exposure_definition": "market_value/total_assets",
        "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
      },
      "n_fills": 1143,
      "turnover": 142.57880793033848,
      "average_exposure": 0.6464985537725221,
      "max_exposure": 0.790976577977001
    },
    "corrected": {
      "total_return": -0.5549759,
      "annual_return": -0.24440929503139486,
      "annual_volatility": 0.28490440766614417,
      "sharpe": -0.9100412660894325,
      "sortino": -1.2160552043694803,
      "calmar": -0.37698748789241476,
      "max_drawdown": -0.6483220342345811,
      "max_drawdown_duration_days": 812,
      "win_rate": 0.24404761904761904,
      "profit_loss_ratio": 2.1136698217230614,
      "n_trades": 336,
      "final_equity": 44502.41,
      "initial_equity": 100000.0,
      "raw": {
        "risk_free_rate": 0.02,
        "daily_observations": 728,
        "traded_notional": 6621787.6,
        "average_equity": 78375.6609053498,
        "turnover_definition": "gross_traded_notional/average_equity",
        "exposure_definition": "market_value/total_assets",
        "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
      },
      "n_fills": 677,
      "turnover": 84.48780557010916,
      "average_exposure": 0.6411802088731905,
      "max_exposure": 0.7890309622637319
    }
  },
  "corrected_diagnostics": {
    "yearly_continuous_account": {
      "2020": {
        "opening_equity": 100000.0,
        "closing_equity": 85292.27,
        "unknown": false,
        "return": -0.14707729999999997
      },
      "2021": {
        "opening_equity": 85292.27,
        "closing_equity": 86956.1,
        "unknown": false,
        "return": 0.01950739498432852
      },
      "2022": {
        "opening_equity": 86956.1,
        "closing_equity": 44502.41,
        "unknown": false,
        "return": -0.48821980286604394
      }
    },
    "csi300_price_open_to_close_reference": -0.06059179637740064,
    "benchmark_is_not_investable_total_return_or_risk_matched": true,
    "top_three_share_of_positive_closed_pnl": 0.22551955904056328,
    "positive_closed_pnl_sum": 130529.92,
    "mean_completed_holding_sessions": 10.648809523809524
  }
}
```

### exploration

```json
{
  "metrics": {
    "baseline": {
      "total_return": -0.6273168,
      "annual_return": -0.40184561265088725,
      "annual_volatility": 0.30135959148247365,
      "sharpe": -1.6190390324242412,
      "sortino": -2.201837461939694,
      "calmar": -0.5796054437652355,
      "max_drawdown": -0.6933089,
      "max_drawdown_duration_days": 631,
      "win_rate": 0.31007751937984496,
      "profit_loss_ratio": 1.0786861501159462,
      "n_trades": 516,
      "final_equity": 37268.32,
      "initial_equity": 100000.0,
      "raw": {
        "risk_free_rate": 0.02,
        "daily_observations": 484,
        "traded_notional": 8177479.0,
        "average_equity": 60468.690701030915,
        "turnover_definition": "gross_traded_notional/average_equity",
        "exposure_definition": "market_value/total_assets",
        "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
      },
      "n_fills": 1037,
      "turnover": 135.23492745082018,
      "average_exposure": 0.7025303913587514,
      "max_exposure": 0.8328192077874403
    },
    "corrected": {
      "total_return": -0.45887580000000006,
      "annual_return": -0.27366313880812065,
      "annual_volatility": 0.2968608718187294,
      "sharpe": -0.995657319196622,
      "sortino": -1.4069508283831254,
      "calmar": -0.4301105126652804,
      "max_drawdown": -0.6362623808292966,
      "max_drawdown_duration_days": 508,
      "win_rate": 0.2109375,
      "profit_loss_ratio": 2.1600776605111647,
      "n_trades": 256,
      "final_equity": 54112.42,
      "initial_equity": 100000.0,
      "raw": {
        "risk_free_rate": 0.02,
        "daily_observations": 484,
        "traded_notional": 5094891.0,
        "average_equity": 72707.78896907216,
        "turnover_definition": "gross_traded_notional/average_equity",
        "exposure_definition": "market_value/total_assets",
        "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
      },
      "n_fills": 517,
      "turnover": 70.07352406448808,
      "average_exposure": 0.7020505324461426,
      "max_exposure": 0.849338368389241
    }
  },
  "corrected_diagnostics": {
    "yearly_continuous_account": {
      "2023": {
        "opening_equity": 100000.0,
        "closing_equity": 69257.77,
        "unknown": false,
        "return": -0.3074222999999999
      },
      "2024": {
        "opening_equity": 69257.77,
        "closing_equity": 54112.42,
        "unknown": false,
        "return": -0.2186808786941885
      }
    },
    "csi300_price_open_to_close_reference": 0.0181301166413097,
    "benchmark_is_not_investable_total_return_or_risk_matched": true,
    "top_three_share_of_positive_closed_pnl": 0.32889944181080705,
    "positive_closed_pnl_sum": 61686.97,
    "mean_completed_holding_sessions": 10.12109375
  }
}
```

## 边界与验证

- 2025未解封、未读取价格、未计算收益；无AI、采集、搜索或新候选。
- 基础探索不通过即停止，不把冲突修复或亏损缩小当成策略获准采用。
- 保留时点股票池未认证、公司行动次级来源、日线模型成交等既有限制。
- 沪深300价格指数仅是未含分红/成本、未匹配仓位的市场参照，不等于可投资Alpha。
- 原研究协议未更新；代码修订后的旧入口拒绝指纹漂移是预期保护，旧代码保存在baseline。

```json
{
  "status": "not_adopted_exploration_failed",
  "tests": {
    "passed": 81,
    "failed": 0,
    "skipped": 0
  },
  "new_backtests": 2,
  "max_new_backtests": 3,
  "previous_backtests": 2,
  "cumulative_backtests": 4,
  "baseline_backtests_rerun": 0,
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
      "peak_rss_mib": 319.484,
      "reconciliation": {
        "sessions_reconciled": 728,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    },
    "exploration": {
      "seconds": 2.7,
      "peak_rss_mib": 388.891,
      "reconciliation": {
        "sessions_reconciled": 484,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    }
  },
  "entry_conflicts_remaining": 0,
  "read_2025_prices": false,
  "network_calls": 0,
  "llm_calls": 0,
  "parameter_search": false,
  "production_changed": false,
  "protection": {
    "checked": 2627,
    "changed": []
  },
  "measurement": {
    "seconds": 8.655,
    "peak_rss_mib": 388.891,
    "workers": 1,
    "numeric_threads": 1
  }
}
```
