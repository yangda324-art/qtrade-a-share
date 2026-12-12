原第1次工程失败保留在 ../../run_01。用户补充授权1次额度，实际上限4次；本目录从第2次接续。

# 月末买入、每日退出复核：有限实验结果

状态：`not_adopted_exploration_failed`。

只改变退出排名复核频率。月末买入、原长动量评分、仓位、风险、成交、费用和重试规则均保留。
原版本仅读归档，不重跑。两段独立初始化，不拼接净值；2020-2024不是全新样本外。

| 阶段 | 版本 | 净收益 | 最大回撤 | 买入/完成 | 次日退出 | 平均持有日 | 费用/滑点元 |
|---|---|---:|---:|---:|---:|---:|---:|
| development | monthly | 48.51% | -23.92% | 28/23 | 0 | 70.96 | 617.89/310.70 |
| development | daily_exit | 55.72% | -21.14% | 45/43 | 6 | 32.95 | 1206.05/633.70 |
| exploration | monthly | -11.76% | -38.32% | 36/31 | 0 | 60.45 | 591.50/276.40 |
| exploration | daily_exit | -5.50% | -27.46% | 62/58 | 10 | 19.66 | 1119.31/422.00 |
| exploration_stress | 未运行/未成功产出 | - | - | - | - | - | - |

门槛：前两段扣费正收益、最大回撤<=25%、至少20笔完成交易、无未知估值。
压力场景须扣费正收益、无未知估值。失败立即停止；不追加候选。

## 各阶段门槛

```json
{
  "development": {
    "passed": true,
    "checks": {
      "known_valuation": true,
      "positive_net_return": true,
      "drawdown_within_25pct": true,
      "completed_trades_at_least_20": true
    },
    "failed": []
  },
  "exploration": {
    "passed": false,
    "checks": {
      "known_valuation": true,
      "positive_net_return": false,
      "drawdown_within_25pct": false,
      "completed_trades_at_least_20": true
    },
    "failed": [
      "positive_net_return",
      "drawdown_within_25pct"
    ]
  }
}
```

## development完整指标与原大赢家

```json
{
  "performance": {
    "total_return": 0.5571524999999999,
    "annual_return": 0.25873087446778364,
    "annual_volatility": 0.22865224671242138,
    "sharpe": 1.0343016756160852,
    "sortino": 1.5282738440143588,
    "calmar": 1.2236136838055676,
    "max_drawdown": -0.21144817019625292,
    "max_drawdown_duration_days": 223,
    "win_rate": 0.5116279069767442,
    "profit_loss_ratio": 3.1964256393951866,
    "n_trades": 43,
    "final_equity": 155715.25,
    "initial_equity": 100000.0,
    "raw": {
      "risk_free_rate": 0.02,
      "daily_observations": 485,
      "traded_notional": 1397625.3,
      "average_equity": 115834.84641975308,
      "turnover_definition": "gross_traded_notional/average_equity",
      "exposure_definition": "market_value/total_assets",
      "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
    },
    "n_fills": 88,
    "turnover": 12.065672318806353,
    "average_exposure": 0.46174363140312313,
    "max_exposure": 0.7890494497408636
  },
  "counts": {
    "symbols": 100,
    "sessions": 485,
    "fills": 88,
    "buy_fills": 45,
    "round_trips": 43,
    "rejections": {
      "cash_weight_lot_or_prior_volume_limit": 16
    },
    "signal_skip_counts_including_warmup": {
      "monthly_warmup": 30511,
      "halt_or_ambiguous_activity": 404,
      "missing_bar": 481
    }
  },
  "diagnostics": {
    "yearly_continuous_account": {
      "2021": {
        "opening_equity": 100000.0,
        "closing_equity": 123528.71,
        "unknown": false,
        "return": 0.23528710000000008
      },
      "2022": {
        "opening_equity": 123528.71,
        "closing_equity": 155715.25,
        "unknown": false,
        "return": 0.260559184986227
      }
    },
    "csi300_price_open_to_close_reference": -0.2573025150922802,
    "benchmark_is_not_investable_total_return_or_risk_matched": true,
    "top_three_share_of_positive_closed_pnl": 0.7289173358276424,
    "positive_closed_pnl_sum": 82449.02,
    "mean_completed_holding_sessions": 32.95348837209303
  },
  "baseline_top_three": {
    "sz.002336": {
      "monthly": {
        "net": 33258.61,
        "closed": 0.0,
        "open": 33258.61
      },
      "daily_exit": {
        "net": 24596.4,
        "closed": 24596.4,
        "open": 0.0
      }
    },
    "sz.002756": {
      "monthly": {
        "net": 22514.31,
        "closed": 22514.31,
        "open": 0.0
      },
      "daily_exit": {
        "net": 23985.07,
        "closed": 23985.07,
        "open": 0.0
      }
    },
    "sh.600256": {
      "monthly": {
        "net": 9682.67,
        "closed": 0.0,
        "open": 9682.67
      },
      "daily_exit": {
        "net": 11190.52,
        "closed": 13476.54,
        "open": -2286.02
      }
    }
  },
  "entry_matches": [
    {
      "code": "sz.002756",
      "opened": "2021-02-01",
      "same_entry_date": true,
      "monthly_closed": "2022-10-10",
      "daily_exit_closed": "2022-01-19",
      "monthly_completed_pnl": 22514.31,
      "daily_exit_completed_pnl": 21998.46
    },
    {
      "code": "sh.600256",
      "opened": "2022-02-07",
      "same_entry_date": true,
      "monthly_closed": null,
      "daily_exit_closed": "2022-02-08",
      "monthly_completed_pnl": null,
      "daily_exit_completed_pnl": -27.12
    },
    {
      "code": "sz.002336",
      "opened": "2022-11-01",
      "same_entry_date": true,
      "monthly_closed": null,
      "daily_exit_closed": "2022-12-23",
      "monthly_completed_pnl": null,
      "daily_exit_completed_pnl": 24596.4
    }
  ],
  "open_cycles": 2,
  "final_account": {
    "date": "2022-12-30",
    "cash": 119074.25,
    "spendable": 118777.25,
    "receivables": 0.0,
    "tax_reserve": 297.0,
    "market_value": 36938.0,
    "known_net_assets": 155715.25,
    "net_assets": 155715.25,
    "unknown_claims": [],
    "indicative_halted_marks": [],
    "positions": [
      {
        "code": "sh.600256",
        "quantity": 1900,
        "sellable": 1900,
        "value": 17138.0,
        "status": "marked"
      },
      {
        "code": "sz.300525",
        "quantity": 1000,
        "sellable": 1000,
        "value": 19800.0,
        "status": "marked"
      }
    ]
  }
}
```

## exploration完整指标与原大赢家

```json
{
  "performance": {
    "total_return": -0.055041099999999954,
    "annual_return": -0.029046431225239977,
    "annual_volatility": 0.19974407448630654,
    "sharpe": -0.14706173384617938,
    "sortino": -0.21075496094283697,
    "calmar": -0.10578965136969247,
    "max_drawdown": -0.27456779419505156,
    "max_drawdown_duration_days": 505,
    "win_rate": 0.3620689655172414,
    "profit_loss_ratio": 0.8457709186482643,
    "n_trades": 58,
    "final_equity": 94495.89,
    "initial_equity": 100000.0,
    "raw": {
      "risk_free_rate": 0.02,
      "daily_observations": 484,
      "traded_notional": 1475406.0,
      "average_equity": 92682.97820618557,
      "turnover_definition": "gross_traded_notional/average_equity",
      "exposure_definition": "market_value/total_assets",
      "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
    },
    "n_fills": 120,
    "turnover": 15.918845386234395,
    "average_exposure": 0.4271937018890182,
    "max_exposure": 0.7461456257578262
  },
  "counts": {
    "symbols": 100,
    "sessions": 484,
    "fills": 120,
    "buy_fills": 62,
    "round_trips": 58,
    "rejections": {
      "halt_or_ambiguous_activity": 3,
      "T1_listing_or_prior_volume_limit": 1,
      "cash_weight_lot_or_prior_volume_limit": 4,
      "opening_price_limit_queue_unknown": 2
    },
    "signal_skip_counts_including_warmup": {
      "monthly_warmup": 32419,
      "halt_or_ambiguous_activity": 592,
      "missing_bar": 3097
    }
  },
  "diagnostics": {
    "yearly_continuous_account": {
      "2023": {
        "opening_equity": 100000.0,
        "closing_equity": 90846.44,
        "unknown": false,
        "return": -0.09153559999999994
      },
      "2024": {
        "opening_equity": 90846.44,
        "closing_equity": 94495.89,
        "unknown": false,
        "return": 0.04017163468375862
      }
    },
    "csi300_price_open_to_close_reference": 0.0181301166413097,
    "benchmark_is_not_investable_total_return_or_risk_matched": true,
    "top_three_share_of_positive_closed_pnl": 0.4635723438113543,
    "positive_closed_pnl_sum": 19354.8,
    "mean_completed_holding_sessions": 19.655172413793103
  },
  "baseline_top_three": {
    "sz.300290": {
      "monthly": {
        "net": 13746.89,
        "closed": 0.0,
        "open": 13746.89
      },
      "daily_exit": {
        "net": 16038.88,
        "closed": 0.0,
        "open": 16038.88
      }
    },
    "sz.300698": {
      "monthly": {
        "net": 3378.99,
        "closed": 3378.99,
        "open": 0.0
      },
      "daily_exit": {
        "net": -936.21,
        "closed": -936.21,
        "open": 0.0
      }
    },
    "sh.603779": {
      "monthly": {
        "net": 2907.48,
        "closed": 2907.48,
        "open": 0.0
      },
      "daily_exit": {
        "net": -1691.83,
        "closed": -1691.83,
        "open": 0.0
      }
    }
  },
  "entry_matches": [
    {
      "code": "sz.300698",
      "opened": "2023-05-04",
      "same_entry_date": true,
      "monthly_closed": "2023-06-01",
      "daily_exit_closed": "2023-05-25",
      "monthly_completed_pnl": 11.95,
      "daily_exit_completed_pnl": -422.61
    },
    {
      "code": "sz.300698",
      "opened": "2023-07-03",
      "same_entry_date": true,
      "monthly_closed": "2023-09-01",
      "daily_exit_closed": "2023-07-06",
      "monthly_completed_pnl": -727.02,
      "daily_exit_completed_pnl": -379.12
    },
    {
      "code": "sh.603779",
      "opened": "2023-08-01",
      "same_entry_date": true,
      "monthly_closed": "2023-11-01",
      "daily_exit_closed": "2023-08-02",
      "monthly_completed_pnl": 516.15,
      "daily_exit_completed_pnl": -135.77
    },
    {
      "code": "sh.603779",
      "opened": "2023-12-01",
      "same_entry_date": true,
      "monthly_closed": "2024-01-02",
      "daily_exit_closed": "2023-12-14",
      "monthly_completed_pnl": 1126.96,
      "daily_exit_completed_pnl": 248.91
    },
    {
      "code": "sh.603779",
      "opened": "2024-02-01",
      "same_entry_date": true,
      "monthly_closed": "2024-03-01",
      "daily_exit_closed": "2024-02-06",
      "monthly_completed_pnl": 1388.09,
      "daily_exit_completed_pnl": -1149.49
    },
    {
      "code": "sh.603779",
      "opened": "2024-04-01",
      "same_entry_date": true,
      "monthly_closed": "2024-06-03",
      "daily_exit_closed": "2024-04-09",
      "monthly_completed_pnl": -123.72,
      "daily_exit_completed_pnl": 620.42
    },
    {
      "code": "sz.300290",
      "opened": "2024-05-06",
      "same_entry_date": true,
      "monthly_closed": null,
      "daily_exit_closed": null,
      "monthly_completed_pnl": null,
      "daily_exit_completed_pnl": null
    },
    {
      "code": "sz.300698",
      "opened": "2024-08-01",
      "same_entry_date": true,
      "monthly_closed": "2024-10-08",
      "daily_exit_closed": "2024-09-05",
      "monthly_completed_pnl": 4094.06,
      "daily_exit_completed_pnl": -16.84
    }
  ],
  "open_cycles": 4,
  "final_account": {
    "date": "2024-12-31",
    "cash": 28477.69,
    "spendable": 28385.89,
    "receivables": 0.0,
    "tax_reserve": 91.8,
    "market_value": 66110.0,
    "known_net_assets": 94495.89,
    "net_assets": 94495.89,
    "unknown_claims": [],
    "indicative_halted_marks": [],
    "positions": [
      {
        "code": "sh.603871",
        "quantity": 560,
        "sellable": 560,
        "value": 10836.0,
        "status": "marked"
      },
      {
        "code": "sz.000006",
        "quantity": 1700,
        "sellable": 1700,
        "value": 12444.0,
        "status": "marked"
      },
      {
        "code": "sz.002625",
        "quantity": 300,
        "sellable": 300,
        "value": 14340.0,
        "status": "marked"
      },
      {
        "code": "sz.300290",
        "quantity": 1400,
        "sellable": 1400,
        "value": 28490.0,
        "status": "marked"
      }
    ]
  }
}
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
  "status": "not_adopted_exploration_failed",
  "continuation_starts": 2,
  "previous_failed_starts": 1,
  "new_backtests_used": 3,
  "new_backtests_max": 4,
  "prior_monthly_backtests": 3,
  "monthly_series_total": 6,
  "tests": {
    "passed": 123,
    "failed": 0,
    "skipped": 0
  },
  "gates": {
    "development": {
      "passed": true,
      "checks": {
        "known_valuation": true,
        "positive_net_return": true,
        "drawdown_within_25pct": true,
        "completed_trades_at_least_20": true
      },
      "failed": []
    },
    "exploration": {
      "passed": false,
      "checks": {
        "known_valuation": true,
        "positive_net_return": false,
        "drawdown_within_25pct": false,
        "completed_trades_at_least_20": true
      },
      "failed": [
        "positive_net_return",
        "drawdown_within_25pct"
      ]
    }
  },
  "per_case": {
    "development": {
      "seconds": 1.863,
      "peak_rss_mib": 385.703125,
      "reconciliation": {
        "sessions_reconciled": 485,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    },
    "exploration": {
      "seconds": 2.505,
      "peak_rss_mib": 436.90625,
      "reconciliation": {
        "sessions_reconciled": 484,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    }
  },
  "baseline_backtests_rerun": 0,
  "read_2025_prices": false,
  "llm_calls": 0,
  "network_calls": 0,
  "parameter_search": false,
  "production_changed": false,
  "strategy_changed": false,
  "protection": {
    "checked": 2717,
    "changed": [],
    "frozen_sha256_changed": [],
    "other_data_check": "stat_only_no_sealed_price_reads"
  },
  "measurement": {
    "seconds": 8.432,
    "peak_rss_mib": 461.796875,
    "workers": 1,
    "numeric_threads": 1
  },
  "chart": {
    "points_by_stage": {
      "development": 485,
      "exploration": 484
    },
    "bytes": 4913378,
    "external_scripts": false,
    "visual_browser_check": false,
    "segments_are_separate_accounts_not_stitched": true
  }
}
```
