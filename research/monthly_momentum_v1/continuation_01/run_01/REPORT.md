# 月度动量：用户授权的后续两项验证

开发段回撤23.92%原本不满足15%门槛；用户在看到结果后接受该次回撤并要求继续。
旧报告不改，策略和交易风控不改；此授权不是原门槛通过，也没有设定新的统一回撤上限。
基础及压力场景独立初始10万元，均为2023-2024连续账户，不与2021-2022拼接。
状态：`supplementary_observations_completed_not_live_approved`。

| 场景 | 净收益 | 最大回撤 | 完成交易 | 费用 / 滑点元 | 期末资产 |
|---|---:|---:|---:|---:|---:|
| exploration | -11.765% | -38.318% | 31 | 591.50 / 276.40 | 88235.49 |
| exploration_stress | -12.413% | -38.193% | 31 | 1175.88 / 836.80 | 87586.71 |

费用和滑点已进入净收益；压力场景重新成交，不是事后扣费。未完周期按期末估值，不假造卖出。

## 原门槛仍如实记录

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
  },
  "exploration_stress": {
    "passed": false,
    "checks": {
      "known_valuation": true,
      "positive_net_return": false
    },
    "failed": [
      "positive_net_return"
    ]
  }
}
```

## exploration

```json
{
  "metrics": {
    "total_return": -0.11764509999999995,
    "annual_return": -0.06308848068354733,
    "annual_volatility": 0.24942011996368427,
    "sharpe": -0.21671043515708338,
    "sortino": -0.31295647805078514,
    "calmar": -0.16464535558411614,
    "max_drawdown": -0.3831780159223251,
    "max_drawdown_duration_days": 233,
    "win_rate": 0.3870967741935484,
    "profit_loss_ratio": 0.5190281431566389,
    "n_trades": 31,
    "final_equity": 88235.49,
    "initial_equity": 100000.0,
    "raw": {
      "risk_free_rate": 0.02,
      "daily_observations": 484,
      "traded_notional": 798326.6,
      "average_equity": 85938.94868041237,
      "turnover_definition": "gross_traded_notional/average_equity",
      "exposure_definition": "market_value/total_assets",
      "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
    },
    "n_fills": 67,
    "turnover": 9.289462022264166,
    "average_exposure": 0.6444557353929005,
    "max_exposure": 0.7572720762528061
  },
  "diagnostics": {
    "yearly_continuous_account": {
      "2023": {
        "opening_equity": 100000.0,
        "closing_equity": 86087.61,
        "unknown": false,
        "return": -0.13912389999999997
      },
      "2024": {
        "opening_equity": 86087.61,
        "closing_equity": 88235.49,
        "unknown": false,
        "return": 0.02494993181945704
      }
    },
    "csi300_price_open_to_close_reference": 0.0181301166413097,
    "benchmark_is_not_investable_total_return_or_risk_matched": true,
    "top_three_share_of_positive_closed_pnl": 0.6247550924932551,
    "positive_closed_pnl_sum": 11371.64,
    "mean_completed_holding_sessions": 60.45161290322581
  },
  "counts": {
    "symbols": 100,
    "sessions": 484,
    "fills": 67,
    "buy_fills": 36,
    "round_trips": 31,
    "rejections": {
      "cash_weight_lot_or_prior_volume_limit": 4,
      "opening_price_limit_queue_unknown": 1
    },
    "signal_skip_counts_including_warmup": {
      "monthly_warmup": 32419,
      "halt_or_ambiguous_activity": 592,
      "missing_bar": 3097
    }
  },
  "closed_net_pnl": -23318.38,
  "open_cycles_and_related_entitlements_contribution": 11553.870000000006,
  "open_cycles": 5,
  "final_account": {
    "date": "2024-12-31",
    "cash": 24869.09,
    "spendable": 24557.49,
    "receivables": 0.0,
    "tax_reserve": 311.6,
    "market_value": 63678.0,
    "known_net_assets": 88235.49,
    "net_assets": 88235.49,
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
        "quantity": 1600,
        "sellable": 1600,
        "value": 11712.0,
        "status": "marked"
      },
      {
        "code": "sz.002625",
        "quantity": 200,
        "sellable": 200,
        "value": 9560.0,
        "status": "marked"
      },
      {
        "code": "sz.300290",
        "quantity": 1200,
        "sellable": 1200,
        "value": 24420.0,
        "status": "marked"
      },
      {
        "code": "sz.300348",
        "quantity": 500,
        "sellable": 500,
        "value": 7150.0,
        "status": "marked"
      }
    ]
  }
}
```

## exploration_stress

```json
{
  "metrics": {
    "total_return": -0.12413289999999999,
    "annual_return": -0.0666816307245498,
    "annual_volatility": 0.24849857522915206,
    "sharpe": -0.2339157568374831,
    "sortino": -0.3381650814776534,
    "calmar": -0.17458921900996655,
    "max_drawdown": -0.38193441211706913,
    "max_drawdown_duration_days": 233,
    "win_rate": 0.3548387096774194,
    "profit_loss_ratio": 0.5718115360065609,
    "n_trades": 31,
    "final_equity": 87586.71,
    "initial_equity": 100000.0,
    "raw": {
      "risk_free_rate": 0.02,
      "daily_observations": 484,
      "traded_notional": 786794.2,
      "average_equity": 85564.29410309279,
      "turnover_definition": "gross_traded_notional/average_equity",
      "exposure_definition": "market_value/total_assets",
      "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
    },
    "n_fills": 67,
    "turnover": 9.19535664084396,
    "average_exposure": 0.6407355528756093,
    "max_exposure": 0.7622787617202953
  },
  "diagnostics": {
    "yearly_continuous_account": {
      "2023": {
        "opening_equity": 100000.0,
        "closing_equity": 85679.86,
        "unknown": false,
        "return": -0.14320140000000003
      },
      "2024": {
        "opening_equity": 85679.86,
        "closing_equity": 87586.71,
        "unknown": false,
        "return": 0.022255521892776242
      }
    },
    "csi300_price_open_to_close_reference": 0.0181301166413097,
    "benchmark_is_not_investable_total_return_or_risk_matched": true,
    "top_three_share_of_positive_closed_pnl": 0.6402981575853323,
    "positive_closed_pnl_sum": 10963.33,
    "mean_completed_holding_sessions": 60.45161290322581
  },
  "counts": {
    "symbols": 100,
    "sessions": 484,
    "fills": 67,
    "buy_fills": 36,
    "round_trips": 31,
    "rejections": {
      "cash_weight_lot_or_prior_volume_limit": 4,
      "opening_price_limit_queue_unknown": 1
    },
    "signal_skip_counts_including_warmup": {
      "monthly_warmup": 32419,
      "halt_or_ambiguous_activity": 592,
      "missing_bar": 3097
    }
  },
  "closed_net_pnl": -23896.63,
  "open_cycles_and_related_entitlements_contribution": 11483.340000000007,
  "open_cycles": 5,
  "final_account": {
    "date": "2024-12-31",
    "cash": 24220.31,
    "spendable": 23908.71,
    "receivables": 0.0,
    "tax_reserve": 311.6,
    "market_value": 63678.0,
    "known_net_assets": 87586.71,
    "net_assets": 87586.71,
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
        "quantity": 1600,
        "sellable": 1600,
        "value": 11712.0,
        "status": "marked"
      },
      {
        "code": "sz.002625",
        "quantity": 200,
        "sellable": 200,
        "value": 9560.0,
        "status": "marked"
      },
      {
        "code": "sz.300290",
        "quantity": 1200,
        "sellable": 1200,
        "value": 24420.0,
        "status": "marked"
      },
      {
        "code": "sz.300348",
        "quantity": 500,
        "sellable": 500,
        "value": 7150.0,
        "status": "marked"
      }
    ]
  }
}
```

## 同区间归档对照

```json
{
  "status": "same_2023_2024_period_base_costs",
  "same_period_comparison": {
    "old_daily": {
      "performance": {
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
      "completed_trades": 516,
      "buy_fills": 521,
      "next_session_exits": 317,
      "next_session_exit_fraction": 0.6143410852713178,
      "mean_completed_holding_sessions": 5.596899224806202,
      "fees": 8122.84,
      "slippage": 3062.0,
      "open_cycles": 5,
      "exit_intent_created_on_buy_day": 319
    },
    "guarded_daily": {
      "performance": {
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
      },
      "completed_trades": 256,
      "buy_fills": 261,
      "next_session_exits": 35,
      "next_session_exit_fraction": 0.13671875,
      "mean_completed_holding_sessions": 10.12109375,
      "fees": 4423.22,
      "slippage": 1911.0,
      "open_cycles": 5,
      "exit_intent_created_on_buy_day": 36
    },
    "monthly": {
      "performance": {
        "total_return": -0.11764509999999995,
        "annual_return": -0.06308848068354733,
        "annual_volatility": 0.24942011996368427,
        "sharpe": -0.21671043515708338,
        "sortino": -0.31295647805078514,
        "calmar": -0.16464535558411614,
        "max_drawdown": -0.3831780159223251,
        "max_drawdown_duration_days": 233,
        "win_rate": 0.3870967741935484,
        "profit_loss_ratio": 0.5190281431566389,
        "n_trades": 31,
        "final_equity": 88235.49,
        "initial_equity": 100000.0,
        "raw": {
          "risk_free_rate": 0.02,
          "daily_observations": 484,
          "traded_notional": 798326.6,
          "average_equity": 85938.94868041237,
          "turnover_definition": "gross_traded_notional/average_equity",
          "exposure_definition": "market_value/total_assets",
          "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
        },
        "n_fills": 67,
        "turnover": 9.289462022264166,
        "average_exposure": 0.6444557353929005,
        "max_exposure": 0.7572720762528061
      },
      "completed_trades": 31,
      "buy_fills": 36,
      "next_session_exits": 0,
      "next_session_exit_fraction": 0.0,
      "mean_completed_holding_sessions": 60.45161290322581,
      "fees": 591.5,
      "slippage": 276.4,
      "open_cycles": 5,
      "exit_intent_created_on_buy_day": 0
    }
  },
  "baseline_backtests_rerun": 0
}
```
旧基线仅读取归档，没有重跑；不拿不同区间的累计收益直接比较。

## 边界与资源

- 只消耗余下编号2、3，不改变策略、仓位、过滤、原门槛或参数；不读2025、不采集、不调用AI。
- 2020-2024已用于研究，本次不是独立样本外；股票池时点性、公司行动来源、日线成交限制保留。
- 指数只是未含分红/成本且未匹配仓位的价格参照，不作为可投资Alpha证明。
- 风险接受是在看到开发结果后提出，不能改写成预先满足原验收；不自动切换生产或实盘。
- 不论结果如何，不追加参数搜索或第4次回测。未知估值/执行错误仍阻断后续。
- 完整流水在同名JSON；EQUITY.html仅画本次两个账户，不拼接开发段。
- 验证详见 ../verification_02/checks.json；首次日志隔离异常保留在verification，不改写。
- 未做非门禁format/mypy和在线UI验收。

```json
{
  "status": "supplementary_observations_completed_not_live_approved",
  "tests": {
    "passed": 118,
    "failed": 0,
    "skipped": 0
  },
  "new_backtests": 2,
  "cumulative_backtests": 3,
  "cumulative_max": 3,
  "development_rerun": false,
  "original_gates": {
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
    },
    "exploration_stress": {
      "passed": false,
      "checks": {
        "known_valuation": true,
        "positive_net_return": false
      },
      "failed": [
        "positive_net_return"
      ]
    }
  },
  "post_result_continuation_authorization": true,
  "new_universal_drawdown_limit": null,
  "per_case": {
    "exploration": {
      "seconds": 2.396,
      "peak_rss_mib": 450.156,
      "reconciliation": {
        "sessions_reconciled": 484,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    },
    "exploration_stress": {
      "seconds": 2.42,
      "peak_rss_mib": 455.609,
      "reconciliation": {
        "sessions_reconciled": 484,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    }
  },
  "chart": {
    "points_by_stage": {
      "exploration": 484,
      "exploration_stress": 484
    },
    "bytes": 4913787,
    "external_scripts": false,
    "visual_browser_check": false,
    "segments_are_separate_accounts_not_stitched": true
  },
  "read_2025_prices": false,
  "network_calls": 0,
  "llm_calls": 0,
  "parameter_search": false,
  "strategy_changed": false,
  "protection": {
    "checked": 2666,
    "changed": []
  },
  "measurement": {
    "seconds": 8.348,
    "peak_rss_mib": 487.188,
    "workers": 1,
    "numeric_threads": 1
  }
}
```
