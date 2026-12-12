# 原前5名新买入：最近21个交易日收益大于0

状态：`not_adopted_development_failed`。

唯一变化是新买入过滤，不替补，不改变持仓退出、风险、成交、费用与账务。

| 阶段 | 版本 | 累计净收益 | 最大回撤 | 买入/完成 | 次日退出 | 费用/滑点元 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| development | daily_exit | 55.72% | -21.14% | 45/43 | 6 | 1206.05/633.70 |
| development | recent_entry | 45.49% | -15.29% | 20/19 | 1 | 569.03/328.40 |
| exploration | 未运行/未成功产出 | - | - | - | - | - |
| exploration_stress | 未运行/未成功产出 | - | - | - | - | - |

前两段须净收益>0、回撤<=25%、完成交易>=20、无未知估值；压力段须净收益>0且无未知估值。
任一失败或异常即停止，不放宽门槛、不使用未消耗次数追加候选。

daily_exit为每日退出复核旧归档；recent_entry为本次新买入过滤。旧基线不重跑。
压力场景无原每日退出的同成本归档，只报告本候选压力结果，不冒充同成本对照。

## development

```json
{
  "performance": {
    "total_return": 0.4548797,
    "annual_return": 0.21507458922909173,
    "annual_volatility": 0.19737376882083368,
    "sharpe": 0.9854262517324305,
    "sortino": 1.4807172031011149,
    "calmar": 1.4062169867530678,
    "max_drawdown": -0.15294552068077022,
    "max_drawdown_duration_days": 223,
    "win_rate": 0.47368421052631576,
    "profit_loss_ratio": 4.123329339212147,
    "n_trades": 19,
    "final_equity": 145487.97,
    "initial_equity": 100000.0,
    "raw": {
      "risk_free_rate": 0.02,
      "daily_observations": 485,
      "traded_notional": 651912.6,
      "average_equity": 116822.62960905352,
      "turnover_definition": "gross_traded_notional/average_equity",
      "exposure_definition": "market_value/total_assets",
      "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
    },
    "n_fills": 39,
    "turnover": 5.580362316630117,
    "average_exposure": 0.34190562584991196,
    "max_exposure": 0.7595564901225411
  },
  "counts": {
    "symbols": 100,
    "sessions": 485,
    "fills": 39,
    "buy_fills": 20,
    "round_trips": 19,
    "rejections": {
      "cash_weight_lot_or_prior_volume_limit": 9
    },
    "signal_skip_counts_including_warmup": {
      "monthly_warmup": 30511,
      "halt_or_ambiguous_activity": 404,
      "missing_bar": 481
    },
    "entry_filter_checks": 78,
    "entry_filter_allowed": 31,
    "entry_filter_skips": {
      "recent_return_not_positive": 47
    }
  },
  "diagnostics": {
    "yearly_continuous_account": {
      "2021": {
        "opening_equity": 100000.0,
        "closing_equity": 122226.99,
        "unknown": false,
        "return": 0.22226990000000013
      },
      "2022": {
        "opening_equity": 122226.99,
        "closing_equity": 145487.97,
        "unknown": false,
        "return": 0.190309685283095
      }
    },
    "csi300_price_open_to_close_reference": -0.2573025150922802,
    "benchmark_is_not_investable_total_return_or_risk_matched": true,
    "top_three_share_of_positive_closed_pnl": 0.7811090409700552,
    "positive_closed_pnl_sum": 66710.43,
    "mean_completed_holding_sessions": 53.421052631578945
  },
  "gate": {
    "passed": false,
    "checks": {
      "known_valuation": true,
      "positive_net_return": true,
      "drawdown_within_25pct": true,
      "completed_trades_at_least_20": false
    },
    "failed": [
      "completed_trades_at_least_20"
    ]
  },
  "open_cycles": 1,
  "all_filter_checks": [
    {
      "date": "2021-01-29",
      "code": "sz.002756",
      "allowed": false,
      "return_21": -0.023939947250963267,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-01-29",
      "code": "sz.002625",
      "allowed": true,
      "return_21": 0.13099357390014843,
      "reason": null
    },
    {
      "date": "2021-01-29",
      "code": "sz.000547",
      "allowed": false,
      "return_21": -0.04644913627639169,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-01-29",
      "code": "sz.300769",
      "allowed": false,
      "return_21": -0.11942068793308025,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-01-29",
      "code": "sh.603899",
      "allowed": true,
      "return_21": 0.06932605977952022,
      "reason": null
    },
    {
      "date": "2021-02-26",
      "code": "sz.002756",
      "allowed": false,
      "return_21": -0.4026073619631899,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-02-26",
      "code": "sz.002407",
      "allowed": false,
      "return_21": -0.12494705633206271,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-02-26",
      "code": "sz.000547",
      "allowed": false,
      "return_21": -0.2281853281853281,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-03-31",
      "code": "sz.002756",
      "allowed": true,
      "return_21": 0.14412416851441212,
      "reason": null
    },
    {
      "date": "2021-03-31",
      "code": "sz.002572",
      "allowed": false,
      "return_21": -0.028613569321534138,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-03-31",
      "code": "sz.002092",
      "allowed": false,
      "return_21": -0.07676969092721886,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-03-31",
      "code": "sz.002407",
      "allowed": false,
      "return_21": -0.12015845070422482,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-04-30",
      "code": "sh.600744",
      "allowed": false,
      "return_21": -0.19761499148211248,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-04-30",
      "code": "sz.002092",
      "allowed": true,
      "return_21": 0.08747300215982712,
      "reason": null
    },
    {
      "date": "2021-04-30",
      "code": "sz.000932",
      "allowed": true,
      "return_21": 0.12285714285714255,
      "reason": null
    },
    {
      "date": "2021-05-31",
      "code": "sz.002407",
      "allowed": true,
      "return_21": 0.3071242397914864,
      "reason": null
    },
    {
      "date": "2021-05-31",
      "code": "sh.600744",
      "allowed": true,
      "return_21": 0.9325153374233137,
      "reason": null
    },
    {
      "date": "2021-06-30",
      "code": "sz.002407",
      "allowed": true,
      "return_21": 0.18112329677633787,
      "reason": null
    },
    {
      "date": "2021-06-30",
      "code": "sz.002092",
      "allowed": true,
      "return_21": 0.02802802802802762,
      "reason": null
    },
    {
      "date": "2021-07-30",
      "code": "sz.300769",
      "allowed": true,
      "return_21": 0.23774160732451688,
      "reason": null
    },
    {
      "date": "2021-08-31",
      "code": "sz.300769",
      "allowed": true,
      "return_21": 0.4557389347336831,
      "reason": null
    },
    {
      "date": "2021-08-31",
      "code": "sh.688037",
      "allowed": false,
      "return_21": -0.17667289719626156,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-09-30",
      "code": "sz.300769",
      "allowed": true,
      "return_21": 0.25579348023096227,
      "reason": null
    },
    {
      "date": "2021-09-30",
      "code": "sz.002092",
      "allowed": true,
      "return_21": 0.016691957511381084,
      "reason": null
    },
    {
      "date": "2021-10-29",
      "code": "sz.300769",
      "allowed": true,
      "return_21": 0.2384312954590142,
      "reason": null
    },
    {
      "date": "2021-10-29",
      "code": "sh.600744",
      "allowed": false,
      "return_21": -0.18567639257294455,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-11-30",
      "code": "sz.300769",
      "allowed": true,
      "return_21": 0.034294133320794895,
      "reason": null
    },
    {
      "date": "2021-11-30",
      "code": "sz.300681",
      "allowed": true,
      "return_21": 0.42427362159688853,
      "reason": null
    },
    {
      "date": "2021-11-30",
      "code": "sh.600744",
      "allowed": false,
      "return_21": -0.018425460636516067,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-12-31",
      "code": "sz.300769",
      "allowed": false,
      "return_21": -0.214144,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-12-31",
      "code": "sz.300681",
      "allowed": false,
      "return_21": -0.1271671363908098,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2021-12-31",
      "code": "sz.002028",
      "allowed": false,
      "return_21": -0.053289726818007255,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-01-28",
      "code": "sz.300681",
      "allowed": false,
      "return_21": -0.06405594405594439,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-01-28",
      "code": "sz.300769",
      "allowed": true,
      "return_21": 0.12398373983739797,
      "reason": null
    },
    {
      "date": "2022-01-28",
      "code": "sh.603192",
      "allowed": false,
      "return_21": -0.3264816718054129,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-01-28",
      "code": "sz.002756",
      "allowed": false,
      "return_21": -0.16588638110544318,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-01-28",
      "code": "sh.600256",
      "allowed": false,
      "return_21": -0.11908396946564914,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-02-28",
      "code": "sz.300769",
      "allowed": true,
      "return_21": 0.1534877178175169,
      "reason": null
    },
    {
      "date": "2022-02-28",
      "code": "sz.300681",
      "allowed": false,
      "return_21": -0.06425339366515836,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-02-28",
      "code": "sh.600256",
      "allowed": true,
      "return_21": 0.13036565977742431,
      "reason": null
    },
    {
      "date": "2022-02-28",
      "code": "sz.002756",
      "allowed": true,
      "return_21": 0.3692635085122138,
      "reason": null
    },
    {
      "date": "2022-02-28",
      "code": "sh.600744",
      "allowed": false,
      "return_21": -0.03333333333333288,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-03-31",
      "code": "sz.300769",
      "allowed": false,
      "return_21": -0.07813259847625198,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-03-31",
      "code": "sz.300681",
      "allowed": false,
      "return_21": -0.17333463758192313,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-03-31",
      "code": "sh.688037",
      "allowed": false,
      "return_21": -0.05840151038388908,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-04-29",
      "code": "sz.300769",
      "allowed": false,
      "return_21": -0.21075191998571174,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-04-29",
      "code": "sz.300681",
      "allowed": false,
      "return_21": -0.1903416072745141,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-04-29",
      "code": "sz.002407",
      "allowed": false,
      "return_21": -0.1960616552016482,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-05-31",
      "code": "sz.300769",
      "allowed": true,
      "return_21": 0.24883713874300217,
      "reason": null
    },
    {
      "date": "2022-05-31",
      "code": "sz.300681",
      "allowed": true,
      "return_21": 0.23244327828368627,
      "reason": null
    },
    {
      "date": "2022-05-31",
      "code": "sz.001979",
      "allowed": false,
      "return_21": -0.19198448610213326,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-06-30",
      "code": "sz.300769",
      "allowed": true,
      "return_21": 0.37505467514551993,
      "reason": null
    },
    {
      "date": "2022-06-30",
      "code": "sz.300351",
      "allowed": true,
      "return_21": 0.23612139156180634,
      "reason": null
    },
    {
      "date": "2022-07-29",
      "code": "sz.300769",
      "allowed": false,
      "return_21": -0.12307918175589694,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-07-29",
      "code": "sz.300351",
      "allowed": true,
      "return_21": 0.07065868263473019,
      "reason": null
    },
    {
      "date": "2022-07-29",
      "code": "sz.002756",
      "allowed": false,
      "return_21": -0.06215097562577998,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-08-31",
      "code": "sz.300769",
      "allowed": false,
      "return_21": -0.14297938337299776,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-08-31",
      "code": "sz.300351",
      "allowed": false,
      "return_21": -0.05477031802120158,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-08-31",
      "code": "sz.002756",
      "allowed": false,
      "return_21": -0.041313483866372014,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-08-31",
      "code": "sh.603871",
      "allowed": false,
      "return_21": -0.026262626262626654,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-09-30",
      "code": "sz.300681",
      "allowed": false,
      "return_21": -0.2091525423728816,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-09-30",
      "code": "sz.300351",
      "allowed": false,
      "return_21": -0.13582554517133982,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-09-30",
      "code": "sh.603871",
      "allowed": false,
      "return_21": -0.016078838174273802,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-09-30",
      "code": "sz.300481",
      "allowed": false,
      "return_21": -0.029881055990716,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-10-31",
      "code": "sz.300109",
      "allowed": false,
      "return_21": -0.13798754506719113,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-10-31",
      "code": "sz.002336",
      "allowed": false,
      "return_21": -0.22127139364303217,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-10-31",
      "code": "sh.600256",
      "allowed": false,
      "return_21": -0.23053892215568883,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-10-31",
      "code": "sz.300481",
      "allowed": false,
      "return_21": -0.25186170212765924,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-10-31",
      "code": "sh.603871",
      "allowed": true,
      "return_21": 0.0023809523809519284,
      "reason": null
    },
    {
      "date": "2022-11-30",
      "code": "sh.600256",
      "allowed": true,
      "return_21": 0.06679960119641093,
      "reason": null
    },
    {
      "date": "2022-11-30",
      "code": "sz.300525",
      "allowed": false,
      "return_21": -0.09807516040329967,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-11-30",
      "code": "sz.002336",
      "allowed": true,
      "return_21": 0.20179372197309386,
      "reason": null
    },
    {
      "date": "2022-11-30",
      "code": "sh.603871",
      "allowed": false,
      "return_21": -0.018614270941055056,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-11-30",
      "code": "sh.600971",
      "allowed": true,
      "return_21": 0.05269761606022594,
      "reason": null
    },
    {
      "date": "2022-12-30",
      "code": "sz.002336",
      "allowed": true,
      "return_21": 1.336239103362391,
      "reason": null
    },
    {
      "date": "2022-12-30",
      "code": "sz.300525",
      "allowed": false,
      "return_21": -0.022222222222222143,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-12-30",
      "code": "sz.000006",
      "allowed": false,
      "return_21": -0.01869158878504662,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2022-12-30",
      "code": "sh.603871",
      "allowed": true,
      "return_21": 0.0823754789272031,
      "reason": null
    }
  ],
  "baseline_top_three": [
    "sz.002336",
    "sz.002756",
    "sh.600256"
  ],
  "entry_matches": [
    {
      "code": "sz.002756",
      "opened": "2021-02-01",
      "same_entry_date": false,
      "daily_exit_closed": "2022-01-19",
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": 21998.46,
      "recent_entry_completed_pnl": null
    },
    {
      "code": "sz.002756",
      "opened": "2022-02-07",
      "same_entry_date": false,
      "daily_exit_closed": "2022-02-10",
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": -430.59,
      "recent_entry_completed_pnl": null
    },
    {
      "code": "sh.600256",
      "opened": "2022-02-07",
      "same_entry_date": false,
      "daily_exit_closed": "2022-02-08",
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": -27.12,
      "recent_entry_completed_pnl": null
    },
    {
      "code": "sh.600256",
      "opened": "2022-03-01",
      "same_entry_date": true,
      "daily_exit_closed": "2022-10-12",
      "recent_entry_closed": "2022-10-12",
      "daily_exit_completed_pnl": 13503.66,
      "recent_entry_completed_pnl": 14090.91
    },
    {
      "code": "sz.002756",
      "opened": "2022-03-01",
      "same_entry_date": true,
      "daily_exit_closed": "2022-07-27",
      "recent_entry_closed": "2022-07-27",
      "daily_exit_completed_pnl": 951.96,
      "recent_entry_completed_pnl": 951.96
    },
    {
      "code": "sz.002756",
      "opened": "2022-08-01",
      "same_entry_date": false,
      "daily_exit_closed": "2022-08-17",
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": 1563.9,
      "recent_entry_completed_pnl": null
    },
    {
      "code": "sz.002756",
      "opened": "2022-09-01",
      "same_entry_date": false,
      "daily_exit_closed": "2022-09-02",
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": -98.66,
      "recent_entry_completed_pnl": null
    },
    {
      "code": "sz.002336",
      "opened": "2022-11-01",
      "same_entry_date": false,
      "daily_exit_closed": "2022-12-23",
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": 24596.4,
      "recent_entry_completed_pnl": null
    },
    {
      "code": "sh.600256",
      "opened": "2022-11-01",
      "same_entry_date": false,
      "daily_exit_closed": null,
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": null,
      "recent_entry_completed_pnl": null
    }
  ]
}
```

## 边界与审计

- 过滤数量是月末买入计划数，不是实际成交数；期末未成交计划也保留检查记录。
- 每段独立初始10万元，不拼接净值；两段均为已使用的探索数据，不是独立样本外。
- 费用与滑点已计入净收益；期末持仓按原账务估值，未伪造成已平仓利润。
- 全部股票贡献保留于comparison.json；同日入场可能股数不同，差额不代表纯因果贡献。
- 股票池时点性、公司行动来源和日线成交模型限制保留；不据此声称未来盈利。
- 不调用AI、不读取2025价格、不采集、不搜索参数、不部署生产。
- 未做非强制format/mypy及实机UI验收；图表只检查数据/结构，未做浏览器视觉验收。

```json
{
  "status": "not_adopted_development_failed",
  "new_backtests_used": 1,
  "new_backtests_max": 3,
  "prior_monthly_actual_starts": 6,
  "monthly_series_total": 7,
  "tests": {
    "passed": 144,
    "failed": 0,
    "skipped": 0
  },
  "gates": {
    "development": {
      "passed": false,
      "checks": {
        "known_valuation": true,
        "positive_net_return": true,
        "drawdown_within_25pct": true,
        "completed_trades_at_least_20": false
      },
      "failed": [
        "completed_trades_at_least_20"
      ]
    }
  },
  "per_case": {
    "development": {
      "seconds": 1.889,
      "peak_rss_mib": 397.765625,
      "reconciliation": {
        "sessions_reconciled": 485,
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
  "protection": {
    "checked": 2737,
    "changed": [],
    "frozen_sha256_changed": [],
    "other_data_check": "stat_only_no_sealed_price_reads"
  },
  "measurement": {
    "seconds": 6.445,
    "peak_rss_mib": 410.046875,
    "workers": 1,
    "numeric_threads": 1
  },
  "chart": {
    "points_by_stage": {
      "development": 485
    },
    "bytes": 4881656,
    "external_scripts": false,
    "visual_browser_check": false,
    "segments_are_separate_accounts_not_stitched": true
  }
}
```
