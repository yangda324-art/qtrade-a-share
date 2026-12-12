# 最近21日入场过滤：用户授权剩余两段

状态：`not_adopted_exploration_failed`。

首段仅19笔完成周期，不满足原20笔门槛；用户事后接受这一次不足并授权继续。
旧记录不改，不能称为原三段门槛全部通过；后段最低完成周期仍为20笔。

| 阶段 | 版本 | 累计净收益 | 最大回撤 | 买入/完成 | 费用/滑点元 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2021-2022（仅读归档，例外接受） | recent_entry | 45.49% | -15.29% | 20/19 | 569.03/328.40 |
| exploration | daily_exit | -5.50% | -27.46% | 62/58 | 1119.31/422.00 |
| exploration | recent_entry | -10.85% | -29.26% | 30/27 | 523.91/261.00 |
| exploration_stress | 未启动/未成功产出 | - | - | - | - |

2023-2024基础成本须净收益>0、回撤<=25%、完成周期>=20、无未知估值；
通过后才运行双倍费用、10bp滑点压力场景，压力段须净收益>0且无未知估值。任何失败/异常即停止。
两段独立初始10万元，不承接首段账户。daily_exit是原每日退出归档，recent_entry是本候选。
原每日退出无同成本压力归档，不额外重跑补齐，不做伪同口径对照。

## exploration

```json
{
  "performance": {
    "total_return": -0.10852910000000004,
    "annual_return": -0.05806107969750718,
    "annual_volatility": 0.14682045767897234,
    "sharpe": -0.46900629226113333,
    "sortino": -0.6661577243089372,
    "calmar": -0.19844876887914173,
    "max_drawdown": -0.292574653022248,
    "max_drawdown_duration_days": 539,
    "win_rate": 0.2962962962962963,
    "profit_loss_ratio": 0.4847781142090485,
    "n_trades": 27,
    "final_equity": 89147.09,
    "initial_equity": 100000.0,
    "raw": {
      "risk_free_rate": 0.02,
      "daily_observations": 484,
      "traded_notional": 682153.0,
      "average_equity": 90815.1053814433,
      "turnover_definition": "gross_traded_notional/average_equity",
      "exposure_definition": "market_value/total_assets",
      "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
    },
    "n_fills": 57,
    "turnover": 7.511448642104288,
    "average_exposure": 0.274466265887534,
    "max_exposure": 0.7311848683704169
  },
  "counts": {
    "symbols": 100,
    "sessions": 484,
    "fills": 57,
    "buy_fills": 30,
    "round_trips": 27,
    "rejections": {
      "cash_weight_lot_or_prior_volume_limit": 2,
      "opening_price_limit_queue_unknown": 3
    },
    "signal_skip_counts_including_warmup": {
      "monthly_warmup": 32419,
      "halt_or_ambiguous_activity": 592,
      "missing_bar": 3097
    },
    "entry_filter_checks": 83,
    "entry_filter_allowed": 35,
    "entry_filter_skips": {
      "recent_return_not_positive": 48
    }
  },
  "diagnostics": {
    "yearly_continuous_account": {
      "2023": {
        "opening_equity": 100000.0,
        "closing_equity": 93261.68,
        "unknown": false,
        "return": -0.06738320000000009
      },
      "2024": {
        "opening_equity": 93261.68,
        "closing_equity": 89147.09,
        "unknown": false,
        "return": -0.044118763462120736
      }
    },
    "csi300_price_open_to_close_reference": 0.0181301166413097,
    "benchmark_is_not_investable_total_return_or_risk_matched": true,
    "top_three_share_of_positive_closed_pnl": 0.8667866446370982,
    "positive_closed_pnl_sum": 5289.86,
    "mean_completed_holding_sessions": 24.296296296296298
  },
  "gate": {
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
  },
  "open_cycles": 3,
  "filter_checks": [
    {
      "date": "2023-01-31",
      "code": "sz.002336",
      "allowed": false,
      "return_21": -0.03089887640449418,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-01-31",
      "code": "sh.600256",
      "allowed": true,
      "return_21": 0.12803532008830043,
      "reason": null
    },
    {
      "date": "2023-01-31",
      "code": "sh.603871",
      "allowed": true,
      "return_21": 0.10646211064621092,
      "reason": null
    },
    {
      "date": "2023-01-31",
      "code": "sz.000006",
      "allowed": false,
      "return_21": -0.045685279187817396,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-01-31",
      "code": "sh.600583",
      "allowed": true,
      "return_21": 0.1769911504424777,
      "reason": null
    },
    {
      "date": "2023-02-28",
      "code": "sh.688037",
      "allowed": true,
      "return_21": 0.133981834793357,
      "reason": null
    },
    {
      "date": "2023-02-28",
      "code": "sh.600583",
      "allowed": true,
      "return_21": 0.036474164133738496,
      "reason": null
    },
    {
      "date": "2023-02-28",
      "code": "sz.300525",
      "allowed": true,
      "return_21": 0.0032725572697525074,
      "reason": null
    },
    {
      "date": "2023-03-31",
      "code": "sh.603871",
      "allowed": true,
      "return_21": 0.08876961189099952,
      "reason": null
    },
    {
      "date": "2023-03-31",
      "code": "sz.300525",
      "allowed": true,
      "return_21": 0.033494931687968243,
      "reason": null
    },
    {
      "date": "2023-03-31",
      "code": "sh.600583",
      "allowed": false,
      "return_21": -0.11671469740634033,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-03-31",
      "code": "sh.600256",
      "allowed": false,
      "return_21": -0.12900188323917128,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-03-31",
      "code": "sz.300109",
      "allowed": false,
      "return_21": -0.028056112224448593,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-04-28",
      "code": "sz.300698",
      "allowed": false,
      "return_21": -0.038098830629950675,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-04-28",
      "code": "sz.300550",
      "allowed": true,
      "return_21": 0.04267931238885625,
      "reason": null
    },
    {
      "date": "2023-04-28",
      "code": "sh.688037",
      "allowed": true,
      "return_21": 0.3634844868735083,
      "reason": null
    },
    {
      "date": "2023-05-31",
      "code": "sz.002174",
      "allowed": false,
      "return_21": -0.10493230174081214,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-05-31",
      "code": "sh.688037",
      "allowed": false,
      "return_21": -0.004697676073882051,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-05-31",
      "code": "sh.600105",
      "allowed": false,
      "return_21": -0.04580152671755766,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-05-31",
      "code": "sz.300058",
      "allowed": false,
      "return_21": -0.020535714285714213,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-06-30",
      "code": "sz.002174",
      "allowed": false,
      "return_21": -0.10352187833511206,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-06-30",
      "code": "sh.688037",
      "allowed": false,
      "return_21": -0.09324834611754651,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-06-30",
      "code": "sh.603773",
      "allowed": true,
      "return_21": 0.16932197110040725,
      "reason": null
    },
    {
      "date": "2023-06-30",
      "code": "sh.600105",
      "allowed": true,
      "return_21": 0.14263803680981546,
      "reason": null
    },
    {
      "date": "2023-06-30",
      "code": "sz.300698",
      "allowed": true,
      "return_21": 0.12435643564356447,
      "reason": null
    },
    {
      "date": "2023-07-31",
      "code": "sh.603773",
      "allowed": false,
      "return_21": -0.0979087452471481,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-07-31",
      "code": "sz.002174",
      "allowed": false,
      "return_21": -0.20357142857142863,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-07-31",
      "code": "sh.603779",
      "allowed": false,
      "return_21": -0.16307161345987942,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-07-31",
      "code": "sz.300698",
      "allowed": false,
      "return_21": -0.11905600563578755,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-08-31",
      "code": "sh.600105",
      "allowed": false,
      "return_21": -0.1430517711171666,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-08-31",
      "code": "sh.603773",
      "allowed": true,
      "return_21": 0.013311148086522229,
      "reason": null
    },
    {
      "date": "2023-08-31",
      "code": "sh.600583",
      "allowed": false,
      "return_21": -0.05977382875605797,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-08-31",
      "code": "sz.002174",
      "allowed": false,
      "return_21": -0.025525525525525672,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-08-31",
      "code": "sh.603779",
      "allowed": false,
      "return_21": -0.04270833333333357,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-09-28",
      "code": "sh.600105",
      "allowed": false,
      "return_21": -0.046367851622875156,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-09-28",
      "code": "sz.300058",
      "allowed": false,
      "return_21": -0.15451577801958627,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-09-28",
      "code": "sz.002174",
      "allowed": false,
      "return_21": -0.11596385542168641,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-09-28",
      "code": "sh.603779",
      "allowed": false,
      "return_21": -0.0467899891186071,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-10-31",
      "code": "sh.600895",
      "allowed": true,
      "return_21": 0.0946069469835471,
      "reason": null
    },
    {
      "date": "2023-10-31",
      "code": "sh.600105",
      "allowed": false,
      "return_21": -0.12038523274478374,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-10-31",
      "code": "sz.300058",
      "allowed": false,
      "return_21": -0.07782101167315225,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-10-31",
      "code": "sz.000932",
      "allowed": false,
      "return_21": -0.053571428571428936,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-11-30",
      "code": "sh.600105",
      "allowed": false,
      "return_21": -0.0381426202321723,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-11-30",
      "code": "sz.002792",
      "allowed": false,
      "return_21": -0.06475984889368602,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-11-30",
      "code": "sh.603779",
      "allowed": false,
      "return_21": -0.036217303822937974,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-12-29",
      "code": "sz.300351",
      "allowed": false,
      "return_21": -0.20613026819923408,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2023-12-29",
      "code": "sh.603536",
      "allowed": true,
      "return_21": 0.12454742939898655,
      "reason": null
    },
    {
      "date": "2023-12-29",
      "code": "sh.600105",
      "allowed": false,
      "return_21": -0.04482758620689664,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-01-31",
      "code": "sh.600971",
      "allowed": false,
      "return_21": -0.04861111111111127,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-01-31",
      "code": "sh.603773",
      "allowed": false,
      "return_21": -0.3206907184705522,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-01-31",
      "code": "sh.603779",
      "allowed": false,
      "return_21": -0.15587044534412975,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-01-31",
      "code": "sh.600895",
      "allowed": false,
      "return_21": -0.16770833333333324,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-02-29",
      "code": "sh.600971",
      "allowed": true,
      "return_21": 0.1875,
      "reason": null
    },
    {
      "date": "2024-02-29",
      "code": "sh.600895",
      "allowed": true,
      "return_21": 0.16715542521994142,
      "reason": null
    },
    {
      "date": "2024-02-29",
      "code": "sz.002028",
      "allowed": true,
      "return_21": 0.1096899224806196,
      "reason": null
    },
    {
      "date": "2024-02-29",
      "code": "sh.600020",
      "allowed": true,
      "return_21": 0.04899135446685876,
      "reason": null
    },
    {
      "date": "2024-03-29",
      "code": "sh.603536",
      "allowed": true,
      "return_21": 0.032977691561590694,
      "reason": null
    },
    {
      "date": "2024-03-29",
      "code": "sh.603779",
      "allowed": false,
      "return_21": -0.008565310492505418,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-03-29",
      "code": "sh.600895",
      "allowed": false,
      "return_21": -0.003015075376884724,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-03-29",
      "code": "sz.002028",
      "allowed": true,
      "return_21": 0.04173943415997172,
      "reason": null
    },
    {
      "date": "2024-04-30",
      "code": "sz.300290",
      "allowed": false,
      "return_21": -0.1359605911330053,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-04-30",
      "code": "sh.603779",
      "allowed": true,
      "return_21": 0.004366812227073913,
      "reason": null
    },
    {
      "date": "2024-04-30",
      "code": "sz.002028",
      "allowed": true,
      "return_21": 0.11885949845414023,
      "reason": null
    },
    {
      "date": "2024-05-31",
      "code": "sz.300290",
      "allowed": true,
      "return_21": 0.49134948096885767,
      "reason": null
    },
    {
      "date": "2024-05-31",
      "code": "sh.600971",
      "allowed": true,
      "return_21": 0.06562717863463274,
      "reason": null
    },
    {
      "date": "2024-05-31",
      "code": "sh.603871",
      "allowed": true,
      "return_21": 0.07771609833465476,
      "reason": null
    },
    {
      "date": "2024-05-31",
      "code": "sz.002028",
      "allowed": true,
      "return_21": 0.09758754863813213,
      "reason": null
    },
    {
      "date": "2024-06-28",
      "code": "sz.002028",
      "allowed": false,
      "return_21": -0.08159175508725036,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-06-28",
      "code": "sh.600968",
      "allowed": false,
      "return_21": -0.028863263466827105,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-07-31",
      "code": "sh.600968",
      "allowed": false,
      "return_21": -0.09389671361502328,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-07-31",
      "code": "sz.300698",
      "allowed": false,
      "return_21": -0.06173913043478341,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-08-30",
      "code": "sh.600971",
      "allowed": false,
      "return_21": -0.09583736689254574,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-08-30",
      "code": "sz.300698",
      "allowed": true,
      "return_21": 0.01393329617787642,
      "reason": null
    },
    {
      "date": "2024-08-30",
      "code": "sh.600968",
      "allowed": true,
      "return_21": 0.12565445026178068,
      "reason": null
    },
    {
      "date": "2024-09-30",
      "code": "sh.600968",
      "allowed": true,
      "return_21": 0.08872901678657108,
      "reason": null
    },
    {
      "date": "2024-09-30",
      "code": "sz.002028",
      "allowed": true,
      "return_21": 0.16194968553459144,
      "reason": null
    },
    {
      "date": "2024-09-30",
      "code": "sh.600368",
      "allowed": true,
      "return_21": 0.09971509971510018,
      "reason": null
    },
    {
      "date": "2024-10-31",
      "code": "sz.002625",
      "allowed": true,
      "return_21": 1.1009214244768466,
      "reason": null
    },
    {
      "date": "2024-10-31",
      "code": "sh.600968",
      "allowed": true,
      "return_21": 0.0765432098765435,
      "reason": null
    },
    {
      "date": "2024-11-29",
      "code": "sz.000006",
      "allowed": false,
      "return_21": -0.09562563580874872,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-11-29",
      "code": "sz.300348",
      "allowed": false,
      "return_21": -0.06622516556291425,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-12-31",
      "code": "sz.000006",
      "allowed": false,
      "return_21": -0.21035598705501612,
      "reason": "recent_return_not_positive"
    },
    {
      "date": "2024-12-31",
      "code": "sz.300348",
      "allowed": false,
      "return_21": -0.14880952380952372,
      "reason": "recent_return_not_positive"
    }
  ],
  "entry_matches": [
    {
      "code": "sz.300058",
      "opened": "2023-06-01",
      "same_entry_date": false,
      "daily_exit_closed": "2023-06-20",
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": 1274.31,
      "recent_entry_completed_pnl": null
    },
    {
      "code": "sz.300058",
      "opened": "2023-10-09",
      "same_entry_date": false,
      "daily_exit_closed": "2023-11-14",
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": 252.64,
      "recent_entry_completed_pnl": null
    },
    {
      "code": "sz.300290",
      "opened": "2024-05-06",
      "same_entry_date": false,
      "daily_exit_closed": null,
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": null,
      "recent_entry_completed_pnl": null
    },
    {
      "code": "sz.002625",
      "opened": "2024-11-01",
      "same_entry_date": true,
      "daily_exit_closed": null,
      "recent_entry_closed": null,
      "daily_exit_completed_pnl": null,
      "recent_entry_completed_pnl": null
    }
  ]
}
```

## 边界与执行

- 策略、参数、后段门槛、风控及账务不变。旧首段和旧基线均未重新回测。
- 原首段门槛未过的记录永久保留，本次是看到结果后的例外授权，不是预先全部通过。
- 每个账户独立，不拼接净值；2020-2024已反复使用，不是独立样本外证明。
- 费用和模型滑点已入净收益，期末持仓只按原估值，不算完成交易。
- 股票池时点性、公司行动来源和日线执行假设限制保留；不保证未来盈利。
- 不调用AI、不读取2025、不扩大采集、不搜索参数、不切换生产或实盘。
- 非强制format/mypy和实机UI未验收；图表仅检查结构和数据，未做浏览器视觉验收。

```json
{
  "status": "not_adopted_exploration_failed",
  "continuation_starts": 1,
  "new_backtests_used": 2,
  "new_backtests_max": 3,
  "monthly_series_total": 8,
  "development_original_gate": {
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
  "post_result_exception": true,
  "accepted_development_completed_trades": 19,
  "global_minimum_completed_trades": 20,
  "development_rerun": false,
  "baseline_backtests_rerun": 0,
  "strategy_changed": false,
  "tests": {
    "passed": 160,
    "failed": 0,
    "skipped": 0
  },
  "gates": {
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
    "exploration": {
      "seconds": 2.504,
      "peak_rss_mib": 465.203125,
      "reconciliation": {
        "sessions_reconciled": 484,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    }
  },
  "read_2025_prices": false,
  "llm_calls": 0,
  "network_calls": 0,
  "parameter_search": false,
  "production_changed": false,
  "protection": {
    "checked": 2753,
    "changed": [],
    "frozen_sha256_changed": [],
    "other_data_check": "stat_only_no_sealed_price_reads"
  },
  "measurement": {
    "seconds": 7.401,
    "peak_rss_mib": 482.8125,
    "workers": 1,
    "numeric_threads": 1
  },
  "chart": {
    "points_by_stage": {
      "exploration": 484
    },
    "bytes": 4882643,
    "external_scripts": false,
    "visual_browser_check": false,
    "segments_are_separate_accounts_not_stitched": true
  }
}
```
