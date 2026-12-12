# 固定月度动量：最终报告

状态：`not_adopted_development_failed`。

一个候选，I[t-21]/I[t-252]-1，月末正分前5名，次日开盘执行，续持不加仓，月末落选退出。
日常MA20策略退出移除；原账户、风险门禁、T+1、分红账务、退出每日重试未放宽。
开发2021-2022，2020只预热；历史复核2023-2024。每段独立初始10万元，不拼接两段净值。
2020-2024已研究，不是新的独立样本外验证；2025没有读取。

| 阶段 | 净收益 | 最大回撤 | 买入/完成 | 费用 / 滑点元 | 换手 | 平均仓位 | 未完周期 |
|---|---:|---:|---:|---:|---:|---:|---:|
| development | 48.509% | -23.922% | 28/23 | 617.89 / 310.70 | 6.409 | 67.802% | 5 |
| exploration | 未运行或未成功产出 | - | - | - | - | - | - |
| exploration_stress | 未运行或未成功产出 | - | - | - | - | - | - |

费用与滑点已计入净收益，不重复扣减；未完周期按原账务估值，不虚构期末强制成交。
完成交易不足20笔是证据不足，即使正收益也不通过；不延长区间或放宽门槛。

## 门槛与停止

```json
{
  "development": {
    "passed": false,
    "checks": {
      "known_valuation": true,
      "positive_net_return": true,
      "drawdown_within_15pct": false,
      "completed_trades_at_least_20": true
    },
    "failed": [
      "drawdown_within_15pct"
    ]
  }
}
```

## development

```json
{
  "metrics": {
    "total_return": 0.48508510000000005,
    "annual_return": 0.22811736440321972,
    "annual_volatility": 0.278157397287506,
    "sharpe": 0.8067918230697682,
    "sortino": 1.1661194273562696,
    "calmar": 0.9535836489709317,
    "max_drawdown": -0.23922113665580844,
    "max_drawdown_duration_days": 223,
    "win_rate": 0.391304347826087,
    "profit_loss_ratio": 1.7959709169530955,
    "n_trades": 23,
    "final_equity": 148508.51,
    "initial_equity": 100000.0,
    "raw": {
      "risk_free_rate": 0.02,
      "daily_observations": 485,
      "traded_notional": 751167.2,
      "average_equity": 117203.1697325103,
      "turnover_definition": "gross_traded_notional/average_equity",
      "exposure_definition": "market_value/total_assets",
      "sharpe_definition": "mean_daily_excess/std_daily_excess*sqrt_252"
    },
    "n_fills": 51,
    "turnover": 6.409103113118604,
    "average_exposure": 0.6780196974801957,
    "max_exposure": 0.790254013569612
  },
  "diagnostics": {
    "yearly_continuous_account": {
      "2021": {
        "opening_equity": 100000.0,
        "closing_equity": 122355.83,
        "unknown": false,
        "return": 0.2235583000000001
      },
      "2022": {
        "opening_equity": 122355.83,
        "closing_equity": 148508.51,
        "unknown": false,
        "return": 0.21374281879335055
      }
    },
    "csi300_price_open_to_close_reference": -0.2573025150922802,
    "benchmark_is_not_investable_total_return_or_risk_matched": true,
    "top_three_share_of_positive_closed_pnl": 0.7808330151748312,
    "positive_closed_pnl_sum": 37612.28,
    "mean_completed_holding_sessions": 70.95652173913044
  },
  "counts": {
    "symbols": 100,
    "sessions": 485,
    "fills": 51,
    "buy_fills": 28,
    "round_trips": 23,
    "rejections": {
      "cash_weight_lot_or_prior_volume_limit": 16
    },
    "signal_skip_counts_including_warmup": {
      "monthly_warmup": 30511,
      "halt_or_ambiguous_activity": 404,
      "missing_bar": 481
    }
  },
  "final_account": {
    "date": "2022-12-30",
    "cash": 32268.31,
    "spendable": 31912.51,
    "receivables": 0.0,
    "tax_reserve": 355.8,
    "market_value": 116596.0,
    "known_net_assets": 148508.51,
    "net_assets": 148508.51,
    "unknown_claims": [],
    "indicative_halted_marks": [],
    "positions": [
      {
        "code": "sh.600256",
        "quantity": 2800,
        "sellable": 2800,
        "value": 25256.0,
        "status": "marked"
      },
      {
        "code": "sh.600971",
        "quantity": 1300,
        "sellable": 1300,
        "value": 9308.0,
        "status": "marked"
      },
      {
        "code": "sh.603871",
        "quantity": 600,
        "sellable": 600,
        "value": 13560.0,
        "status": "marked"
      },
      {
        "code": "sz.002336",
        "quantity": 2700,
        "sellable": 2700,
        "value": 50652.0,
        "status": "marked"
      },
      {
        "code": "sz.300525",
        "quantity": 900,
        "sellable": 900,
        "value": 17820.0,
        "status": "marked"
      }
    ]
  },
  "month_end_reviews": 24,
  "first_unknown": null
}
```

## 同口径对照

```json
{
  "status": "not_run_after_prior_gate_failure",
  "same_period_comparison": null
}
```
开发与旧版开发的起止不同，禁止直接比较；若开发失败则无2023-2024新结果，不为对照额外运行。

## 限制与完整产物

- 同段.json保存逐日账户、完整成交流水、月末入选/分数、拒单、持仓、未完周期及现金。
- 有成功产出阶段时生成EQUITY.html离线净值/回撤图；未知估值后留空，不画为零。
- 沪深300价格指数仅市场参照，未含分红/费用且仓位不匹配，不是可投资Alpha证明。
- 既有100股股票池非认证时点池；部分公司行动是次级来源；日线成交不是实际成交保证。
- 本候选一次性重建多个策略规则，不声称收益差能归因到某一个改动。
- 检验通过也仅为历史探索候选，不切换默认策略，不宣称稳定盈利。
- 不通过即停止，不追加新候选、搜索、采集或2025评估。
- 规则与复现命令见 ../PROTOCOL.md；原归档不改，原工作区入口拒绝覆写和隐式复跑。
- 全量测试/静态检查见 ../verification/checks.json；未做非门禁format/mypy及在线UI验收。

## 执行记录

```json
{
  "status": "not_adopted_development_failed",
  "tests": {
    "passed": 105,
    "failed": 0,
    "skipped": 0
  },
  "backtests_used": 1,
  "backtests_max": 3,
  "gates": {
    "development": {
      "passed": false,
      "checks": {
        "known_valuation": true,
        "positive_net_return": true,
        "drawdown_within_15pct": false,
        "completed_trades_at_least_20": true
      },
      "failed": [
        "drawdown_within_15pct"
      ]
    }
  },
  "per_case": {
    "development": {
      "seconds": 1.775,
      "peak_rss_mib": 409.219,
      "reconciliation": {
        "sessions_reconciled": 485,
        "journal_exact": true,
        "closed_pnls_exact": true,
        "strategy_backtests_consumed": 0
      }
    }
  },
  "read_2025_prices": false,
  "network_calls": 0,
  "llm_calls": 0,
  "parameter_search": false,
  "production_changed": false,
  "protection": {
    "checked": 2646,
    "changed": []
  },
  "measurement": {
    "seconds": 5.18,
    "peak_rss_mib": 430.438,
    "workers": 1,
    "numeric_threads": 1
  },
  "chart": {
    "points_by_stage": {
      "development": 485
    },
    "bytes": 4881488,
    "external_scripts": false,
    "visual_browser_check": false,
    "segments_are_separate_accounts_not_stitched": true
  }
}
```
