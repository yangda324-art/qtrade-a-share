# V3 收回即确认：固定规则对照

## 结论

**不采用 V3。本轮结束，不追加候选。**

只取消多日等待确认，原V2、风险、退出、账务、数据和默认配置保持不变。
确认时点提前会机械改变ATR、入场价、股数与2R/3R绝对价，并可能增加候选事件；没有更改公式和阈值。
所有年份已被研究，本结果不是新的独立样本外证明。

## 同口径结果

每段独立初始资金100000元，含成本与期末持仓估值；不能把各段收益直接相乘。
| 时间段 | 版本 | 净收益 | 最大回撤 | 信号/买入/完成 | 期末未完周期 | 费用元 | 滑点元 | 换手倍数 | 平均仓位 | 平均持有交易日 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| train | v2 | 0.2038% | -0.5361% | 14/5/4 | 1 | 76.24 | 24.00 | 0.5601 | 0.1922% | 7.25 |
| train | v3 | -0.1196% | -2.2325% | 24/13/11 | 2 | 226.64 | 80.89 | 2.0810 | 0.5990% | 5.18 |
| validation | v2 | -1.0228% | -1.4082% | 6/3/3 | 0 | 54.81 | 18.96 | 0.5006 | 0.6485% | 8.33 |
| validation | v3 | -1.9246% | -3.3614% | 13/11/11 | 0 | 248.64 | 85.61 | 2.5664 | 3.2538% | 7.55 |
| test | v2 | -2.1710% | -3.9623% | 21/12/11 | 1 | 167.04 | 54.79 | 1.8747 | 3.1106% | 8.82 |
| test | v3 | -2.3400% | -6.0871% | 35/24/22 | 2 | 387.03 | 163.64 | 4.9719 | 7.3471% | 8.82 |

train=2020-2022；validation=2023；test=2024。test只是历史分段名称，不代表未见数据。
持有交易日包括买入和最后卖出日，仅对已完成周期求均值；期末未平仓/未完权益单列。
费用与滑点已体现在净收益，不再次扣减。

## 补充指标

| 时间段 | 版本 | Sharpe | Sortino | 年化波动 | 胜率 | 成交笔数 | 最大仓位 |
|---|---|---:|---:|---:|---:|---:|---:|
| train | v2 | -3.3281 | -5.3164 | 0.5734% | 25.0000% | 10 | 6.9005% |
| train | v3 | -1.6511 | -2.6011 | 1.2200% | 27.2727% | 26 | 23.9398% |
| validation | v2 | -3.9584 | -4.3163 | 0.7700% | 0.0000% | 6 | 14.6009% |
| validation | v3 | -1.8357 | -2.1872 | 2.1684% | 27.2727% | 24 | 47.8243% |
| test | v2 | -1.5371 | -1.9071 | 2.7508% | 9.0909% | 24 | 44.5094% |
| test | v3 | -0.8437 | -1.0193 | 5.1143% | 18.1818% | 52 | 82.7292% |

## 预先冻结的采用门槛

| 阶段 | 净收益为正 | 净收益高于V2 | 回撤不增加 | 完成交易至少5笔 |
|---|---|---|---|---|
| validation | 未通过 | 未通过 | 未通过 | 通过 |
| test | 未通过 | 未通过 | 未通过 | 通过 |

2023+2024完成交易合计 33，要求至少20。
最低交易数只是工程验收线，不是统计有效性的证明。
未通过项：`["validation:positive_net_return", "validation:higher_net_return_than_v2", "validation:drawdown_no_worse", "test:positive_net_return", "test:higher_net_return_than_v2", "test:drawdown_no_worse"]`。

## 拒单与估值

- train/v2：拒单 `{"stop_distance_too_wide": 9, "T1_or_bonus_listing_lock": 1}`；首次未知估值 `None`。
- train/v3：拒单 `{"stop_distance_too_wide": 7, "already_held_or_pending_entitlement": 2, "risk_cash_lot_or_prior_volume_limit": 2, "T1_or_bonus_listing_lock": 1}`；首次未知估值 `None`。
- validation/v2：拒单 `{"stop_distance_too_wide": 3, "prior_volume_limit": 1}`；首次未知估值 `None`。
- validation/v3：拒单 `{"prior_volume_limit": 1, "already_held_or_pending_entitlement": 1, "T1_or_bonus_listing_lock": 1, "stop_distance_too_wide": 1}`；首次未知估值 `None`。
- test/v2：拒单 `{"stop_distance_too_wide": 8, "risk_cash_lot_or_prior_volume_limit": 1}`；首次未知估值 `None`。
- test/v3：拒单 `{"stop_distance_too_wide": 8, "already_held_or_pending_entitlement": 2, "risk_cash_lot_or_prior_volume_limit": 1, "T1_or_bonus_listing_lock": 3}`；首次未知估值 `None`。

## 边界

- 使用原有100股；股票池未认证PIT，部分公司行动原始证据与退市清偿仍有限制。
- 日线成交、排队、滑点、分红税准备金都是既有模型假设，不能等同券商真实执行。
- 可能跨公司行动的持仓仍进入原历史账本；未知估值使该段不通过，绝不填零来产生盈利。
- V3不再等待，可能对连续扫低日发出意图；原账户仍拒绝重复持仓加仓。
- 不将本次对照解释为T+1的因果实验，不改变上一轮核心形态研究结论。
- 不修改默认策略、不交易、不扩大采集、不调用AI、不搜索参数、不追加V4。

## 验证与资源

```json
{
  "tests": {
    "passed": 129,
    "failed": 0,
    "skipped": 0
  },
  "symbols": 100,
  "v2_all_three_archives_reproduced_exactly": true,
  "account_backtests": 6,
  "per_case": {
    "train:v2": {
      "seconds": 2.334,
      "peak_rss_mib": 353.766
    },
    "train:v3": {
      "seconds": 2.376,
      "peak_rss_mib": 356.094
    },
    "validation:v2": {
      "seconds": 3.134,
      "peak_rss_mib": 402.938
    },
    "validation:v3": {
      "seconds": 3.088,
      "peak_rss_mib": 404.875
    },
    "test:v2": {
      "seconds": 3.748,
      "peak_rss_mib": 449.562
    },
    "test:v3": {
      "seconds": 3.666,
      "peak_rss_mib": 451.766
    }
  },
  "decision": "do_not_adopt",
  "network_calls": 0,
  "llm_calls": 0,
  "parameter_search": false,
  "production_switched": false,
  "protection": {
    "checked": 2578,
    "changed": []
  },
  "measurement": {
    "seconds": 25.999,
    "workers": 1,
    "numeric_threads": 1,
    "peak_rss_mib": 451.766
  }
}
```
