# 表二：固定分组的月度经济收益

税前、未扣交易费用/滑点的月度算术均值，不是组合累计收益。仅完整月，五组从低分到高分。

| 区间 | Q1 | Q2 | Q3 | Q4 | Q5 | Q5-Q1 | 差值95%区间 | 原前5 | 合格截面 | 前5超额 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 2021-2022 | 1.345% | 0.795% | 0.293% | 0.718% | 2.392% | 1.047% | -3.336% ~ 5.422% | 2.832% | 1.107% | 1.725% |
| 2023-2024 | -1.115% | 0.433% | -2.167% | -2.482% | -2.050% | -0.935% | -3.627% ~ 2.163% | -2.312% | -1.468% | -0.844% |

## 覆盖与执行限制 2021-01-04至2022-12-30

```json
{
  "eligible_observations": 968,
  "known_observations": 913,
  "unknown_labels": {
    "period_boundary": 55
  },
  "execution_flags": {
    "entry:opening_price_limit_queue_unknown": 3,
    "exit:halt_or_ambiguous_activity": 2,
    "path_halt_or_ambiguous_activity": 6,
    "exit:cash_claim_not_paid_before_open": 2,
    "entry:ex_date_original_intent_expired": 2,
    "exit:opening_price_limit_queue_unknown": 1,
    "entry:halt_or_ambiguous_activity": 1
  }
}
```
逐月各组人数、未知标签、完整资格名单见result.json；缺失月份不填零、不重新分组。

## 覆盖与执行限制 2023-01-03至2024-12-31

```json
{
  "eligible_observations": 824,
  "known_observations": 733,
  "unknown_labels": {
    "period_boundary": 91
  },
  "execution_flags": {
    "path_halt_or_ambiguous_activity": 3,
    "entry:opening_price_limit_queue_unknown": 8,
    "exit:cash_claim_not_paid_before_open": 1,
    "entry:ex_date_original_intent_expired": 1
  }
}
```
逐月各组人数、未知标签、完整资格名单见result.json；缺失月份不填零、不重新分组。
