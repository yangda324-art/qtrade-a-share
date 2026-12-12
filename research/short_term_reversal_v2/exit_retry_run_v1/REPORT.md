# 清仓失败后逐日重试：固定单变量对照

## 冻结规则

原规则：连续入选则续持/按18%目标调整；落选才清仓。五日调仓不是五日强制卖出。清仓被拒或部分成交后，原实现丢弃剩余计划，等下一次五日调仓。
本次唯一变化：落选股票保留未完成清仓意图，每个后续市场交易日开盘最多尝试一次。重新入选时先取消旧意图；仍未入选时沿用原意图。没有新增止损或最长持有期规则。
每次仍检查涨跌停、停牌、T+1、送股上市锁定、整手/零股、前一日1%成交量上限和费用。不重试买单或仍入选股票的减仓，不增加盘中交易，不将缺失行情或退市持仓变成假成交。
提前回收的现金等待原定调仓日再投入，之后因净资产变化引起的仓位变化属于单规则的后续影响。这是真正重新运行的策略对照，不是同成交路径费用加回。

## 主要结果

| 区间 | 原收益 | 重试收益 | 差值（百分点） | 原最大回撤 | 重试最大回撤 |
|---|---:|---:|---:|---:|---:|
| 2020–2022 开发段 | -52.51% | -53.89% | -1.38 | -58.49% | -57.15% |
| 2023–2024 探索验证段 | -30.98% | -30.98% | +0.00 | -62.69% | -62.69% |

## 2020–2022 开发段

首次账户差异：2020-02-04。
默认模式完整结果与旧文件逐字段一致，不只比较收益。两组的选股日期、入选名称及分数一致：True。
重试统计：{"intents_with_retries": 10, "extra_attempts": 38, "extra_attempts_with_fills": 10, "extra_rejected_attempts": 28, "reselected_cancellations": 0, "rejection_reasons": {"opening_price_limit_queue_unknown": 9, "halt_or_ambiguous_activity": 24, "cash_lot_T1_listing_or_prior_volume_limit": 3}}。
期末未完成清仓意图：0；估值未知：{'original': None, 'retry': None}。

| 指标 | 原规则 | 重试规则 |
|---|---:|---:|
| annual_return | -22.72% | -23.51% |
| annual_volatility | 26.68% | 26.29% |
| sharpe | -0.906 | -0.962 |
| sortino | -1.176 | -1.242 |
| turnover | 206.995 | 205.757 |
| average_exposure | 77.78% | 76.86% |
| win_rate | 41.08% | 40.95% |
| n_fills | 1268.000 | 1260.000 |
| n_trades | 611.000 | 608.000 |

换手为区间双边成交额/平均净资产，不是年化单边换手。

| 金额（元） | 原规则 | 重试规则 |
|---|---:|---:|
| net_pnl | -52,511.75 | -53,891.06 |
| gross_pnl | -33,833.51 | -35,900.01 |
| fees | 13,784.44 | 13,344.23 |
| slippage | 4,669.90 | 4,428.40 |
| tax_reserve | 223.90 | 218.42 |

gross为本组实际成交路径的价格与分红盈亏；两组路径可能不同。税项是保守预留，不是实际个人缴税。

| 年份 | 原净盈亏 | 重试净盈亏 | 差值 |
|---|---:|---:|---:|
| 2020 | -34,213.48 | -37,772.17 | -3,558.69 |
| 2021 | 4,876.75 | 6,142.30 | +1,265.55 |
| 2022 | -23,175.02 | -22,261.19 | +913.83 |

### 持仓延续（事后分组）

| 规则 | 分组 | 轮数 | 毛盈亏 | 净盈亏 |
|---|---|---:|---:|---:|
| original | closed_at_most_five | 552 | 28,827.99 | 12,122.04 |
| original | closed_over_five | 59 | -63,607.50 | -65,546.41 |
| original | still_open | 5 | 946.00 | 912.62 |
| retry | closed_at_most_five | 550 | 28,914.59 | 12,790.29 |
| retry | closed_over_five | 58 | -65,709.60 | -67,542.97 |
| retry | still_open | 5 | 895.00 | 861.62 |

### 发生重试或退出受阻的流水

| 日期 | 股票 | 事件 | 本次成交 | 剩余 | 原因 |
|---|---|---|---:|---:|---|
| 2020-02-03 | sz.300058 | created |  | 2600 |  |
| 2020-02-03 | sz.300290 | created |  | 2700 |  |
| 2020-02-03 | sz.300525 | created |  | 500 |  |
| 2020-02-03 | sz.300058 | attempt | 0 | 2600 | opening_price_limit_queue_unknown |
| 2020-02-03 | sz.300290 | attempt | 0 | 2700 | opening_price_limit_queue_unknown |
| 2020-02-03 | sz.300525 | attempt | 0 | 500 | opening_price_limit_queue_unknown |
| 2020-02-04 | sz.300058 | attempt | 2600 | 0 |  |
| 2020-02-04 | sz.300058 | completed |  | 0 |  |
| 2020-02-04 | sz.300290 | attempt | 2700 | 0 |  |
| 2020-02-04 | sz.300290 | completed |  | 0 |  |
| 2020-02-04 | sz.300525 | attempt | 0 | 500 | opening_price_limit_queue_unknown |
| 2020-02-05 | sz.300525 | attempt | 500 | 0 |  |
| 2020-02-05 | sz.300525 | completed |  | 0 |  |
| 2020-03-16 | sh.600745 | created |  | 100 |  |
| 2020-03-16 | sh.600745 | attempt | 0 | 100 | halt_or_ambiguous_activity |
| 2020-03-17 | sh.600745 | attempt | 0 | 100 | halt_or_ambiguous_activity |
| 2020-03-18 | sh.600745 | attempt | 0 | 100 | halt_or_ambiguous_activity |
| 2020-03-19 | sh.600745 | attempt | 0 | 100 | halt_or_ambiguous_activity |
| 2020-03-20 | sh.600745 | attempt | 0 | 100 | halt_or_ambiguous_activity |
| 2020-03-23 | sh.600745 | attempt | 0 | 100 | halt_or_ambiguous_activity |
| 2020-03-24 | sh.600745 | attempt | 0 | 100 | halt_or_ambiguous_activity |
| 2020-03-25 | sh.600745 | attempt | 0 | 100 | halt_or_ambiguous_activity |
| 2020-03-26 | sh.600745 | attempt | 0 | 100 | opening_price_limit_queue_unknown |
| 2020-03-27 | sh.600745 | attempt | 100 | 0 |  |
| 2020-03-27 | sh.600745 | completed |  | 0 |  |
| 2020-05-22 | sz.002074 | created |  | 500 |  |
| 2020-05-22 | sz.002074 | attempt | 0 | 500 | halt_or_ambiguous_activity |
| 2020-05-25 | sz.002074 | attempt | 0 | 500 | halt_or_ambiguous_activity |
| 2020-05-26 | sz.002074 | attempt | 0 | 500 | halt_or_ambiguous_activity |
| 2020-05-27 | sz.002074 | attempt | 0 | 500 | halt_or_ambiguous_activity |
| 2020-05-28 | sz.002074 | attempt | 0 | 500 | halt_or_ambiguous_activity |
| 2020-05-29 | sz.002074 | attempt | 0 | 500 | cash_lot_T1_listing_or_prior_volume_limit |
| 2020-06-01 | sz.002074 | attempt | 500 | 0 |  |
| 2020-06-01 | sz.002074 | completed |  | 0 |  |
| 2020-06-05 | sh.600889 | created |  | 2300 |  |
| 2020-06-05 | sh.600889 | attempt | 0 | 2300 | halt_or_ambiguous_activity |
| 2020-06-08 | sh.600889 | attempt | 0 | 2300 | halt_or_ambiguous_activity |
| 2020-06-09 | sh.600889 | attempt | 0 | 2300 | halt_or_ambiguous_activity |
| 2020-06-10 | sh.600889 | attempt | 0 | 2300 | halt_or_ambiguous_activity |
| 2020-06-11 | sh.600889 | attempt | 0 | 2300 | halt_or_ambiguous_activity |
| 2020-06-12 | sh.600889 | attempt | 0 | 2300 | halt_or_ambiguous_activity |
| 2020-06-15 | sh.600889 | attempt | 0 | 2300 | halt_or_ambiguous_activity |
| 2020-06-16 | sh.600889 | attempt | 0 | 2300 | cash_lot_T1_listing_or_prior_volume_limit |
| 2020-06-17 | sh.600889 | attempt | 2300 | 0 |  |
| 2020-06-17 | sh.600889 | completed |  | 0 |  |
| 2020-12-16 | sz.002168 | created |  | 2200 |  |
| 2020-12-16 | sz.002168 | attempt | 0 | 2200 | halt_or_ambiguous_activity |
| 2020-12-17 | sz.002168 | attempt | 0 | 2200 | halt_or_ambiguous_activity |
| 2020-12-18 | sz.002168 | attempt | 0 | 2200 | halt_or_ambiguous_activity |
| 2020-12-21 | sz.002168 | attempt | 0 | 2200 | cash_lot_T1_listing_or_prior_volume_limit |
| 2020-12-22 | sz.002168 | attempt | 2200 | 0 |  |
| 2020-12-22 | sz.002168 | completed |  | 0 |  |
| 2021-04-30 | sh.600393 | created |  | 5300 |  |
| 2021-04-30 | sh.600393 | attempt | 0 | 5300 | halt_or_ambiguous_activity |
| 2021-05-06 | sh.600393 | attempt | 0 | 5300 | opening_price_limit_queue_unknown |
| 2021-05-07 | sh.600393 | attempt | 0 | 5300 | opening_price_limit_queue_unknown |
| 2021-05-10 | sh.600393 | attempt | 0 | 5300 | opening_price_limit_queue_unknown |
| 2021-05-11 | sh.600393 | attempt | 0 | 5300 | opening_price_limit_queue_unknown |
| 2021-05-12 | sh.600393 | attempt | 5300 | 0 |  |
| 2021-05-12 | sh.600393 | completed |  | 0 |  |
| 2022-06-08 | sh.603192 | created |  | 390 |  |
| 2022-06-08 | sh.603192 | attempt | 300 | 90 |  |
| 2022-06-09 | sh.603192 | attempt | 90 | 0 |  |
| 2022-06-09 | sh.603192 | completed |  | 0 |  |
| 2022-06-15 | sh.603536 | created |  | 1400 |  |
| 2022-06-15 | sh.603536 | attempt | 1000 | 400 |  |
| 2022-06-16 | sh.603536 | attempt | 400 | 0 |  |
| 2022-06-16 | sh.603536 | completed |  | 0 |  |

## 2023–2024 探索验证段

首次账户差异：None。
默认模式完整结果与旧文件逐字段一致，不只比较收益。两组的选股日期、入选名称及分数一致：True。
重试统计：{"intents_with_retries": 1, "extra_attempts": 5, "extra_attempts_with_fills": 1, "extra_rejected_attempts": 4, "reselected_cancellations": 0, "rejection_reasons": {"opening_price_limit_queue_unknown": 5}}。
期末未完成清仓意图：0；估值未知：{'original': None, 'retry': None}。

| 指标 | 原规则 | 重试规则 |
|---|---:|---:|
| annual_return | -17.56% | -17.56% |
| annual_volatility | 31.33% | 31.33% |
| sharpe | -0.522 | -0.522 |
| sortino | -0.719 | -0.719 |
| turnover | 144.334 | 144.334 |
| average_exposure | 81.09% | 81.09% |
| win_rate | 43.60% | 43.60% |
| n_fills | 874.000 | 874.000 |
| n_trades | 422.000 | 422.000 |

换手为区间双边成交额/平均净资产，不是年化单边换手。

| 金额（元） | 原规则 | 重试规则 |
|---|---:|---:|
| net_pnl | -30,981.10 | -30,981.10 |
| gross_pnl | -19,377.00 | -19,377.00 |
| fees | 8,125.10 | 8,125.10 |
| slippage | 3,386.00 | 3,386.00 |
| tax_reserve | 93.00 | 93.00 |

gross为本组实际成交路径的价格与分红盈亏；两组路径可能不同。税项是保守预留，不是实际个人缴税。

| 年份 | 原净盈亏 | 重试净盈亏 | 差值 |
|---|---:|---:|---:|
| 2023 | -29,563.83 | -29,563.83 | +0.00 |
| 2024 | -1,417.27 | -1,417.27 | +0.00 |

### 持仓延续（事后分组）

| 规则 | 分组 | 轮数 | 毛盈亏 | 净盈亏 |
|---|---|---:|---:|---:|
| original | closed_at_most_five | 387 | 36,536.00 | 26,115.40 |
| original | closed_over_five | 35 | -50,727.00 | -51,879.84 |
| original | still_open | 5 | -5,186.00 | -5,216.66 |
| retry | closed_at_most_five | 387 | 36,536.00 | 26,115.40 |
| retry | closed_over_five | 35 | -50,727.00 | -51,879.84 |
| retry | still_open | 5 | -5,186.00 | -5,216.66 |

### 发生重试或退出受阻的流水

| 日期 | 股票 | 事件 | 本次成交 | 剩余 | 原因 |
|---|---|---|---:|---:|---|
| 2023-10-13 | sz.002002 | created |  | 7400 |  |
| 2023-10-13 | sz.002002 | attempt | 0 | 7400 | opening_price_limit_queue_unknown |
| 2023-10-16 | sz.002002 | attempt | 0 | 7400 | opening_price_limit_queue_unknown |
| 2023-10-17 | sz.002002 | attempt | 0 | 7400 | opening_price_limit_queue_unknown |
| 2023-10-18 | sz.002002 | attempt | 0 | 7400 | opening_price_limit_queue_unknown |
| 2023-10-19 | sz.002002 | attempt | 0 | 7400 | opening_price_limit_queue_unknown |
| 2023-10-20 | sz.002002 | attempt | 7400 | 0 |  |
| 2023-10-20 | sz.002002 | completed |  | 0 |  |

## 限制

没有搜索参数，也没有因观察结果更换规则。2023–2024与此前研究重叠，不是全新独立样本外验证。
收益改变不代表选股信号改善；重试能更早退出，也可能错过反弹或造成更多费用。持仓时长是事后分组，不能据此删除亏损长持仓。
只运行历史研究引擎的默认关闭开关，不改UI、PaperBroker或实盘调度。原证据、分红税、退市回收、日线撮合和点时数据限制继续适用。没有网络、LLM或真实交易。
原历史归因脚本对旧引擎源码有严格指纹检查，源码演进后会拒绝直接重跑旧版本归因；本次使用新协议、当前源码指纹以及默认模式完整复现证明，不改写旧指纹或旧报告。

资源：6.830秒，峰值RSS 365.4 MiB；单进程、单计算线程，2个区间×2种固定规则，共4次回测。
