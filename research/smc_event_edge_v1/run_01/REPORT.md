# 扫低收回是否有可保留的上涨优势？

本报告是固定口径的观察性事件研究，不是新交易策略、T+0回测或独立样本外验证。
核心形态以形态日为D；确认信号以最终确认日为D。不同时间原点不能直接混为同一笔交易。
主指标预先固定为D+1开盘至D+2开盘。价格标签不是成交承诺，匹配对照均在D收盘选定。

## 核心形态（尚未应用趋势/确认过滤，不是买入指令）

2978个事件，98只股票，620个事件日。

| 观察区间 | 有效价格数 | 平均涨跌 | 正收益比例 | 匹配数 | 匹配事件均值 | 对照均值 | 收益差 | 差值95%区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| D收盘→D+1开盘 | 2963 | -0.040% | 37.023% | 2864 | -0.032% | 0.007% | -0.039% | -0.085% ~ 0.001% |
| D收盘→D+1收盘 | 2963 | -0.099% | 45.697% | 2864 | -0.072% | -0.109% | 0.038% | -0.055% ~ 0.134% |
| D收盘→D+2开盘 | 2936 | -0.098% | 45.504% | 2821 | -0.082% | -0.161% | 0.079% | -0.021% ~ 0.181% |
| D收盘→D+5收盘 | 2859 | 0.360% | 48.059% | 2686 | 0.379% | 0.272% | 0.107% | -0.143% ~ 0.340% |
| D+1开盘→当天收盘（不可卖浮盈） | 2963 | -0.059% | 46.068% | 2864 | -0.039% | -0.116% | 0.077% | -0.028% ~ 0.170% |
| D+1开盘→D+2开盘（主指标） | 2936 | -0.058% | 45.913% | 2821 | -0.050% | -0.170% | 0.120% | 0.022% ~ 0.215% |
| D+1开盘→D+2收盘 | 2936 | 0.145% | 47.377% | 2821 | 0.135% | 0.025% | 0.110% | -0.057% ~ 0.274% |
| D+1开盘→D+5收盘 | 2859 | 0.399% | 48.618% | 2686 | 0.405% | 0.258% | 0.147% | -0.115% ~ 0.389% |

### 逐年主指标

| 年 | 事件数 | 有效价格数 | 平均涨跌 | 匹配数 | 匹配收益差 |
|---|---:|---:|---:|---:|---:|
| 2020 | 472 | 472 | -0.535% | 461 | 0.073% |
| 2021 | 459 | 457 | 0.156% | 437 | 0.158% |
| 2022 | 678 | 666 | -0.034% | 628 | 0.053% |
| 2023 | 737 | 718 | -0.211% | 694 | 0.156% |
| 2024 | 632 | 623 | 0.297% | 601 | 0.158% |

同一批可比较事件：2936。其中买入日收盘浮盈1346次，至最早可卖日开盘仍为正1230次，变为非正116次。
同样本买入日收盘均值-0.065%，最早可卖日开盘均值-0.058%。
这只是持有期间价格变化，不能解释为T+1制度的因果损失。

### 未知/无法匹配原因

- D收盘→D+1开盘：价格未知 `{"corporate_action_coordinate": 5, "period_boundary": 10}`；未匹配 `{"insufficient_same_day_board_controls": 82, "control_unknown:corporate_action_coordinate": 12, "control_unknown:halt_or_ambiguous_activity": 5, "event_unknown:corporate_action_coordinate": 5, "event_unknown:period_boundary": 10}`。
- D收盘→D+1收盘：价格未知 `{"corporate_action_coordinate": 5, "period_boundary": 10}`；未匹配 `{"insufficient_same_day_board_controls": 82, "control_unknown:corporate_action_coordinate": 12, "control_unknown:halt_or_ambiguous_activity": 5, "event_unknown:corporate_action_coordinate": 5, "event_unknown:period_boundary": 10}`。
- D收盘→D+2开盘：价格未知 `{"corporate_action_coordinate": 11, "period_boundary": 30, "halt_or_ambiguous_activity": 1}`；未匹配 `{"insufficient_same_day_board_controls": 81, "control_unknown:halt_or_ambiguous_activity": 8, "control_unknown:corporate_action_coordinate": 26, "event_unknown:corporate_action_coordinate": 11, "event_unknown:period_boundary": 30, "event_unknown:halt_or_ambiguous_activity": 1}`。
- D收盘→D+5收盘：价格未知 `{"halt_or_ambiguous_activity": 8, "corporate_action_coordinate": 35, "period_boundary": 76}`；未匹配 `{"insufficient_same_day_board_controls": 80, "control_unknown:halt_or_ambiguous_activity": 9, "control_unknown:corporate_action_coordinate": 80, "event_unknown:halt_or_ambiguous_activity": 8, "event_unknown:corporate_action_coordinate": 35, "control_unknown:corporate_action_coordinate,halt_or_ambiguous_activity": 4, "event_unknown:period_boundary": 76}`。
- D+1开盘→当天收盘（不可卖浮盈）：价格未知 `{"corporate_action_coordinate": 5, "period_boundary": 10}`；未匹配 `{"insufficient_same_day_board_controls": 82, "control_unknown:corporate_action_coordinate": 12, "control_unknown:halt_or_ambiguous_activity": 5, "event_unknown:corporate_action_coordinate": 5, "event_unknown:period_boundary": 10}`。
- D+1开盘→D+2开盘（主指标）：价格未知 `{"corporate_action_coordinate": 11, "period_boundary": 30, "halt_or_ambiguous_activity": 1}`；未匹配 `{"insufficient_same_day_board_controls": 81, "control_unknown:halt_or_ambiguous_activity": 8, "control_unknown:corporate_action_coordinate": 26, "event_unknown:corporate_action_coordinate": 11, "event_unknown:period_boundary": 30, "event_unknown:halt_or_ambiguous_activity": 1}`。
- D+1开盘→D+2收盘：价格未知 `{"corporate_action_coordinate": 11, "period_boundary": 30, "halt_or_ambiguous_activity": 1}`；未匹配 `{"insufficient_same_day_board_controls": 81, "control_unknown:halt_or_ambiguous_activity": 8, "control_unknown:corporate_action_coordinate": 26, "event_unknown:corporate_action_coordinate": 11, "event_unknown:period_boundary": 30, "event_unknown:halt_or_ambiguous_activity": 1}`。
- D+1开盘→D+5收盘：价格未知 `{"halt_or_ambiguous_activity": 8, "corporate_action_coordinate": 35, "period_boundary": 76}`；未匹配 `{"insufficient_same_day_board_controls": 80, "control_unknown:halt_or_ambiguous_activity": 9, "control_unknown:corporate_action_coordinate": 80, "event_unknown:halt_or_ambiguous_activity": 8, "event_unknown:corporate_action_coordinate": 35, "control_unknown:corporate_action_coordinate,halt_or_ambiguous_activity": 4, "event_unknown:period_boundary": 76}`。
## 原V2实际形成的形态

132个事件，63只股票，96个事件日。

| 观察区间 | 有效价格数 | 平均涨跌 | 正收益比例 | 匹配数 | 匹配事件均值 | 对照均值 | 收益差 | 差值95%区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| D收盘→D+1开盘 | 131 | -0.145% | 40.458% | 116 | -0.218% | -0.126% | -0.092% | -0.363% ~ 0.181% |
| D收盘→D+1收盘 | 131 | 0.039% | 50.382% | 116 | -0.175% | -0.282% | 0.107% | -0.644% ~ 0.772% |
| D收盘→D+2开盘 | 129 | -0.080% | 49.612% | 114 | -0.271% | -0.273% | 0.002% | -0.824% ~ 0.847% |
| D收盘→D+5收盘 | 124 | -0.001% | 41.129% | 108 | -1.105% | -1.630% | 0.525% | -0.849% ~ 2.112% |
| D+1开盘→当天收盘（不可卖浮盈） | 131 | 0.176% | 45.802% | 116 | 0.040% | -0.152% | 0.192% | -0.436% ~ 0.757% |
| D+1开盘→D+2开盘（主指标） | 129 | 0.058% | 48.837% | 114 | -0.057% | -0.144% | 0.088% | -0.574% ~ 0.757% |
| D+1开盘→D+2收盘 | 129 | 0.189% | 48.837% | 114 | -0.012% | -0.448% | 0.436% | -0.394% ~ 1.277% |
| D+1开盘→D+5收盘 | 124 | 0.117% | 40.323% | 108 | -0.908% | -1.519% | 0.611% | -0.699% ~ 2.060% |

### 逐年主指标

| 年 | 事件数 | 有效价格数 | 平均涨跌 | 匹配数 | 匹配收益差 |
|---|---:|---:|---:|---:|---:|
| 2020 | 11 | 11 | -0.323% | 10 | -1.244% |
| 2021 | 20 | 20 | 2.147% | 17 | 1.671% |
| 2022 | 20 | 19 | -1.172% | 16 | -1.129% |
| 2023 | 42 | 41 | -0.182% | 34 | -0.216% |
| 2024 | 39 | 38 | -0.056% | 37 | 0.525% |

同一批可比较事件：129。其中买入日收盘浮盈59次，至最早可卖日开盘仍为正57次，变为非正2次。
同样本买入日收盘均值0.202%，最早可卖日开盘均值0.058%。
这只是持有期间价格变化，不能解释为T+1制度的因果损失。

### 未知/无法匹配原因

- D收盘→D+1开盘：价格未知 `{"period_boundary": 1}`；未匹配 `{"insufficient_same_day_board_controls": 15, "event_unknown:period_boundary": 1}`。
- D收盘→D+1收盘：价格未知 `{"period_boundary": 1}`；未匹配 `{"insufficient_same_day_board_controls": 15, "event_unknown:period_boundary": 1}`。
- D收盘→D+2开盘：价格未知 `{"period_boundary": 3}`；未匹配 `{"insufficient_same_day_board_controls": 15, "event_unknown:period_boundary": 3}`。
- D收盘→D+5收盘：价格未知 `{"corporate_action_coordinate": 3, "period_boundary": 4, "halt_or_ambiguous_activity": 1}`；未匹配 `{"insufficient_same_day_board_controls": 15, "control_unknown:corporate_action_coordinate": 1, "event_unknown:corporate_action_coordinate": 3, "event_unknown:period_boundary": 4, "event_unknown:halt_or_ambiguous_activity": 1}`。
- D+1开盘→当天收盘（不可卖浮盈）：价格未知 `{"period_boundary": 1}`；未匹配 `{"insufficient_same_day_board_controls": 15, "event_unknown:period_boundary": 1}`。
- D+1开盘→D+2开盘（主指标）：价格未知 `{"period_boundary": 3}`；未匹配 `{"insufficient_same_day_board_controls": 15, "event_unknown:period_boundary": 3}`。
- D+1开盘→D+2收盘：价格未知 `{"period_boundary": 3}`；未匹配 `{"insufficient_same_day_board_controls": 15, "event_unknown:period_boundary": 3}`。
- D+1开盘→D+5收盘：价格未知 `{"corporate_action_coordinate": 3, "period_boundary": 4, "halt_or_ambiguous_activity": 1}`；未匹配 `{"insufficient_same_day_board_controls": 15, "control_unknown:corporate_action_coordinate": 1, "event_unknown:corporate_action_coordinate": 3, "event_unknown:period_boundary": 4, "event_unknown:halt_or_ambiguous_activity": 1}`。
## 原V2最终确认信号

41个事件，34只股票，32个事件日。

| 观察区间 | 有效价格数 | 平均涨跌 | 正收益比例 | 匹配数 | 匹配事件均值 | 对照均值 | 收益差 | 差值95%区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| D收盘→D+1开盘 | 41 | 0.054% | 41.463% | 41 | 0.054% | -0.184% | 0.238% | -0.116% ~ 0.484% |
| D收盘→D+1收盘 | 41 | 0.108% | 48.780% | 41 | 0.108% | 0.003% | 0.105% | -0.926% ~ 1.320% |
| D收盘→D+2开盘 | 40 | -0.065% | 40.000% | 40 | -0.065% | -0.092% | 0.027% | -0.973% ~ 1.205% |
| D收盘→D+5收盘 | 39 | -0.948% | 43.590% | 39 | -0.948% | -0.173% | -0.774% | -2.508% ~ 1.947% |
| D+1开盘→当天收盘（不可卖浮盈） | 41 | 0.055% | 43.902% | 41 | 0.055% | 0.187% | -0.133% | -1.140% ~ 1.134% |
| D+1开盘→D+2开盘（主指标） | 40 | -0.114% | 37.500% | 40 | -0.114% | 0.077% | -0.190% | -1.154% ~ 0.979% |
| D+1开盘→D+2收盘 | 40 | 0.241% | 42.500% | 40 | 0.241% | -0.022% | 0.263% | -1.299% ~ 2.299% |
| D+1开盘→D+5收盘 | 39 | -0.956% | 41.026% | 39 | -0.956% | 0.002% | -0.958% | -2.753% ~ 1.894% |

### 逐年主指标

| 年 | 事件数 | 有效价格数 | 平均涨跌 | 匹配数 | 匹配收益差 |
|---|---:|---:|---:|---:|---:|
| 2020 | 4 | 4 | 0.977% | 4 | 0.996% |
| 2021 | 8 | 8 | 0.522% | 8 | -0.234% |
| 2022 | 2 | 2 | -2.114% | 2 | -2.121% |
| 2023 | 6 | 5 | -2.263% | 5 | -1.695% |
| 2024 | 21 | 21 | 0.139% | 21 | 0.142% |

同一批可比较事件：40。其中买入日收盘浮盈17次，至最早可卖日开盘仍为正13次，变为非正4次。
同样本买入日收盘均值-0.026%，最早可卖日开盘均值-0.114%。
这只是持有期间价格变化，不能解释为T+1制度的因果损失。

### 未知/无法匹配原因

- D收盘→D+1开盘：价格未知 `{}`；未匹配 `{}`。
- D收盘→D+1收盘：价格未知 `{}`；未匹配 `{}`。
- D收盘→D+2开盘：价格未知 `{"halt_or_ambiguous_activity": 1}`；未匹配 `{"event_unknown:halt_or_ambiguous_activity": 1}`。
- D收盘→D+5收盘：价格未知 `{"period_boundary": 1, "halt_or_ambiguous_activity": 1}`；未匹配 `{"event_unknown:period_boundary": 1, "event_unknown:halt_or_ambiguous_activity": 1}`。
- D+1开盘→当天收盘（不可卖浮盈）：价格未知 `{}`；未匹配 `{}`。
- D+1开盘→D+2开盘（主指标）：价格未知 `{"halt_or_ambiguous_activity": 1}`；未匹配 `{"event_unknown:halt_or_ambiguous_activity": 1}`。
- D+1开盘→D+2收盘：价格未知 `{"halt_or_ambiguous_activity": 1}`；未匹配 `{"event_unknown:halt_or_ambiguous_activity": 1}`。
- D+1开盘→D+5收盘：价格未知 `{"period_boundary": 1, "halt_or_ambiguous_activity": 1}`；未匹配 `{"event_unknown:period_boundary": 1, "event_unknown:halt_or_ambiguous_activity": 1}`。

## 原账户已买入样本：最早可卖机会

原归档买入20次；可计算影子全量退出19次。未知：`{'halt_or_ambiguous_activity': 1}`。
按原成交价/数量/买入费、最早可卖日开盘卖出报价及卖出费，等权平均净标记收益-0.595%；净正收益比例36.842%。
这没有改写原退出：原止损、MA退出、部分止盈、重试和最终收益全部保留。
不能把这一影子报价与原策略收益比较后自动采用；也不是组合净值或真实成交。

## 解释边界

- 100股并非全市场或已认证PIT股票池；年份已反复研究，不能包装为新的样本外发现。
- 对照控制同日、板块类型、此前收益/ATR/成交额，不具备历史行业、市值、财报或情绪中性。
- 除权、停牌、退市与缺价窗口逐项记未知，不以零替代；结果是可观察连续窗口的条件性估计。
- 原策略形态/确认是在不同过滤条件下的子群，不能把子群差异当成某个过滤条件的因果贡献。
- 日线无法还原盘中价格先后与真实排队；当天收盘浮盈不是可实现的T+0收益。
- 区间为20交易日历分块500次的探索性估计；跨块重叠、同股票重复和多指标查看仍有限制。
- 不报告组合Sharpe/回撤等：本研究没有新的资金组合，不应把重叠事件收益连乘成净值。

## 验证

```json
{
  "symbols": 100,
  "rows": 118103,
  "sessions": 1212,
  "original_scans_match": true,
  "archived_intents_match": true,
  "all_original_sweeps_in_core": true,
  "eligible_core_stock_days": 104110,
  "label_windows_cached": 9108,
  "tests": {
    "passed": 95,
    "failed": 0,
    "skipped": 0
  },
  "protection": {
    "checked": 2560,
    "changed": []
  },
  "network_calls": 0,
  "llm_calls": 0,
  "account_backtests": 0,
  "parameter_search": false,
  "measurement": {
    "seconds": 9.628,
    "workers": 1,
    "numeric_threads": 1,
    "peak_rss_mib": 404.922
  }
}
```
