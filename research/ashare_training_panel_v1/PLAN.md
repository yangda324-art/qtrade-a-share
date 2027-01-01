# Phase 1: historical Shanghai/Shenzhen panel (no fitting)

Freeze before building. Historical dates are exchange sessions, Asia/Shanghai.
Use local unadjusted ordinary A-share records in 2021-01-04..2024-12-31 only.
The only approved extension is public cash/bonus/capitalization terms for ex-dates
2021-01-04..2022-01-05. No future returns, predictions, model fitting or orders.

* Use 2021 only as lookback. Anchor at the first exchange session of 2022, step
  five sessions across years. Require t+21 within 2024. This is sampling, not
  a change to the 20-session rebalance cadence.
* Build X at close t using the prior market study's 18 baseline columns, not
  its fitted weights or historical rankings. Prior-close anchor plus 240
  consecutive active bars, no current ST, tradable history and valid disclosed
  shares. Require notice strictly before t and effectiveness by t. Link prices
  and share units only through t. Exclude unresolved resets (>0.011 CNY versus
  the theoretical ex-reference) in the trailing window, not the entire issuer.
  Standardize across that day's candidates before observing any outcomes.
* Label one share from open t+1 through open t+21 (20 open-to-open intervals).
  Include gross cash rights and share multipliers after entry through exit,
  no cash reinvestment, not a fill or a net portfolio return. Preserve all
  feature rows, even if later suspended or delisted. Missing endpoint trades,
  delisting without a real endpoint, missing bars or ambiguous rights produce
  a null target with a reason. The 80% delisting mark is a retrospective
  accounting scenario, not an observed open or supervised label. Report halts
  and opening constraints separately. Never use label metadata to construct X.
* Development: label exit strictly before the first 2024 session. Hold back
  crossing windows; refit only after validation may include them. Validation:
  signal in 2024 and exit by year end. Also publish expanding, purged 2023
  quarterly folds within development. Never split a signal date across roles.
* Four staggered cohorts (ordinal modulo four) have no overlapping return
  intervals within each cohort. Report inverse concurrent-window uniqueness
  by date separately within each split and for refit. Future evaluation should
  use time blocks, not independent row inference. Do not rank or tune factors.
* Keep local inputs immutable. One process, one numerical thread, one signal
  date at a time. Do not replace existing archives or published results.
