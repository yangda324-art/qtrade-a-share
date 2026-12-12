# V2 continuation study: fixed descriptive protocol

This protocol is defined before computing the new forward outcomes. It is a
post-hoc investigation prompted by the prior trade review, NOT an independent
out-of-sample experiment or a new strategy. No entry, exit, stop, target, sizing,
benchmark filter or other trading rule changes. No collection, LLM or search.

## Population and observation

- Use every archived V2 confirmation in the original 100-stock cohort, including
  rejected/unattempted entries. Do not select on realized profits or survival.
- Keep development (2020-2022) and exploratory validation (2023-2024) separate.
  Do not cross those period ends for labels; never decode 2025 prices.
- Fixed horizons: 5 and 10 exchange sessions starting the session AFTER confirmation.
  Each gross price label is that horizon's closing price / next-session open - 1.
  It is NOT an executable return, portfolio return, or zero-cost backtest. It
  ignores actual exits and does not establish that entry/exit fills were possible.
- The two horizons have independent coverage. A problem on session 7 must not
  invalidate a valid 5-session outcome. Missing observations are NOT zero returns.
- Incomplete horizon, missing bar, halt/ambiguous activity, unknown ST status,
  invalid price, delisting, ex-date or unexplained reference-coordinate change:
  retain the signal with an explicit unknown reason for that horizon. Known ST
  status does not remove a price observation or alter the original entry filter.
- Ex-dates in the observation window are unknown rather than silently comparing
  unadjusted coordinates. No dividend/adjustment convention is changed. This
  complete-window analysis may itself be conditionally selected; disclose counts.
- Compare with the same-window CSI300 open-to-close return only where both are
  valid. Missing benchmark data must not remove a valid stock observation.

## Fixed mutually exclusive 10-session labels

All comparisons are strict, with no fitted tolerance. "Level" means the frozen
sweep-candle high used by V2, not a subsequently recomputed high.

1. `sustained_extension`: both session-5 and session-10 closes exceed the next
   session's opening reference AND the level. This is maintenance at two
   checkpoints, NOT uninterrupted daily growth or a guarantee of later gains.
2. `transient_rebound`: at least one of the first 5 closes exceeds the opening
   reference, but the session-10 close is at/below the opening reference OR level.
3. `no_early_extension`: none of the first 5 closes exceeds the opening reference,
   and session-10 close is at/below that reference.
4. `mixed_or_late_recovery`: remaining complete paths.
5. `unknown`: no valid complete 10-session window; do not infer the class from 5 days.

These are outcome labels using FUTURE prices. They must never become entry-time
features. They distinguish patterns retrospectively; they do not identify which
new signal will continue to rise.

## Descriptive comparisons only

- Report coverage, counts, mean/median gross return, positive fraction and paired
  benchmark excess at both horizons. No portfolio Sharpe or IC claims for these
  overlapping event labels; actual P&L/costs remain in the frozen accounting run.
- Fixed subgroups: original execution status, confirmation year/month, and one
  existing entry-time binary context: confirmation close strictly above the
  frozen V1 five-bar high versus not above. This is a descriptive table, NOT a
  newly applied filter, optimized threshold or causal estimate of confirmation.
- Count securities, confirmation dates and overlapping 10-session calendar
  clusters. Signals on the same market move must not be called independent trials.
- No selecting a best horizon, adjusting labels after outcomes, or changing exits.

## Safety and reproducibility

Freeze this document, source/tests, original protocols, data manifests and archived
signals/accounting hashes before execution. Validate all input hashes and reconcile
every archived entry attempt/fill with a signal. Write only NEW study artifacts.
Single process, one numerical/Arrow thread, at most 100 stocks, 150000 daily rows,
1000 signals, 120 CPU seconds and 16 MiB per output file. Block network operations
at runtime, isolate tests in temporary paths, and verify old files unchanged.

Known limitations carry forward: not a certified point-in-time universe, not every
corporate action primary-verified, unresolved terminal recoveries, small clustered
sample and already-examined validation period. No profitability claim.
