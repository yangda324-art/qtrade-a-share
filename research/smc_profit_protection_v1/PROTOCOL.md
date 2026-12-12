# V2 single-variable profit-protection experiment

## Frozen candidate before outcome computation

Use the original 100-stock, 2020-2024 dataset and ALL 41 archived V2 signals.
Compare the unchanged V2 account against exactly ONE candidate. No scanner changes,
collection, LLM, parameter grid, symbol reselection or 2025 prices. This proposal is
motivated by the prior exit audit; it is exploratory and NOT independently held-out.

Candidate: after a valid close reaches **entry + 1 initial R**, raise the stop to
the entry reference for the NEXT exchange session. Initial R = original actual
fill price minus original stop. Derive this unchanged distance from (target2 -
entry_reference) / 2 after coordinate adjustments, NEVER from an already raised stop.
1R is one simple fixed hypothesis, not an optimized value or an established optimum.

- No intraday high-only activation. No same-bar retrospective protective exit.
- Apply at the end of the day, AFTER existing intraday and MA60/time20 decisions.
  If any exit is already pending, keep it unchanged and do not arm a new guard.
- One upward move per holding cycle, never lower the stop. Original entry sizing,
  initial stop, 2R/3R levels, half-lot policy, max holding time and MA60 stay fixed.
- Exit reasons stay `stop`; link each protective stop to its prior-close activation
  event. An armed but never triggered guard is not counted as an avoided loss.
- Retain T+1, stop-first same-bar conflicts, gap-open references, 5bp/cent rounding,
  price-limit/halt guards, prior-volume cap, fees, partial fills and pending retries.
- Existing corporate-action coordinate adjustment scales the entry, stop and
  targets together. Actual cash/share entitlements still use HistoricalAccount.
- On the last period close, an activation may remain unexecuted. Do not borrow next
  period prices, force-close at the final close or ignore outstanding positions.
- This protects a PRICE LEVEL, not guaranteed net breakeven. Fees, gaps, price-limit
  queues and failed/partial exits can still cause losses.

## Control and isolation

The original engine/source/protocol/results remain untouched. The experimental
engine is a versioned copy with an AST equivalence test: removing only the new
closing guard and its audit metadata must recover the frozen engine exactly.
This small copy avoids invalidating prior fingerprints or activating a live/UI rule.
The guard and experiment are not registered as production strategies.

Run the original engine again for both periods and require complete result equality
with the archived V2 baseline, not merely equal final returns. Run the candidate
on the same full account paths so changes in cash, position sizes, future entry
eligibility and later fees are included. Do not manually edit the four losing exits.

Periods, each with independent 100000 opening cash:
- development: 2020-01-02 through 2022-12-30
- exploratory_validation: 2023-01-03 through 2024-12-31

Exactly four real-data backtests (two periods x two rules), sequential. Synthetic
tests are separate. Repeatability verification may replay the same locked experiment
in a temporary directory; that is not another hypothesis or parameter search.

## Evidence and interpretation

Report total/annual return, drawdown, Sharpe, Sortino, volatility, turnover, exposure,
win rate, fills/round trips, fees, slippage, pending exits and ending holdings.
Compare per-entry matched cycles across ALL entries, including worsened winners,
new/missing entries, changed quantities, gross cost-addback and holding duration.
Mark unmatched/open cycles explicitly; do not compare only favorable examples.
Show activation events and subsequent stop attempts with timing, fills and failures.
Report a cash/share/fee/NAV reconciliation for each variant. If corporate-action
events or unknown valuation exceed the existing attribution tool, retain those
outcomes and stop certification rather than dropping them or reporting zero return.

Do not tune the 1R threshold or the target protection price after seeing results.
Improvement in these repeatedly examined periods is not proof of a tradeable edge.
All PIT-universe, event evidence, dividend-tax, delisting recovery and daily-bar
execution limitations from the baseline remain. Four previous losing cases are
not an independent test set, and a reduced loss is not a profitable strategy.

## Resource and safety budget

One worker, one numerical/Arrow thread, 100 stocks, 150000 rows, 180 CPU seconds,
32 MiB/output file. Freeze protocol/code/input/baseline hashes before price replay.
Block networking, isolate tests in temporary paths, write only new artifacts and
verify old files unchanged. No local trading database writes, no real/paper orders,
no production config or UI changes, no new dependencies.
