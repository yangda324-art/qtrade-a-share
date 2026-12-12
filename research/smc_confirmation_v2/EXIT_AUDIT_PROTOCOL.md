# Frozen four-cycle exit audit

This is a read-only correctness audit, not an exit experiment or parameter search.
The targets were named in the preceding continuation report, not selected anew:

- sh.600376 entered 2024-11-29
- sh.600744 entered 2024-11-29
- sz.000547 entered 2024-11-29
- sz.000932 entered 2024-12-02

Reconcile the entire archived validation account with the existing trade-review
code, then independently calculate each target's daily MA60 and holding state.
Do not call Holding.trigger or run_smc_accounting on real data. Reuse frozen
market fill guards/lot/fee routines: auditing their exchange realism is NOT the
purpose of this audit. Synthetic tests can call the unchanged accounting engine.

Check next-session entry, actual fill price, stop and targets derived from actual
entry (R = entry - fixed stop), inclusive intraday touches with stop priority,
legal half quantity, opening retries before intraday decisions, shared daily
prior-volume capacity, T+1, pending full-exit persistence, fees and position marks.
Recompute MA60 including today's close, with the original invalid/missing/halt/
ex-date/coordinate-change resets. Close exits execute only next exchange session.
Check all decisions and attempts, including their ABSENCE before the first exit.
Stop at a discrepancy instead of inventing an alternative account trajectory.

Scope is plain main-board shares with no corporate-action entitlements or
coordinate changes while held, known account valuations and adequate cash for
sale fees. Unsupported scenarios fail closed; never silently ignore actions.
Intraday extrema on a sale day are not assumed to occur before the sale. Peak
price/mark diagnostics use only complete held days before the first sale.
They are not guaranteed executable prices or recoverable profits.

Record every held session in JSON and a readable daily table: OHLC, MA window,
MA60, stop/target touches, prior capacity, T+1 availability, pending exit,
expected and archived decisions/attempts, closing inventory and gross marks.
Separate actual failures/retries from synthetic coverage. Do not manufacture
retry evidence when the four real cycles have none.

Freeze source, tests, protocols and old result fingerprints. Use only the original
100-stock/118103-row 2020-2024 archive, one process/one numeric and Arrow thread,
120 CPU seconds, 16 MiB/file. Block networking; use temporary test databases and
new output directories; verify existing files unchanged. No LLM, collection,
2025 prices, live/paper orders or changes to trading rules/config/UI.

Four outcome-selected, highly correlated cases cannot establish profitability or
the best exit rule. All prior PIT, corporate-action evidence, delisting and
daily-bar fill-model limitations remain. Findings apply only to audited paths.
