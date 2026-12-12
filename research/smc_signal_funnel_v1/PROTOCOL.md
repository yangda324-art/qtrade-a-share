# Frozen V2 signal scarcity diagnosis

Use only the existing 100-stock, 2020-2024 reviewed cohort and locked `d5_b50`
baseline from the chronological parameter-search run. No new parameters,
data collection, LLM calls, order generation, backtests or strategy changes.
Preserve original source, rules, database/cache, config, UI and prior reports.

## Measurements

1. Count stock sessions, present rows, explained post-delisting absence and
   unexplained missing rows. Absence after delisting is not a collectible gap.
2. Partition every stock session into one actual scanner path: reset reason,
   pending-sweep evaluation, trend filtered, eligible-but-no-sweep, or new sweep.
3. For non-pending valid bars report original ordered first trend failure AND
   all simultaneous failures; the latter overlaps and cannot be summed as losses.
   Also count available/unknown daily trend, weekly trend and liquidity components.
4. Attribute weekly warm-up days to the most recent reset (initial dataset start,
   ex-rights, halt, ST, missing/invalid bars or coordinate change). This explains
   the current state machine, not an estimate of trades gained by removing a rule.
5. On days that actually reach sweep evaluation, count each fixed predicate and
   ordered first failure. Track sweeps through invalidation, expiration, reset,
   filtered confirmation, accepted signal and pending at period boundaries.
6. Match signals and original buy attempts exactly. Keep buy rejections separate
   from sell failures/retries and distinguish entry fills from completed trades.
   For the original composite quantity rejection, reproduce risk/capital/cash/
   prior-volume caps and legal-lot/fee rounding from past/opening state only.

Trace a research-only copy; AST tests remove only observer calls to prove the
original scanner logic is identical. All 100 full scans must exactly match V2;
each split's signals must match its archived baseline intents. Counts must
reconcile daily partitions, sweep balances, legacy counters, and signal/attempts.
Reuse the existing fill-only account attribution to reconcile daily accounts.
Do not silently ignore action journals or unknown valuation if encountered.

## Interpretation and budget

No causal/profitability claim from overlapping filters or removed-rule estimates.
No unseen sample claim: all periods were examined earlier. The audited cohort is
not a certified point-in-time universe; more stocks are not automatically better.
The most-recent-reset label does not claim an earlier reset had no effect.

One process, one numerical/Arrow thread, <=100 stocks, <=150,000 rows,
<=180 CPU seconds, <=32 MiB per file. Stream one stock's counters, not daily traces.
Python socket audit blocks networking. Tests use temporary data/config paths.
New protocol/output paths only, with protected-file fingerprints before/after.

```sh
.venv/bin/python -B scripts/study_smc_signal_funnel.py --prepare
.venv/bin/python -B scripts/study_smc_signal_funnel.py
```

Reproduction uses a new `--output` directory and the same protocol. Stage logs
must be staged outside protected project files until execution completes.
