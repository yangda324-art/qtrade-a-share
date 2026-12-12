# SMC V2 bounded parameter search v1

## Registration before execution

Use the existing, reviewed 100-stock raw/unadjusted cohort only. No new data,
AI calls, real orders, strategy registration, or changes to the original rules.
All 2020-2024 prices have already been investigated in previous experiments.
The 2024 split is a workflow test, NOT a new independent out-of-sample test.
Do not repeatedly tune on its results. No 2025 stock prices are read.

## Chronological splits

- Train: 2020-01-02 through 2022-12-30, all six configurations.
- Validation: 2023-01-03 through 2023-12-29, training top two plus original baseline.
- Test: 2024-01-02 through 2024-12-31, locked nominee plus original baseline ONLY.
- Remove duplicate configurations within a stage; maximum 6 + 3 + 2 = 11 backtests.
- No random split, shuffling, resampling, or feature/label fitting across dates.
- Each split starts with independent CNY 100,000 cash and zero positions.
- Past bars are warm-up only. Entries require confirmation inside the split.
- Equity, exits and metrics stop at the split end. Open positions are marked,
  not forcibly sold or carried into the next split; report this boundary censoring.
- Thus there are no overlapping forward-return labels to purge across splits.
  This is not equivalent to one continuous account trading from 2020 to 2024.

## Fixed grid and unchanged accounting

- Confirmation deadline: 3 or 5 exchange sessions after sweep.
- Initial stop: sweep low minus 0.25, 0.50 or 0.75 times confirmation ATR14.
- Baseline: 5 sessions and 0.50 ATR.
- V2 fixed sweep-high confirmation, all trend/liquidity/benchmark filters,
  original risk budgets, 8% stop-distance ceiling, price limits, T+1, entry expiry,
  failed-exit retries, fees, slippage, corporate actions, MA60, time20, 2R/3R stay unchanged.
- Changing the initial stop also changes R-based sizing and absolute 2R/3R target
  prices mechanically. It does NOT leave absolute take-profit prices invariant.
- The separate prior 1R profit-protection experiment is NOT enabled.

## Fixed selection and evidence gates

Rank by net total account return descending, then absolute drawdown ascending,
turnover ascending, distance to baseline ascending, then candidate ID ascending.
Unknown/nonfinite ranking metrics, unknown NAV, and zero completed trades are
ineligible. Keep training top two. Validation chooses exactly one among these
two; a baseline outside the shortlist is a control, not another selectable case.
If none is rankable, record no nominee and test only the baseline for diagnosis.

Minimal sample flags: train >=20 completed trades, validation >=5, test >=5.
These are deliberately modest evidence gates, NOT statistical significance.
An underpowered candidate can be a diagnostic nominee, never an approved strategy.
Negative returns remain visible; being least bad does not prove an alpha.
Cash with zero return/zero exposure is a reference, not a selectable tuned strategy.
Even passing every count threshold would not repair prior test contamination.
No result from this run automatically replaces or promotes the original strategy.

Write protocol and input/code fingerprints before execution. Persist the exact
training shortlist, validation result hashes and nominee in a selection lock
before test execution. Test execution must verify those fingerprints and reject
changed parameters/results. Test metrics cannot be inputs to selection functions.
Record all cases, rejections, fills, costs, open positions and standard risk metrics.

## Data, resource and interpretation limits

One worker, one numerical/Arrow thread, <=150,000 stock rows, <=100 stocks,
<=240 CPU seconds per command, <=32 MiB per output file. New artifacts only.
Network is denied by Python audit hook; databases, cache and config are isolated
for tests. No paid APIs. Commands do not overwrite existing run stages.

Use the previously audited events and exactly fingerprinted price files.
Stock rows are filtered through each stage end. Full archived calendar/events/
benchmark JSON is parsed before time slicing; only sliced values enter evaluation.
This is not a physical secrecy boundary for previously studied files.
Keep delisted securities; missing future delisting recoveries stay unknown.
The historical universe is not certified point-in-time, not every event has primary
evidence, and daily-bar fills, dividend taxes and liquidity remain model assumptions.
Do not confuse narrow-grid ranking, low exposure or a few trades with robustness.

## Commands

Run from the project root with numerical thread environment variables set to 1:

```sh
.venv/bin/python -B scripts/run_smc_parameter_search.py --prepare
.venv/bin/python -B scripts/run_smc_parameter_search.py --stage train
.venv/bin/python -B scripts/run_smc_parameter_search.py --stage validation
.venv/bin/python -B scripts/run_smc_parameter_search.py --stage test
```

Each command verifies the frozen protocol. Reproduction may use a new temporary
`--output` directory with the SAME protocol; never edit the lock to retune a run.
