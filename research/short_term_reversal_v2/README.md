# Short-Term Reversal V2: Historical Cohort Data

This is a separate, data-only expansion of the small V1 study. It does not change
V1 inputs/results, the paper broker, the UI, or live market-data adapters. No LLM
calls, parameter search, performance estimates, or real orders are involved.

## Frozen Design

- Protocol: [protocol.json](protocol.json); locked copies reside in the bundle.
- Historical universe date: 2019-12-31, preceding the 2020-2024 observation window.
- Development: 2020-2022; exploratory validation: 2023-2024. The latter overlaps
  V1 development and is **not a newly independent out-of-sample test**. V1's 2025
  reserved period remains untouched.
- Universe: BaoStock's retrospectively queried historical security list. Keep
  SH 60/68 and SZ 00/30 stock-code prefixes; do not screen by present-day company
  names, ST status, suspension, liquidity, returns, or subsequent data availability.
- Sample: proportional largest-remainder quotas for four code-prefix strata,
  followed by ascending SHA-256 of `seed:code` within each stratum. Ties use code.
  Seed and algorithm were recorded before membership or price queries.
- 3,761 candidates produced 100 stocks: SH Main Board 40, SZ Main Board/former
  SME Board 37, ChiNext 21, STAR 2. This is not an industry-stratified sample.
- The fixed cohort deliberately excludes IPOs after the universe date. Failed
  queries, missing history, and later delistings must never trigger replacement.

The successful frozen sample and input fingerprints are in
[cohort.json](bundle_2026-11-05_retry1/cohort.json). The first universe query hit
its 35-second deadline; its request remains in `bundle_2026-11-05/`. The second
attempt used a fresh process and the same protocol. No prices were requested
before the successful sample lock.

## Data And Calendar

The optional [BaoStock 0.9.4 official SDK](https://pypi.org/project/baostock/0.9.4/)
is loaded from a SHA-256-pinned wheel supplied explicitly. It is not installed
in the project virtual environment and is not registered as a trading feed.
The archive contains the SDK's fields and rows, **not original TCP bytes or
exchange-certified records**. Prices are daily, unadjusted (`adjustflag=3`).

Retained fields: date, code, OHLC, preclose, volume, amount, adjustment flag,
historical trading status and ST flag. Status is vendor-reported; it is not
proof of intraday executability. There is no forward fill or price adjustment.

The [research calendar](exchange_calendar.json) cites exchange notices and
contains 1,212 sessions: 243/243/242/242/242 for 2020 through 2024. It includes
the exceptional [2020 Spring Festival closure extension](https://www.sse.com.cn/disclosure/announcement/general/c/c_20200127_4991582.shtml),
including January 31. Calendar citations for each year are retained in JSON.

## Resource And Failure Limits

- One worker; up to 100 stocks, 1,500 rows per stock and 150,000 rows total.
- At most 2 MiB per serialized response, bounded decompression and SHA-256 checks.
- Fresh subprocess and TCP connection for every query; 35-second hard timeout.
- At most two attempts per stock with a short pause; preserve failed attempts.
- Stop requesting after three consecutively failed stocks or the 20-minute
  batch deadline; list all unattempted stocks, do not silently shrink the sample.
- Process/validate one stock at a time. No full-market tick/minute collection,
  parallel pandas workers, deep-learning model, or extra installed dependency.
- Existing files/directories are never overwritten. An interrupted batch's
  per-attempt files remain evidence, not a complete downloadable dataset.

## Commands

Run from the project root. Audit is entirely offline:

```bash
.venv/bin/python scripts/collect_research_cohort.py audit \
  --bundle research/short_term_reversal_v2/bundle_2026-11-05_retry1
.venv/bin/python scripts/review_cohort_coverage.py \
  --bundle research/short_term_reversal_v2/bundle_2026-11-05_retry1
```

The strict audit exits nonzero when any stock is not accepted. Its
`query_failures` includes schema/value-validation failures, not just connection
failures; its missing-session count includes entire quarantined stock windows.
The separate coverage review reports actual archived dates and blank fields,
without accepting those records or replacing the strict audit. Retry responses
are not counted as additional observations. Neither command changes evidence.

For a separately authorized new collection, supply the official wheel path and
a **new** bundle directory (not an existing study):

```bash
.venv/bin/python scripts/collect_research_cohort.py freeze \
  --bundle research/short_term_reversal_v2/NEW_BUNDLE \
  --sdk-wheel /absolute/path/baostock-0.9.4-py3-none-any.whl --allow-network
.venv/bin/python scripts/collect_research_cohort.py fetch \
  --bundle research/short_term_reversal_v2/NEW_BUNDLE \
  --sdk-wheel /absolute/path/baostock-0.9.4-py3-none-any.whl --allow-network
```

The accepted wheel SHA-256 and official download URL are recorded in the cohort
lock and adapter. Do not substitute an unverified download. Reproduction also
checks collector/code hashes; do not edit a historical lock to bypass this check.

## Actual Collection

Completed on 2026-11-06 UTC (2026-11-05 in Vancouver). See the immutable
[collection manifest](bundle_2026-11-05_retry1/manifest.json),
[strict audit](bundle_2026-11-05_retry1/audit.json), and
[descriptive coverage review](coverage_review.json).

| Measure | Observed |
| --- | ---: |
| Selected stocks / stocks with archived responses | 100 / 100 |
| Daily records, counting one response per stock | 118,103 |
| Stocks covering all 1,212 expected dates | 93 |
| Stocks passing the current strict audit | 84 |
| Rows in strictly accepted stock histories | 101,808 |
| Stocks quarantined by strict validation | 16 |
| Stock-days with blank volume/amount fields | 234 |
| Stocks with history ending before 2024-12-31 | 7 |
| Missing stock-days in the actual archived date coverage | 3,097 |
| Vendor-reported suspended stock-days | 592 |
| Vendor-reported ST stock-days | 4,365 |

All 234 blank-field rows are vendor-marked as suspended. Blank volume and amount
remain **unknown**, not zero. The strict parser intentionally quarantines the
entire affected stock history; this is not evidence that every row is unusable
or that the provider failed to return data. Do not build a new 84-stock cohort
by dropping these 16 names. A tested nullable historical schema is needed next.

The seven incomplete histories require investigation, not automatic forward
fill or a zero-price/cash assumption:

| Code | Last returned date | Returned rows | Missing stock-days |
| --- | --- | ---: | ---: |
| sh.600393 | 2023-07-18 | 858 | 354 |
| sz.000150 | 2023-06-09 | 833 | 379 |
| sz.000760 | 2021-07-23 | 378 | 834 |
| sz.002002 | 2024-03-18 | 1,019 | 193 |
| sz.002417 | 2023-07-10 | 852 | 360 |
| sz.002473 | 2022-06-22 | 597 | 615 |
| sz.300273 | 2023-07-06 | 850 | 362 |

These are observed endpoints, **not verified delisting dates**. Exchange/issuer
notices and terminal economic treatment remain to be checked. Separately,
[raw_value_review.json](raw_value_review.json) records a complete scan of all
118,103 retained rows: no invalid nonempty numeric/OHLC/status values found.
It does not override quarantine, certify economic correctness, or establish
total returns. No IC or return results have been computed for this cohort.

The price batch took 1,119.079 seconds (18.65 minutes), including 120 requests
for 100 stocks. Twenty stocks needed a second attempt; every attempt is retained.
Universe queries and offline QA are outside that duration. Measured peak RSS
was 96.484 MiB for the coordinator and 100.094 MiB for a query child; these are
per-process peaks, not a measured simultaneous total. There was only one query
worker at a time. Compressed responses occupy about 3.31 MiB; the whole V2
research folder is about 3.8 MiB, not a heavy local dataset.

## Verification And Files

- Added `src/qtrade/data/research_baostock.py` and `research_cohort.py` for
  isolated queries, deterministic selection and strict data checks.
- Added `scripts/collect_research_cohort.py` and `review_cohort_coverage.py` for
  explicit collection and offline inventories. Neither is a live-trading feed.
- Added `tests/test_research_cohort.py` (28 passing focused tests), this protocol,
  calendar, documentation, independent evidence bundles and QA reports.
- Final full suite: **496 passed in 29.30 seconds**, with config/data/cache/log/DB
  paths isolated in the environment before pytest starts importing modules.
- Ruff check, compile check and whitespace check passed. Offline re-audit
  reproduced the strict counts and hashes; its exit status is **1**, intentionally
  indicating the 16 quarantined histories, not an all-clear result.
- Format/type checks were not run (project non-gating); no manual UI acceptance,
  strategy performance run, LLM call or broker operation was performed.
- [Protection check](protection_check.json): of 306 pre-existing data/log/config/
  V1 files, 305 remained byte-identical, with no additions or deletions there.
  Earlier full pytest runs exposed an existing pre-fixture logging-isolation
  issue and appended test events to `logs/qtrade.log`. The log was not deleted,
  truncated or reverted. Subsequent full runs used process-start isolation;
  database, market cache, config and V1 study hashes did not change.
- No UI/runtime/strategy changes, installed dependency additions, commits or
  GitHub uploads in this step. The prior test suite's log-isolation issue still
  exists for bare `pytest`; this task worked around it without unrelated edits.

## Remaining Gates

**Successful structural checks are not a strategy-validity or execution stamp.**

1. Add explicit nullable volume/amount handling for historical suspended rows,
   retaining unknowns and preventing these rows from generating simulated fills.
   Preserve this collection and its original strict report; create a versioned
   normalization result, not a retroactively edited success report.
2. Audit historical membership revisions and coverage of delisted securities.
   A historical-date query is not certified point-in-time membership; residual
   survivorship bias remains possible. Names returned today may be retrospective.
3. Investigate missing/truncated histories and preserve terminal losses/proceeds
   correctly. Never drop incomplete symbols or assume missing prices imply cash.
4. Verify corporate actions, adjustment conventions, and total-return labels.
   Raw price jumps can be distributions/splits, not predictive reversal signals.
5. Establish date/board-specific trade constraints and costs before executable
   portfolio estimates. Daily status/OHLC alone cannot prove a fill was possible.
6. Freeze the V2 signal/label/validation protocol before computing new research
   metrics. No new independent holdout or positive result is claimed here.
