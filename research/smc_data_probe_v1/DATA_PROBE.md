# SMC Small Data Reliability Probe

Completed 2026-11-06 UTC / 2026-11-05 America/Vancouver.

## Decision

**Accept two daily price-index series for historical market-regime research.
Do not expand financial or historical-industry collection yet.** Neither the
SMC strategy nor its fundamental/sector filters were implemented or run here.
No AI/model request, parameter search, backtest, paper order or live order ran.

This is an additive research dataset. Application adapters, UI, live scheduler,
account database, existing caches and old backtest results were not changed.

## Frozen Scope And Actual Cost

[protocol.json](protocol.json) was written before collection. Samples are the
smallest code in the frozen cohort's SH Main Board, SZ Main Board/former SME,
and ChiNext strata: **600020, 000006, 300027**. No return-based stock selection.

| Measure | Actual |
| --- | ---: |
| Benchmark series | CSI 300 (sh000300), CSI 500 (sh000905) |
| Study window | 2020-01-02 through 2024-12-31 |
| Target financial period | 2023-12-31, consolidated income statement only |
| Industry requests | Three individual securities, change records through 2024 |
| Public HTTP data requests | 17, sequential, no retries |
| Download duration / process peak RSS | 21.591 seconds / 81.531 MiB |
| Decoded HTTP response bytes | 5,844,454 (5.57 MiB) |
| Offline review duration / process peak RSS | 1.572 seconds / 110.344 MiB |
| New research directory size before this report | 1,644,719 bytes (about 1.57 MiB) |

One worker, 20-request / 300-second batch limits, 30-second request deadline,
2 MiB per response and 20 MiB total response budgets. Measurements are process
high-water RSS, not a claimed hard OS memory ceiling. Documentation and issuer
page lookups in the browsing tool were separate from these 17 collector requests.
No package upgrade or new dependency. Endpoint parameters and the public CNINFO
client header follow the **installed AkShare 1.18.59** implementation.

The Sina statement endpoint returns 40 periods even for this small probe. Only
the target 2023-12-31 record was reviewed; 39 others per company stay quarantined
in raw archives, including any later periods. No 2025 price/return observations
were collected or evaluated. Financial metadata referring to 2025 was inspected
specifically to detect the publication-date problem, not used as a feature.

## Benchmark Acceptance

| Index | Eastmoney rows | Tencent rows after explicit date selection | Max OHLC difference |
| --- | ---: | ---: | ---: |
| CSI 300 | 1,212 | 1,212 | 0.01 index point |
| CSI 500 | 1,212 | 1,212 | 0.01 index point |

Both sources match every date in the frozen exchange calendar, with ordered,
unique, finite, positive OHLC observations and valid high/low bounds. All 9,696
paired OHLC comparisons across the two series meet the pre-set 0.02-point
tolerance. This is cross-provider agreement, not proof of independent upstream
feeds or point-in-time certification by the index publisher.

The Tencent endpoint returned 640 rows ending at each requested end date,
including an earlier prefix. The frozen first pass rejected those extra dates.
Offline review explicitly excluded 154, 156 and 398 prefix rows for the three
windows of **each** index, then required exact requested-session coverage.
No gaps were filled, duplicates silently removed, future dates accepted, or
prices averaged to force agreement. No additional HTTP requests were needed.

Accepted output: [review_01/benchmarks.json](review_01/benchmarks.json), 2,424
unique index-days. Canonical OHLC values come from Eastmoney; Tencent is the
cross-check. Source URLs, parameters, fetch timestamps and raw-response hashes
are in the immutable batch records. The output links to the review by SHA-256.

Usage limits:

- Historical daily price indices for broad regime / relative-price research,
  not all-A-share breadth, sector heat, executable ETF prices or total returns.
- A day's completed OHLC is not known before that day's session closes.
- No volume/amount units were accepted; original activity fields remain raw.
- Do not silently compare a dividend-inclusive portfolio with a price-only
  benchmark as though both were total-return series.
- Reusing 2020-2024 is research reuse, not fresh out-of-sample validation.

## Financial Disclosure Check

The vendor's `publish_date` is **not the original 2023 annual-report disclosure
date in any of the three samples**. This does not establish that every provider
record is wrong; it establishes that this field cannot be trusted as original
historical availability without reconciliation.

| Security | Original report copy: publication date | Vendor target-record publish_date | Conservative first session for checked fields |
| --- | --- | --- | --- |
| 600020 | 2024-04-11 | 2025-03-29 | 2024-04-12 |
| 000006 | 2024-04-27 | 2025-04-26 | 2024-04-29 |
| 300027 | 2024-04-30 | 2025-04-19 | 2024-05-06 |

Evidence: issuer annual-report copies for
[600020](https://money.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=9955861&stockid=600020),
[000006](https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=10122355&stockid=000006),
and [300027](https://money.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=10175417&stockid=300027).
All three HTML responses are preserved, hashed and reviewed locally. These are
copies of issuer content hosted by Sina, not newly downloaded exchange-signed
originals. Publication precision is a Shanghai calendar date; an exact exchange
timestamp and complete notice/correction history are still unverified.

The next-session policy is deliberately conservative when only a date is known.
For example, a report dated April 30 is not available in this model on April
30's opening bar; the next exchange session after the holiday is May 6. The
report period end, board-approval date and Unix vendor update timestamp are
different fields and must not substitute for publication. A conservative later
join cannot by itself repair restated values attached to an earlier date.

Six values were matched exactly in CNY against the original-report copies:

| Security | 2023 revenue | 2023 parent net income |
| --- | ---: | ---: |
| 600020 | 5,702,818,919.69 | 828,427,390.67 |
| 000006 | 2,810,603,447.85 | -802,652,783.79 |
| 300027 | 666,228,357.19 | -538,831,821.62 |

This verifies **two selected fields per company**, not the whole statement,
cash-flow/asset/debt data, all historical quarters or all revision vintages.
The 2023 reports of 600020 and 300027 explicitly contain adjusted and original
2022 comparatives. Using the adjusted comparatives before the 2023 report's
disclosure would leak later information. Raw vendor availability remains
blocked; no automatic as-of feature join was enabled.

Initial parsing expected ISO dates, whereas the raw API returns YYYYMMDD.
The new parser now accepts those two explicit formats and preserves the raw
value. Normalizing syntax does **not** silently correct the conflicting year.
Raw batch results and their initial parse errors were preserved, not rewritten.

## Historical Industry Check

The CNINFO public historical-change interface returned **30 records, 10 per
security**, spanning multiple distinct taxonomies and versions. It is richer
than today's constituent list, but not automatically point-in-time safe.

Four change dates precede the version year stated in the classification name:

| Security | Classification | VARYDATE |
| --- | --- | --- |
| 600020 | CSRC 2001 (008009) | 2000-12-28 |
| 600020 | CSRC 2012 (008021) | 2003-08-08 |
| 000006 | CSRC 2012 (008021) | 1992-04-27 |
| 300027 | CSRC 2012 (008021) | 2009-10-30 |

These may be retrospectively assigned effective dates rather than erroneous
records. They are nevertheless **not evidence that the classification was
publicly known on VARYDATE**. No date was changed to conceal the discrepancy.

Additional boundaries:

- `SECNAME` repeats a current name such as the ST-prefixed name for 300027 in
  old records. It must not become historical ST status. Retain the independently
  dated daily status data used by the existing cohort instead.
- `F008C` is a latest-record flag, not a historical eligibility filter.
- Current/old Shenwan, CSRC, CNINFO and other classifications must not be joined
  just by a similar industry name. Exact taxonomy/version/level and effective
  intervals must be matched to any industry index.
- Issuer business descriptions corroborate broad road transportation, property
  development and film/media at the 2023 reporting period. They do not verify
  every 2020-2024 membership change, exact sector-index constituents, or when
  the market learned a change. The report itself was disclosed in 2024.

All three historical-industry samples remain `ready_for_historical_features:
false`. Missing availability cannot become zero heat or a neutral sentiment.

## Evidence And Code

- [batch_01/request.json](batch_01/request.json): frozen scope and collection
  code/calendar fingerprints before requests.
- [batch_01/summary.json](batch_01/summary.json): original first-pass results;
  transport success is not semantic acceptance. Retained unchanged.
- [review_inputs.json](review_inputs.json): narrow manual checks and limitations.
- [review_01/review.json](review_01/review.json): subsequent offline findings,
  raw integrity checks, readiness gates and review-code fingerprints.
- [review_01/benchmarks.json](review_01/benchmarks.json): accepted price series.
- [research_smc_probe.py](../../src/qtrade/data/research_smc_probe.py): new isolated
  bounded public-data parser/collector; no application-path initialization.
- [collect_smc_probe.py](../../scripts/collect_smc_probe.py): new opt-in network
  entry point; refuses to overwrite an output directory.
- [review_batch.py](review_batch.py): new offline-only review entry point.
- [test_smc_probe.py](../../tests/test_smc_probe.py): focused no-network tests.

The final parser differs from the initial collection fingerprint because the
observed date format and prefix behavior were repaired **after** collection.
The offline review records the new parser hash separately; there was no
retroactive edit to raw evidence or the frozen initial run.

## Checks And Remaining Work

- Nine focused tests pass: standalone unittest and isolated pytest, including
  calendar gaps/duplicates, non-finite OHLC, prefix boundaries, date-format
  normalization, revision gates, industry date anomalies and request limits.
- Pytest was run with network sockets blocked, temporary application paths,
  disabled external plugin autoload and disabled on-disk pytest cache.
  It emitted one configuration warning for the existing `asyncio_mode` option
  because async plugin autoload was disabled; these tests contain no async cases.
- Focused Ruff, in-memory Python compilation and whitespace checks pass.
- Collection hash check: 1,914 pre-existing files unchanged. Offline review:
  1,952 unchanged. Test run: 1,954 unchanged. Scope is the audit helper's
  enumerated data/log/config/research/source/test/script files, not the whole OS.
- Full application suite, UI, type/format baseline, trade execution and strategy
  backtest were not run: no production execution behavior changed and this
  step is deliberately bounded data validation.

**Next:** stay with these three companies. Establish original notice versions,
availability/correction timestamps and taxonomy-valid membership intervals
before scaling fundamentals or sector history. The accepted two-index data are
enough to start defining a daily SMC market-regime input; they do not remove the
previously recorded ex-right coordinate, signal-confirmation and execution-model
requirements. Do not enlarge the universe or parameter grid to mask those gaps.

Offline reproduction, writing a **new** directory:

```sh
.venv/bin/python -B research/smc_data_probe_v1/review_batch.py \
  --batch research/smc_data_probe_v1/batch_01 \
  --output /tmp/qtrade-smc-review-new
```

Reproduction parses existing raw archives only; it does not call the network,
model clients, data loader, account broker or live scheduler.
