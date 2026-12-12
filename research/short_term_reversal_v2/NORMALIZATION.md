# V2 Historical Normalization V1

Completed on 2026-11-06 UTC (2026-11-05 Vancouver). This step follows the
original [collection report](README.md), which remains unchanged as a record
of the earlier strict validation. It does not change the live feed, PaperBroker,
UI, existing backtests, V1 study, original archives, or frozen cohort.

## What Changed

- Added `src/qtrade/data/research_normalization.py`: an independent, historical
  schema with nullable activity fields, strict date/price/status checks, and
  retrospective listing-end review. It is not the execution `Bar` schema.
- Added `scripts/normalize_research_cohort.py`: offline archive verification,
  retry consistency checks and exclusive writes to a NEW output directory.
- Added `tests/test_research_normalization.py`: 35 regression cases, all mocked
  or temporary-file based, including evidence integrity and no future filtering.
- Added [delisting_review_v1.json](delisting_review_v1.json): a manually checked
  seven-stock notice index. Source URLs/document dates are retained; PDFs have
  not been archived locally or hashed. This is not an as-of publication feed.
- Created [normalization_v1/manifest.json](normalization_v1/manifest.json), a
  copied notice index and 100 per-symbol Parquet files. Original raw files and
  the original strict 84-stock validation result were not overwritten.

## Normalization Rules

1. Only an empty `volume` or `amount` on a vendor-suspended row may become a
   nullable value. It stays unknown, never zero. Empty active-row activity,
   invalid prices, negative/nonfinite numbers, duplicate dates, wrong codes,
   adjustment changes and unknown status flags still fail validation.
2. Preserve all source rows, all selected stocks and all missing calendar dates.
   Do not forward fill, filter ST/delisted members, change prices, switch
   adjustment, or manufacture cash at the end of a history.
3. `session_date` is the unchanged exchange date label in Asia/Shanghai, not a
   timestamp shifted to UTC. `source_fetched_at` retains the archived timestamp;
   it describes retrospective acquisition, not when history was first known.
4. `observed_activity_blocked` flags suspended/unknown/zero activity. A false
   value is NOT permission to fill an order. Daily activity is not evidence of
   intraday liquidity or fillability. This dataset is not wired into execution.
5. Contradictory activity is preserved and flagged for review. It is not silently
   repaired or dropped. A completed manifest can have review items; check its
   status and `ready_for_returns_or_trading`, not only a process exit code.
6. All archived retries must agree on payload data, excluding acquisition time.
   No cherry-picking a favorable response. Original hashes, frozen selection and
   collector code hashes are checked before processing.
7. Retrospective delisting evidence stays in a separate audit, never joined into
   price rows, predictors or the 2019 selection. No terminal recovery is assumed.

## Observed Result

| Measure | Result |
| --- | ---: |
| Original selected stocks / normalized stocks | 100 / 100 |
| Preserved daily rows | 118,103 |
| Original strict accepted stocks / rows (unchanged) | 84 / 101,808 |
| Vendor-suspended stock-days | 592 |
| Stock-days retaining unknown activity | 234 |
| Vendor-ST stock-days | 4,365 |
| Missing stock-days, without filling | 3,097 |
| Missing dates on/after reviewed delisting dates | 3,097 |
| Other unexplained missing dates in this calendar window | 0 |
| Remaining activity contradictions | 1 |
| Offline normalization duration | 1.353 seconds |
| Normalization process peak RSS | 128.578 MiB |
| Parquet files, combined bytes | 4,384,691 (about 4.18 MiB) |

The single activity contradiction is `sz.002336` on `2020-06-17`: vendor trading
status is `0`, volume is `1,118,342`, and amount is `0`. Preserve these values and
flag `suspended_with_positive_activity`; the row remains activity-blocked.
Resolving the contradiction requires independent evidence, not an invented fix.

## Listing End Review

The seven observed raw endpoints match the notice delisting dates below. The
last raw row is vendor-suspended in each case, NOT a last executable trade.
The last vendor-active dates are descriptive observations, not independently
certified last trading dates except where the notice explicitly states one.

| Code | Last vendor-active date | Last raw date / notice delisting date | Notice explicitly states last trading date |
| --- | --- | --- | --- |
| sh.600393 | 2023-06-08 | 2023-07-18 | No |
| sz.000150 | 2023-04-27 | 2023-06-09 | No |
| sz.000760 | 2021-07-22 | 2021-07-23 | Yes |
| sz.002002 | 2024-01-18 | 2024-03-18 | No |
| sz.002417 | 2023-07-07 | 2023-07-10 | Yes |
| sz.002473 | 2022-06-21 | 2022-06-22 | Yes |
| sz.300273 | 2023-07-05 | 2023-07-06 | Yes |

Primary issuer disclosures used for these facts:

- [Yuetai, notice 2023-047, pages 1-2, broker-hosted copy](https://www.cczq.com/home/uploads/2023/07-13/08-57-320883-448235722.pdf).
- [Yihua, notice 2023-77, Securities Times B42](https://epaper.stcn.com/att/202306/09/6e9901ea-348f-4af9-ba45-be15b8eea2cf.pdf).
- [Steyr, notice 2021-67, CNINFO page 1](https://static.cninfo.com.cn/finalpage/2021-07-23/1210550625.PDF).
- [Hongda, notice 2024-029, SZSE pages 1-2](https://disc.static.szse.cn/disc/disk03/finalpage/2024-03-18/18824cd6-4895-444d-bbba-f72c0607bae5.PDF).
- [Shennan, notice 2023-054, SZSE page 1](https://disc.static.szse.cn/disc/disk03/finalpage/2023-07-07/a94214ac-9a88-4d5b-a934-d31bd74c48ce.PDF).
- [Sunlight, notice 2022-068, SZSE pages 1-2](https://disc.static.szse.cn/disc/disk03/finalpage/2022-06-22/04d07de7-4841-4852-8493-7b41c849dacb.PDF).
- [Hokai, notice 2023-083, SZSE page 1](https://disc.static.szse.cn/disc/disk03/finalpage/2023-07-05/776889cd-c8c1-48fb-b1a4-d0cf4819e8fd.PDF).

Explaining the end of an exchange-listed series does NOT establish a zero
economic return afterward. Transfer-board prices, realizable proceeds and
holding treatment remain unresolved. Nor does this validate every earlier
suspension or remove possible vendor revisions/survivorship bias.

## Reproduce Offline

Run from the project root, with a NEW sibling output directory:

```bash
.venv/bin/python scripts/normalize_research_cohort.py \
  --bundle research/short_term_reversal_v2/bundle_2026-11-05_retry1 \
  --delisting-review research/short_term_reversal_v2/delisting_review_v1.json \
  --output research/short_term_reversal_v2/NEW_NORMALIZATION
```

An existing output directory is rejected. Fatal validation leaves no successful
manifest; any partial output is marked `failure.json` and must not be consumed.
The successful output contains per-file hashes and input/code fingerprints.
There is one worker, at most 1,500 rows in each stock frame and 150,000 total
rows. No extra dependency, API fee, LLM call or broker action is involved.

## Verification

- Focused normalization and frozen-cohort tests: **63 passed in 1.79 seconds**.
- Full suite: **531 passed in 30.28 seconds**, with isolated process-start
  config/data/cache/log/DB environment paths, before pytest imports modules.
- `.venv/bin/ruff check .`: passed.
- `.venv/bin/python -m compileall -q src/qtrade tests scripts`: passed.
- `git diff --check`: passed.
- Re-read all 100 Parquet files and compare 118,103 rows against archived date,
  code, price, activity/null, adjustment, trade/ST status and acquisition fields:
  passed, including all per-file hashes and blocked suspension/null records.
- SHA-256 comparison: all **658** pre-existing files under research/data/logs/
  config unchanged. This includes the original study and local trading data.
- Format and mypy checks were not run (non-gating). No manual UI test or
  performance backtest was needed for this isolated data step. The existing
  bare-pytest log initialization issue was avoided, not changed here.

## Next Gate

`ready_for_returns_or_trading` remains **false for this V2 dataset**. Next verify
corporate actions and total-return construction, resolve the activity anomaly,
and specify how suspended/delisted holdings enter return labels and portfolio
accounting. Then freeze the signal/label protocol and run small research checks.
Do not report alpha, IC, executable profits, or a fresh independent holdout yet;
2023-2024 exploratory validation overlaps V1 development, and V1's reserved
2025 period remains untouched.
