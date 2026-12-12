# SMC Historical Data Readiness

Inventory completed on 2026-11-06 UTC / 2026-11-05 America/Vancouver.

**The local data support developing a daily-bar SMC prototype, not yet a full
SMC + fundamentals + sector heat + news-sentiment backtest.** No new strategy,
performance result, parameter search, provider download, LLM call, or order was
run. The old reversal studies remain unchanged and are not the new strategy.

The proposed first historical window is the existing 2020-2024 cohort. This is
reused research data, not a newly untouched validation set. No 2025 prices or
returns were read: ordinary cache inspection used dates and schemas only.

## Status Definitions

- **Available:** local evidence was found and checked; conditions still apply.
- **Derivable:** underlying local inputs exist, but the new feature is not built.
- **Candidate supplement:** an identifiable data interface exists; actual access,
  requested-date coverage and historical availability have NOT been verified.
- **Missing:** no suitable historical dataset was found in the inspected project
  data/research files or database schema. This does not mean no vendor has it.

Documentation access is not a successful market-data request. The installed
AkShare is **1.18.59**, whereas the current official documentation describes
**1.20.35**. No upgrade or dependency installation was performed.

## Readiness Matrix

| Input / purpose | Local evidence and status | Next action / restriction |
| --- | --- | --- |
| Daily OHLC, preclose, volume, amount for SMC | **Available with conditions:** 100 fixed stocks, 118,103 unadjusted rows, 2020-01-02 to 2024-12-31 | Reuse normalized cohort; preserve missing/null/suspended rows and source fields. Not a certified point-in-time feed. |
| Completed weekly/monthly bars | **Derivable**, not a new frozen dataset | Aggregate cohort daily bars with the exchange calendar; expose a higher-timeframe bar only after its final session closes. Partial first/last periods are not completed bars. |
| Pivots, BOS/CHoCH, sweep/reclaim, displacement, FVG, ATR, relative volume | **Derivable**, signal definitions/implementation pending | Confirm pivots only after required right-hand bars; third-bar FVG only after that bar closes. No inferred institutional order flow. Handle ex-right coordinate changes first. |
| Exchange sessions, historical ST/halt flags | **Available with conditions:** 1,212 sessions, 4,365 ST stock-days, 592 suspended stock-days | Vendor daily status is not an intraday availability timestamp. Do not assume a daily flag proves an opening fill. |
| Dividends, bonus/capitalization shares, execution ledger | **Available with conditions:** 331 reviewed events; payment/listing fields populated when needed | Reuse historical accounting, not UI PaperBroker assumptions. Original source audits are retrospective; exact personal tax and complete primary verification remain limitations. |
| Delisting notices and terminal holdings | **Partial:** seven listing ends reviewed; unknown-claim accounting exists | Terminal recoveries remain **missing**. Never manufacture a last-close exit, zero recovery, or use future delisting to exclude a stock. |
| Market regime / benchmark index daily history | **Missing locally; candidate supplement** | Sample `stock_zh_index_daily_em` for a frozen small benchmark set and 2020-2024 only; check calendar, identity, fields, units and coverage. Index returns are not all-market breadth. |
| Industry index daily returns/activity | **Missing locally; candidate supplement** | `stock_board_industry_hist_em` is a documented candidate. Verify taxonomy, historical index existence and possible backfilled history, not just dates returned. |
| Stock-to-industry/sector membership as known at the time | **Missing** | Need effective dates, classification version and historical evidence. Current `stock_board_industry_cons_em` / current company industry cannot be projected backward. This blocks stock-specific historical sector filtering even if index prices are obtained. |
| Whole-market/sector breadth, limit-up/down counts, amount share | **Missing at the required scope** | 100 board-stratified stocks are not the whole market or complete sectors. Need historical membership and coverage; denominator/units must match. Overlapping concepts must not double-count market turnover. |
| Sample participation / trading-activity diffusion | **Derivable, sample-only** | Compute eligible-sample breadth and rolling amount ratios with coverage counts. Label them sample proxies, not whole-market sentiment or proven future alpha. |
| Historical profitability, cash flow, leverage, valuation | **Missing locally; candidate supplement** | Historical financial-report interfaces exist, but require original disclosure time, reporting basis, revision/version handling and as-of joins. Current PE/PB or industry fields do not qualify. |
| Corporate-risk events known before trading | **Partial only:** distribution/halt/delisting audit references | Not a comprehensive earnings-warning, investigation, litigation or disclosure calendar. Need dated original notices; later annual-report explanations cannot become earlier predictors. |
| Historical news attention, positive/negative event counts | **Missing as a 2020-2024 archive** | Current project news fetcher has no historical-date selector or archive. A recent-news API is not a five-year corpus. Archive originals, original publication time, retrieval time, corrections and duplicate identities before use. |
| Historical popularity ranking / social sentiment diffusion | **Missing for the study window** | Recent-history interfaces can be probed separately but cannot be assumed to reconstruct 2020-2024. Unknown is not neutral. Forward collection is an option for later validation, not historical backfill. |
| 5/15/30/60-minute multi-timeframe SMC | **Only fragments available; study-window history missing** | Eight cached files for two stocks, all in 2026, with zero rows in 2020-2024. Must separately verify a historical intraday source; do not synthesize minute paths from daily candles. |
| Tick/order book, stop-order pools, intraday seal/break sequence | **Missing** | Daily OHLCV cannot prove these facts or intrabar stop/target order. Keep them out of the prototype; use conservative explicitly modeled execution. |

## Verified Local Inventory

Machine-readable results: [inventory.json](inventory.json).

### Frozen research cohort

- Source: `research/short_term_reversal_v2/normalization_v1/manifest.json` and
  its 100 `bars/*.parquet` files, checked against per-file SHA-256 fingerprints.
- OHLC/reference validity, identity, adjustment, ordered unique dates, row
  counts and activity-blocking flags checked one security at a time.
- Board strata: 40 SH Main Board, 37 SZ Main Board/former SME, 21 ChiNext,
  2 STAR. Selection was from the retrospectively queried 2019-12-31 universe;
  it is not an industry-balanced sample and excludes later IPOs.
- 234 stock-days retain unknown volume/amount, never replaced with zero.
- 3,097 missing stock-days remain absent. Prior listing-end review attributes
  these to dates on/after the seven reviewed delistings; no forward filling.
- 331 events, four resolved duplicate groups, 16 reviewed reference-price
  exceptions and one preserved non-executable activity anomaly are recorded
  in `accounting_run_v2/event_audit.json`. Its five input fingerprints match.
  This inventory reused that review; it did not re-fetch notices or re-run
  source-by-source corporate-action reconciliation.
- No missing cash-pay date for a positive cash event, or share-listing date
  for an event with share multiplier above one, in the resolved event list.
- The earlier normalization manifest intentionally remains marked unready.
  Later accounting review resolves specified blockers, not every possible
  data-quality or SMC signal-construction requirement.

### Ordinary application caches

35 Parquet files cover 21 distinct stocks. They include 20 daily files, five
legacy daily files, eight minute files, one weekly and one monthly file. These
overlap; 24,606 file rows are **not** 24,606 unique independent observations.
All these paths are qfq caches without the full frozen cohort provenance.

| Symbol | Period | Rows | Earliest cached timestamp | Latest cached timestamp |
| --- | --- | ---: | --- | --- |
| 000001.SZ | 5min | 2,223 | 2026-04-03 09:35 | 2026-08-07 10:45 |
| 000001.SZ | 15min | 981 | 2026-04-03 09:45 | 2026-08-07 10:45 |
| 000001.SZ | 30min | 392 | 2026-04-03 10:00 | 2026-06-22 15:00 |
| 000001.SZ | 60min | 200 | 2026-04-03 10:30 | 2026-06-22 15:00 |
| 000333.SZ | 5min | 864 | 2026-04-07 09:35 | 2026-04-30 15:00 |
| 000333.SZ | 15min | 288 | 2026-04-07 09:45 | 2026-04-30 15:00 |
| 000333.SZ | 30min | 144 | 2026-04-07 10:00 | 2026-04-30 15:00 |
| 000333.SZ | 60min | 120 | 2026-03-18 10:30 | 2026-04-29 15:00 |

Earliest/latest dates do **not** establish continuous coverage, bar completion,
compatible adjustment snapshots or cross-timeframe alignment. These fragments
were not accepted as research inputs. No benchmark/industry-index cache was found.

### Persistence and existing tools

Only a verified temporary copy of SQLite and its WAL/SHM companions was opened.
Its eight tables contain runs, orders, fills, account/position snapshots, ticks,
agent decisions and outcomes. There is no separate news, financial-vintage,
industry-membership or popularity-history table. Account/order/model-output rows
were not read. Existing LLM cache files are not a historical sentiment dataset.

`src/qtrade/strategies/llm/tools.py` uses current company information and the
tail of the current caches, not an as-of research timestamp. Its index helper
fetches current history without restricting the research end date; the code
does not save a frozen benchmark dataset despite its cache-oriented comment.
Do not reuse these helpers in an historical SMC loop. The existing news adapter
in `src/qtrade/data/adapters/akshare_adapter.py` returns recent results and does
not persist a historical corpus. No production helpers were changed here.

## Candidate Source Evidence

Official documentation and installed source were inspected, not live data calls.

- [Index daily history](https://akshare.akfamily.xyz/data/index/index.html):
  `stock_zh_index_daily_em` has explicit start/end arguments and daily OHLC,
  volume and amount. Historical coverage still needs a sample acceptance check.
- [Industry and heat](https://akshare.akfamily.xyz/data/stock/stock_board.html):
  industry index history has date bounds; the constituents interface has a
  symbol parameter, not a historical membership-date selector. Popularity
  detail is described as recent historical data, not a guaranteed five-year archive.
- [Financial reports](https://akshare.akfamily.xyz/data/stock/stock_finance.html):
  `stock_financial_report_sina` offers historical statements. Installed source
  also processes announcement/update fields. Their meaning and revision
  handling must be checked against original disclosures before as-of use.
- [News](https://akshare.akfamily.xyz/data/stock/stock_research.html):
  `stock_news_em` is described as recent news. The installed implementation's
  request size and its docstring are not a guarantee of complete archive coverage.
- [Minute history](https://akshare.akfamily.xyz/data/stock/stock_quote.html):
  `stock_zh_a_hist_min_em` is limited to recent intraday data. Expanding a
  requested date range does not make missing years available.

No access reliability, complete historical coverage, commercial redistribution
permission or point-in-time certification is inferred from these interfaces.

## Before SMC Signals Can Be Trusted

1. **Separate raw execution prices from structure coordinates.** The cohort is
   unadjusted. Ex-right jumps can create false gaps/breaks and invalidate old
   price levels. Freeze either an event-aware as-of coordinate transformation,
   or an explicit structure reset/warmup policy across events. Do not silently
   substitute today's qfq history or treat investor cash entitlement as the
   exchange's differential reference-price adjustment.
2. **Freeze event order.** A pivot confirmed two bars later is not usable on
   its pivot date. A higher-timeframe bar is not known before completion.
   A daily close signal cannot fill at that day's earlier low or closing price
   without an explicitly justified executable model.
3. **Handle warmup, halts and missingness.** The cohort starts in 2020. Delay
   signals until full lookback exists, or separately authorize pre-2020
   warmup data; never pad with future bars. No rolling reset across a halt
   or missing value may silently change the meaning of elapsed sessions.
4. **Keep the scope honest.** Daily/weekly price patterns plus sample activity
   are a prototype, not the full minute/sector/fundamental/sentiment strategy.
   If a required filter has unknown data, skip with a reason; do not silently
   fill zero, mark neutral, or select only stocks whose history is convenient.
5. **Keep accounting gates.** T+1, historical limits, no-fill suspensions,
   minimum fees, conservative liquidity, dividend taxes and unknown claims
   remain applicable. A modeled stop price is not a guaranteed fill.

## Small Next Data Step

This is a proposed sampling budget, **not a collection performed in this audit**.

1. Freeze benchmark identity, sector taxonomy and field/as-of requirements
   before observing new signals or returns. Start with two broad index series
   for 2020-2024. Their prices do not supply all-market participation counts.
2. Probe at most three industry series selected for coverage/identity checks,
   not past winning performance. Obtain historical stock-industry mappings
   separately before enabling stock-specific sector filters. If unavailable,
   leave that layer explicitly disabled rather than substituting today's list.
3. Check at most three preselected cohort stocks' original financial-report
   dates/versions first. Expand to the required cohort only after the time
   alignment is demonstrated. A vendor's latest restated number is not the
   number available on the original report date.
4. Defer full-market breadth, social archives and multi-year minute collection.
   A later intraday pilot must verify one symbol/date window before any bulk run.
   Preserve the reserved 2025 performance holdout until rules are frozen.

Suggested guardrails for that later collection: one worker, at most 20 total
HTTP requests including discovery/pagination/retries, 30-second hard request
deadline, five-minute batch deadline, at most 10,000 accepted rows and 20 MiB
of new output, stop on three consecutive failures. Record truncated/failed
responses and missing ranges; never claim the requested range was returned.
Enforce response-size limits at the adapter boundary. No paid AI, no package
upgrade, no minute/tick bulk download, and no parameter grid are needed.

For accepted datasets, retain source URL/interface/version, original query,
raw-response fingerprint, units, timezone, adjustment, retrieved_at, period_end,
published_at/known_at, membership effective dates and revision information as
applicable. Downloading an old original notice now does not itself make it
unusable; historical use requires verifying its original availability/version.

## Audit Execution And Checks

- [audit_inputs.py](audit_inputs.py) imports no application/provider/model client;
  network calls are blocked with a Python audit hook. Existing PyArrow reads
  one security at a time with CPU/I/O numerical thread counts set to one.
- Actual inventory: **1.831 seconds, 69.203 MiB process peak RSS, one worker**.
  Limits include 100 cohort stocks, 1,500 rows/stock, 150,000 cohort rows,
  60 CPU seconds and bounded file sizes. This is not a claimed OS-enforced
  memory ceiling. The optional PyArrow CPU-capability probe emitted sandbox
  warnings; reading and checks completed successfully.
- SHA-256 before/after comparison: **1,908 pre-existing protected files unchanged**
  within the audit's enumerated data/log/config/research/source/test/script scope.
- Four temporary-fixture checks passed: network guard, size/symlink guard,
  copying a WAL database without changing the original, and refusing to
  overwrite an existing report.
- Focused Ruff and in-memory compilation checks passed. No full application
  suite, live endpoint/UI check, fresh issuer audit or strategy backtest was
  run: this step only inventories inputs and adds isolated research artifacts.

Reproduce without changing this result; specify a **new** output filename:

```sh
.venv/bin/python -B research/smc_data_readiness_v1/audit_inputs.py \
  --output /tmp/qtrade-smc-inventory-new.json
```

The report refuses to overwrite an existing file or to succeed if protected
files change during its checks. Run while the application is idle for a stable
SQLite snapshot. No UI restart, broker connection or AI key is needed.
